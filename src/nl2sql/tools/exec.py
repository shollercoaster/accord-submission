from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import time
from typing import Optional, Sequence
from urllib.parse import urlparse

from ..contracts import ExecResult
from .normalize import normalize_sql


SUPPORTED_EXEC_DIALECTS = {
    "sqlite",
    "duckdb",
    "postgres",
    "postgresql",
    "mysql",
    "snowflake",
    "bigquery",
}
_PROGRESS_HANDLER_STEPS = 10000
_LIMIT_PATTERN = re.compile(r"\blimit\b", re.IGNORECASE)
_LIMIT_WRAPPER_ALIAS = "__nl2sql_subquery"

_POSTGRES_DSN_ENV = ("NL2SQL_POSTGRES_DSN", "NL2SQL_POSTGRES_URL", "DATABASE_URL")
_MYSQL_DSN_ENV = ("NL2SQL_MYSQL_DSN", "NL2SQL_MYSQL_URL")
_MYSQL_HOST_ENV = "NL2SQL_MYSQL_HOST"
_MYSQL_PORT_ENV = "NL2SQL_MYSQL_PORT"
_MYSQL_USER_ENV = "NL2SQL_MYSQL_USER"
_MYSQL_PASSWORD_ENV = "NL2SQL_MYSQL_PASSWORD"
_MYSQL_DATABASE_ENV = "NL2SQL_MYSQL_DATABASE"
_SNOWFLAKE_ACCOUNT_ENV = "NL2SQL_SNOWFLAKE_ACCOUNT"
_SNOWFLAKE_USER_ENV = "NL2SQL_SNOWFLAKE_USER"
_SNOWFLAKE_PASSWORD_ENV = "NL2SQL_SNOWFLAKE_PASSWORD"
_SNOWFLAKE_DATABASE_ENV = "NL2SQL_SNOWFLAKE_DATABASE"
_SNOWFLAKE_SCHEMA_ENV = "NL2SQL_SNOWFLAKE_SCHEMA"
_SNOWFLAKE_WAREHOUSE_ENV = "NL2SQL_SNOWFLAKE_WAREHOUSE"
_SNOWFLAKE_ROLE_ENV = "NL2SQL_SNOWFLAKE_ROLE"
_BIGQUERY_PROJECT_ENV = "NL2SQL_BIGQUERY_PROJECT"
_BIGQUERY_DATASET_ENV = "NL2SQL_BIGQUERY_DATASET"
_BIGQUERY_LOCATION_ENV = "NL2SQL_BIGQUERY_LOCATION"
_BIGQUERY_CREDENTIALS_ENV = "NL2SQL_BIGQUERY_CREDENTIALS"
_GOOGLE_PROJECT_ENV = "GOOGLE_CLOUD_PROJECT"
_GOOGLE_APPLICATION_CREDENTIALS_ENV = "GOOGLE_APPLICATION_CREDENTIALS"
_GCLOUD_ADC_PATH = os.path.expanduser("~/.config/gcloud/application_default_credentials.json")
_GCLOUD_DEFAULT_CONFIG_PATH = os.path.expanduser("~/.config/gcloud/configurations/config_default")


def _wrap_with_limit(sql: str, row_limit: Optional[int]) -> str:
    if row_limit is None:
        return sql
    if _LIMIT_PATTERN.search(sql):
        return sql
    if sql.lstrip().lower().startswith("with"):
        return f"{sql} LIMIT {row_limit}"
    return f"SELECT * FROM ({sql}) AS {_LIMIT_WRAPPER_ALIAS} LIMIT {row_limit}"


def _repair_sqlite_preflight_error(sql: str, error: str) -> Optional[str]:
    import re

    if "no such column:" in error:
        missing = error.split("no such column:", 1)[-1].strip()
        if missing:
            return re.sub(rf"\b{re.escape(missing)}\b", "NULL", sql)

    if "near \"=\": syntax error" in error:
        sql = re.sub(r"\bWHERE\s*=\s*''", "WHERE 1=1", sql, flags=re.IGNORECASE)
        sql = re.sub(r"\bWHERE\s*=\s*\"\"", "WHERE 1=1", sql, flags=re.IGNORECASE)
        sql = re.sub(r"\bAND\s*=\s*''", "", sql, flags=re.IGNORECASE)
        sql = re.sub(r"\bAND\s*=\s*\"\"", "", sql, flags=re.IGNORECASE)
        return sql

    if "ORDER BY clause should come after UNION" in error:
        pattern = re.compile(r"\bORDER\s+BY\b[^()]*?(?=\bUNION\b)", re.IGNORECASE | re.DOTALL)
        repaired = pattern.sub("", sql)
        if repaired != sql:
            return repaired

    return None


def preflight_sqlite(db_path: str, sql: str) -> tuple[bool, Optional[str], str]:
    cleaned = normalize_sql(sql, dialect="sqlite")
    last_error: Optional[str] = None
    for _ in range(2):
        try:
            conn = sqlite3.connect(db_path)
            try:
                conn.execute(f"EXPLAIN QUERY PLAN {cleaned}")
                return True, None, cleaned
            finally:
                conn.close()
        except sqlite3.Error as exc:
            error = str(exc)
            last_error = error
            repaired = _repair_sqlite_preflight_error(cleaned, error)
            if repaired and repaired != cleaned:
                cleaned = repaired
                continue
            return False, error, cleaned
    return False, last_error, cleaned


def _first_env(keys: Sequence[str]) -> Optional[str]:
    for key in keys:
        value = os.getenv(key)
        if value:
            return value
    return None


def _resolve_postgres_dsn(db_path: Optional[str]) -> Optional[str]:
    if db_path and db_path.startswith(("postgres://", "postgresql://")):
        return db_path
    dsn = _first_env(_POSTGRES_DSN_ENV)
    if dsn and dsn.startswith(("postgres://", "postgresql://")):
        return dsn
    return None


def _parse_mysql_dsn(dsn: str) -> Optional[dict]:
    parsed = urlparse(dsn)
    if parsed.scheme not in {"mysql"}:
        return None
    if not parsed.hostname or not parsed.username or not parsed.path:
        return None
    return {
        "host": parsed.hostname,
        "port": parsed.port or 3306,
        "user": parsed.username,
        "password": parsed.password,
        "database": parsed.path.lstrip("/") if parsed.path else None,
    }


def _resolve_mysql_config(db_path: Optional[str]) -> Optional[dict]:
    if db_path:
        config = _parse_mysql_dsn(db_path)
        if config:
            return config
    dsn = _first_env(_MYSQL_DSN_ENV)
    if dsn:
        config = _parse_mysql_dsn(dsn)
        if config:
            return config
    host = os.getenv(_MYSQL_HOST_ENV)
    user = os.getenv(_MYSQL_USER_ENV)
    password = os.getenv(_MYSQL_PASSWORD_ENV)
    database = os.getenv(_MYSQL_DATABASE_ENV)
    port = os.getenv(_MYSQL_PORT_ENV)
    if not host or not user or not database:
        return None
    return {
        "host": host,
        "port": int(port) if port else 3306,
        "user": user,
        "password": password or "",
        "database": database,
    }


def _resolve_snowflake_config(db_path: Optional[str] = None) -> Optional[dict]:
    account = os.getenv(_SNOWFLAKE_ACCOUNT_ENV)
    user = os.getenv(_SNOWFLAKE_USER_ENV)
    password = os.getenv(_SNOWFLAKE_PASSWORD_ENV)
    if not account or not user or not password:
        return None
    config = {
        "account": account,
        "user": user,
        "password": password,
    }
    database = db_path or os.getenv(_SNOWFLAKE_DATABASE_ENV)
    schema = os.getenv(_SNOWFLAKE_SCHEMA_ENV)
    warehouse = os.getenv(_SNOWFLAKE_WAREHOUSE_ENV)
    role = os.getenv(_SNOWFLAKE_ROLE_ENV)
    if database:
        config["database"] = database
    if schema:
        config["schema"] = schema
    if warehouse:
        config["warehouse"] = warehouse
    if role:
        config["role"] = role
    return config


def _default_gcloud_project() -> Optional[str]:
    if not os.path.isfile(_GCLOUD_DEFAULT_CONFIG_PATH):
        return None
    try:
        with open(_GCLOUD_DEFAULT_CONFIG_PATH, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line.lower().startswith("project ="):
                    value = line.split("=", 1)[1].strip()
                    return value or None
    except OSError:
        return None
    return None


def _default_adc_credentials_path() -> Optional[str]:
    return _GCLOUD_ADC_PATH if os.path.isfile(_GCLOUD_ADC_PATH) else None


def _resolve_bigquery_target(db_path: Optional[str]) -> tuple[Optional[str], Optional[str], Optional[str], Optional[str]]:
    project = os.getenv(_BIGQUERY_PROJECT_ENV) or os.getenv(_GOOGLE_PROJECT_ENV) or _default_gcloud_project()
    dataset = os.getenv(_BIGQUERY_DATASET_ENV)
    if db_path:
        if "." in db_path:
            project_part, dataset_part = db_path.split(".", 1)
            project = project_part or project
            dataset = dataset_part or dataset
        else:
            dataset = db_path or dataset
    location = os.getenv(_BIGQUERY_LOCATION_ENV)
    credentials_path = (
        os.getenv(_BIGQUERY_CREDENTIALS_ENV)
        or os.getenv(_GOOGLE_APPLICATION_CREDENTIALS_ENV)
        or _default_adc_credentials_path()
    )
    return project, dataset, location, credentials_path


def _has_postgres_driver() -> bool:
    try:
        import psycopg  # type: ignore[import-untyped] # noqa: F401

        return True
    except ImportError:
        try:
            import psycopg2  # type: ignore[import-untyped] # noqa: F401

            return True
        except ImportError:
            return False


def _has_mysql_driver() -> bool:
    try:
        import mysql.connector  # noqa: F401

        return True
    except ImportError:
        try:
            import pymysql  # type: ignore[import-untyped] # noqa: F401

            return True
        except ImportError:
            return False


def _has_snowflake_driver() -> bool:
    try:
        import snowflake.connector  # noqa: F401

        return True
    except ImportError:
        return False


def _has_bigquery_driver() -> bool:
    try:
        from google.cloud import bigquery  # noqa: F401

        return True
    except ImportError:
        return False


def check_exec_available(dialect: str, db_path: Optional[str]) -> tuple[bool, Optional[str]]:
    dialect_lower = dialect.lower()
    if dialect_lower not in SUPPORTED_EXEC_DIALECTS:
        return False, f"unsupported dialect: {dialect}"
    if dialect_lower in {"sqlite", "duckdb"}:
        if not db_path:
            return False, "missing db_path"
        if db_path != ":memory:" and not os.path.isfile(db_path):
            return False, f"db path not found: {db_path}"
        return True, None
    if dialect_lower in {"postgres", "postgresql"}:
        if not _resolve_postgres_dsn(db_path):
            return False, "missing postgres connection string"
        if not _has_postgres_driver():
            return False, "psycopg is not installed"
        return True, None
    if dialect_lower == "mysql":
        if not _resolve_mysql_config(db_path):
            return False, "missing mysql connection config"
        if not _has_mysql_driver():
            return False, "mysql connector is not installed"
        return True, None
    if dialect_lower == "snowflake":
        if not _resolve_snowflake_config(db_path):
            return False, "missing snowflake connection config"
        if not _has_snowflake_driver():
            return False, "snowflake-connector-python is not installed"
        return True, None
    if dialect_lower == "bigquery":
        project, dataset, _location, credentials_path = _resolve_bigquery_target(db_path)
        if credentials_path and not os.path.isfile(credentials_path):
            return False, "bigquery credentials file not found"
        if not dataset:
            return False, "missing bigquery dataset target"
        if not credentials_path:
            return False, "missing bigquery authentication config"
        if not _has_bigquery_driver():
            return False, "google-cloud-bigquery is not installed"
        return True, None
    return False, f"unsupported dialect: {dialect}"


def _connect_sqlite(db_path: str, timeout_s: int) -> sqlite3.Connection:
    return sqlite3.connect(db_path, timeout=timeout_s)


def _connect_duckdb(db_path: str):
    try:
        import duckdb
    except ImportError as exc:
        raise RuntimeError("duckdb is not installed") from exc
    return duckdb.connect(db_path)


def _connect_postgres(dsn: str):
    try:
        import psycopg
    except ImportError:
        try:
            import psycopg2  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError("psycopg is not installed") from exc
        return psycopg2.connect(dsn)
    return psycopg.connect(dsn)


def _connect_mysql(config: dict):
    try:
        import mysql.connector as mysql_connector

        return mysql_connector.connect(
            host=config.get("host"),
            port=config.get("port"),
            user=config.get("user"),
            password=config.get("password"),
            database=config.get("database"),
            connection_timeout=10,
        )
    except ImportError:
        try:
            import pymysql  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError("mysql connector is not installed") from exc
        return pymysql.connect(
            host=config.get("host"),
            port=config.get("port"),
            user=config.get("user"),
            password=config.get("password"),
            db=config.get("database"),
            connect_timeout=10,
        )


def _connect_snowflake(config: dict, timeout_s: int):
    try:
        import snowflake.connector
    except ImportError as exc:
        raise RuntimeError("snowflake-connector-python is not installed") from exc
    session_parameters = {}
    if timeout_s > 0:
        session_parameters["STATEMENT_TIMEOUT_IN_SECONDS"] = timeout_s
    return snowflake.connector.connect(
        **config,
        session_parameters=session_parameters or None,
    )


def _apply_sqlite_timeout(conn: sqlite3.Connection, timeout_s: int) -> None:
    if timeout_s <= 0:
        return
    deadline = time.monotonic() + timeout_s

    def _timeout_handler() -> int:
        return 1 if time.monotonic() > deadline else 0

    conn.set_progress_handler(_timeout_handler, _PROGRESS_HANDLER_STEPS)


def _apply_duckdb_timeout(conn, timeout_s: int) -> None:
    if timeout_s <= 0:
        return
    try:
        conn.execute(f"SET statement_timeout = '{timeout_s}s'")
    except Exception:
        return


def _apply_postgres_timeout(cur, timeout_s: int) -> None:
    if timeout_s <= 0:
        return
    timeout_ms = int(timeout_s * 1000)
    cur.execute(f"SET statement_timeout = {timeout_ms}")


def _apply_mysql_timeout(cur, timeout_s: int) -> None:
    if timeout_s <= 0:
        return
    timeout_ms = int(timeout_s * 1000)
    try:
        cur.execute(f"SET SESSION MAX_EXECUTION_TIME = {timeout_ms}")
    except Exception:
        return


def _execute_dbapi(conn, sql: str) -> tuple[list, list]:
    cur = conn.cursor()
    cur.execute(sql)
    rows = cur.fetchall()
    columns = [col[0] for col in cur.description] if cur.description else []
    return rows, columns


def _run_bigquery(
    sql: str,
    timeout_s: int,
    project: Optional[str],
    dataset: Optional[str],
    location: Optional[str],
    credentials_path: Optional[str],
) -> ExecResult:
    try:
        from google.cloud import bigquery
    except ImportError as exc:
        raise RuntimeError("google-cloud-bigquery is not installed") from exc
    credentials = None
    if credentials_path:
        try:
            from google.oauth2 import service_account
        except ImportError as exc:
            raise RuntimeError("google-auth is required for service account credentials") from exc
        credentials = service_account.Credentials.from_service_account_file(credentials_path)
    client = bigquery.Client(project=project, credentials=credentials, location=location)
    job_config = bigquery.QueryJobConfig()
    job_config.use_legacy_sql = False
    if dataset:
        effective_project = project or client.project
        if effective_project:
            job_config.default_dataset = bigquery.DatasetReference(effective_project, dataset)
        else:
            job_config.default_dataset = dataset
    job = client.query(sql, job_config=job_config)
    rows_iter = job.result(timeout=timeout_s if timeout_s > 0 else None)
    rows = [list(map(str, row)) for row in rows_iter]
    columns = [field.name for field in rows_iter.schema] if rows_iter.schema else []
    return ExecResult(
        status="ok",
        row_count=len(rows),
        columns=columns,
        sample_rows=rows,
    )


def run_sql(
    db_path: str,
    sql: str,
    timeout_s: int,
    row_limit: Optional[int] = None,
    dialect: str = "sqlite",
) -> ExecResult:
    if not sql:
        return ExecResult(status="error", error="empty sql")
    dialect_lower = dialect.lower()
    if dialect_lower not in SUPPORTED_EXEC_DIALECTS:
        return ExecResult(status="error", error=f"unsupported dialect: {dialect}")
    if dialect_lower in {"sqlite", "duckdb"}:
        if db_path != ":memory:" and not os.path.isfile(db_path):
            return ExecResult(status="error", error=f"db path not found: {db_path}")
    cleaned = normalize_sql(sql, dialect=dialect)
    wrapped = _wrap_with_limit(cleaned, row_limit)
    conn = None
    try:
        if dialect_lower == "duckdb" or (dialect_lower == "sqlite" and db_path.endswith(".duckdb")):
            conn = _connect_duckdb(db_path)
            _apply_duckdb_timeout(conn, timeout_s)
            rows, columns = _execute_dbapi(conn, wrapped)
        elif dialect_lower == "sqlite":
            conn = _connect_sqlite(db_path, timeout_s=timeout_s)
            _apply_sqlite_timeout(conn, timeout_s)
            rows, columns = _execute_dbapi(conn, wrapped)
        elif dialect_lower in {"postgres", "postgresql"}:
            dsn = _resolve_postgres_dsn(db_path)
            if not dsn:
                return ExecResult(status="error", error="missing postgres connection string")
            conn = _connect_postgres(dsn)
            cur = conn.cursor()
            _apply_postgres_timeout(cur, timeout_s)
            cur.execute(wrapped)
            rows = cur.fetchall()
            columns = [col[0] for col in cur.description] if cur.description else []
        elif dialect_lower == "mysql":
            config = _resolve_mysql_config(db_path)
            if not config:
                return ExecResult(status="error", error="missing mysql connection config")
            conn = _connect_mysql(config)
            cur = conn.cursor()
            _apply_mysql_timeout(cur, timeout_s)
            cur.execute(wrapped)
            rows = cur.fetchall()
            columns = [col[0] for col in cur.description] if cur.description else []
        elif dialect_lower == "snowflake":
            config = _resolve_snowflake_config(db_path)
            if not config:
                return ExecResult(status="error", error="missing snowflake connection config")
            conn = _connect_snowflake(config, timeout_s=timeout_s)
            rows, columns = _execute_dbapi(conn, wrapped)
        elif dialect_lower == "bigquery":
            project, dataset, location, credentials_path = _resolve_bigquery_target(db_path)
            return _run_bigquery(
                wrapped,
                timeout_s=timeout_s,
                project=project,
                dataset=dataset,
                location=location,
                credentials_path=credentials_path,
            )
        else:
            return ExecResult(status="error", error=f"unsupported dialect: {dialect}")
        return ExecResult(
            status="ok",
            row_count=len(rows),
            columns=columns,
            sample_rows=[[str(item) for item in row] for row in rows],
        )
    except Exception as exc:
        return ExecResult(status="error", error=str(exc))
    finally:
        if conn is not None:
            conn.close()


def fingerprint_result(columns: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    data = "|".join(["::".join(columns)] + ["::".join(map(str, row)) for row in rows])
    return hashlib.sha1(data.encode("utf-8")).hexdigest()
