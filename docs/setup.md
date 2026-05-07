# Setup (Debian/Ubuntu)

Goal: run sqlite/duckdb locally, plus optional connectors for Postgres/MySQL/Snowflake/BigQuery.

## 1) System packages

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip build-essential libpq-dev
```

Notes:
- `libpq-dev` needed if you use `psycopg2` instead of `psycopg`.

## 2) Python env

```bash
uv venv .venv
source .venv/bin/activate
```

Quick setup helper:

```bash
./bin/setup
```

This creates a sample sqlite dataset at `/tmp/nl2sql-test`.

To also download real benchmark datasets (Spider 2.0-Lite, BIRD Mini-Dev):

```bash
./bin/setup --with-datasets
```

## 3) Python deps

Install everything (LLMs + connectors):

```bash
uv pip install -r requirements.txt
```

Optional alternatives:
- Postgres fallback: `psycopg2-binary`
- MySQL fallback: `pymysql`

## 4) Configure env vars

Copy `.env.example` and fill values.

```bash
cp .env.example .env
```

### LLM providers

```bash
export OPENAI_API_KEY="..."
export ANTHROPIC_API_KEY="..."
```

### CacheSaver (OpenAI only)

```bash
export NL2SQL_CACHE=1
export NL2SQL_CACHE_DIR=".cache/nl2sql"
export NL2SQL_CACHE_NAMESPACE="nl2sql:spider2_lite:gpt-4o-mini"
export NL2SQL_CACHE_BATCH_SIZE=1
```

### Postgres

```bash
export NL2SQL_POSTGRES_DSN="postgresql://user:password@host:5432/dbname"
```

### MySQL

DSN or discrete fields:

```bash
export NL2SQL_MYSQL_DSN="mysql://user:password@host:3306/dbname"
```

```bash
export NL2SQL_MYSQL_HOST="host"
export NL2SQL_MYSQL_USER="user"
export NL2SQL_MYSQL_PASSWORD="password"
export NL2SQL_MYSQL_DATABASE="dbname"
export NL2SQL_MYSQL_PORT=3306
```

### Snowflake

```bash
export NL2SQL_SNOWFLAKE_ACCOUNT="account"
export NL2SQL_SNOWFLAKE_USER="user"
export NL2SQL_SNOWFLAKE_PASSWORD="password"
export NL2SQL_SNOWFLAKE_DATABASE="database"
export NL2SQL_SNOWFLAKE_SCHEMA="public"
export NL2SQL_SNOWFLAKE_WAREHOUSE="warehouse"
export NL2SQL_SNOWFLAKE_ROLE="role"
```

Notes:
- For benchmark tasks such as Spider 2.0-Lite, the per-task database name is taken from the task metadata. `NL2SQL_SNOWFLAKE_DATABASE` is still useful as a default for ad hoc runs.

### BigQuery

```bash
export NL2SQL_BIGQUERY_PROJECT="project_id"
export NL2SQL_BIGQUERY_DATASET="dataset"
export NL2SQL_BIGQUERY_LOCATION="US"
export NL2SQL_BIGQUERY_CREDENTIALS="/path/to/service-account.json"
```

Or use Google defaults:

```bash
export GOOGLE_APPLICATION_CREDENTIALS="/path/to/service-account.json"
export GOOGLE_CLOUD_PROJECT="project_id"
```

Or use gcloud application-default credentials:

```bash
gcloud auth application-default login
gcloud config set project project_id
```

Notes:
- For benchmark tasks such as Spider 2.0-Lite, the per-task dataset name is taken from the task metadata. `NL2SQL_BIGQUERY_DATASET` is optional when the task already names the dataset.
- BigQuery execution still requires authentication. A dataset name alone is not enough.
- Project and credentials can come from `NL2SQL_*`, `GOOGLE_*`, or local gcloud defaults.

## 5) Smoke tests

```bash
python -m pytest tests/test_exec_profile.py tests/test_lint_normalize.py \
  tests/test_orchestrator.py tests/test_metrics.py
```

## 6) Runtime notes

- Non-sqlite/duckdb execution requires connectors + env vars.
- Availability checks also require connector libs and valid credential file paths.
- For BigQuery benchmark tasks, the dataset can come from task metadata, but you still need project + authentication config.
- For Snowflake benchmark tasks, the database can come from task metadata.
- If config missing, execution skips with a warning; evaluation metrics return 0 for those items.
- The CLI auto-loads `.env` if it exists in the working directory.
- Budgeting is per task (each task gets its own cost/time cap).
- CacheSaver reuses OpenAI responses and is enabled by default for OpenAI.
- Disable with `NL2SQL_CACHE=0` if needed.
- Default log file path is `logs/nl2sql.log`; override with `NL2SQL_LOG_PATH` or `--log-path`.
- Candidate generation can be parallelized with `--candidate-parallelism` (default: 4).
- Default cache namespace: `nl2sql:<dataset>:<model>`; override with `NL2SQL_CACHE_NAMESPACE`.
- If you see `interrupted` during execution match, set `NL2SQL_EXEC_TIMEOUT_EXTENDED=90` (or higher) to allow one retry with a longer timeout.

## 7) Run (single entrypoint)

Use the repo entrypoint:

```bash
./bin/nl2sql --dataset spider2_lite --data-dir /tmp/nl2sql-test --limit 2
```

Provider selection:
- Default provider is `openai`, which requires `OPENAI_API_KEY`.
- `--provider auto` uses OpenAI if `OPENAI_API_KEY` is set, else Anthropic if `ANTHROPIC_API_KEY` is set, else no LLM.
- Override with `--provider openai` or `--provider anthropic`.

Verbose logging (stdout):

```bash
./bin/nl2sql --dataset spider2_lite --data-dir /tmp/nl2sql-test --limit 2 --verbose
```

File logging (default path is `logs/nl2sql.log`):

```bash
./bin/nl2sql --dataset spider2_lite --data-dir /tmp/nl2sql-test --limit 2 --log-path runs/run.log
```

CacheSaver (OpenAI only):

```bash
NL2SQL_CACHE=1 ./bin/nl2sql --dataset spider2_lite --data-dir /tmp/nl2sql-test --limit 2 --provider openai
```

Optional cache controls:

```bash
./bin/nl2sql --dataset spider2_lite --data-dir /tmp/nl2sql-test --limit 2 \
  --provider openai --cache --cache-dir .cache/nl2sql --cache-namespace run1
```

Debug cache hits (requires `--verbose`):

```bash
NL2SQL_CACHE=1 ./bin/nl2sql --dataset spider2_lite --data-dir /tmp/nl2sql-test --limit 2 --provider openai --verbose
```

If you see a permission error, run `chmod +x bin/nl2sql` once.

## 8) SQLite local run

No credentials needed. Provide a dataset that points at sqlite files:

```bash
./bin/nl2sql --dataset spider2_lite --data-dir /path/to/data --limit 1
```

## 9) Real benchmark datasets

Download and use real NL2SQL benchmarks:

```bash
./bin/setup-datasets all
```

### Available datasets

| Dataset | Tasks | Description |
|---------|-------|-------------|
| `spider2_lite` | ~547 | Spider 2.0-Lite (SQLite/BigQuery/Snowflake) |
| `bird_minidev` | 500 | BIRD Mini-Dev SQLite (11 databases) |

### Spider 2.0-Lite

Enterprise text-to-SQL benchmark with 547 complex tasks.

```bash
./bin/setup-datasets spider2_lite
./bin/nl2sql --dataset spider2_lite --data-dir data/spider2_lite
```

Notes:
- SQLite tasks (~135) work locally without credentials
- BigQuery tasks (~214) require Google Cloud credentials - see [BigQuery Guideline](https://github.com/xlang-ai/Spider2/blob/main/assets/Bigquery_Guideline.md)
- Snowflake tasks (~198) require Snowflake access - see [Snowflake Guideline](https://github.com/xlang-ai/Spider2/blob/main/assets/Snowflake_Guideline.md)

### BIRD Mini-Dev

High-quality text-to-SQL benchmark with 500 tasks across 11 databases.

```bash
./bin/setup-datasets bird_minidev
./bin/nl2sql --dataset bird_minidev --data-dir data/bird_minidev
```

Features:
- Difficulty distribution: 30% simple, 50% moderate, 20% challenging
- Includes R-VES (efficiency) and Soft F1 metrics
- All SQLite, works locally without credentials

### Download options

```bash
# Download all datasets
./bin/setup-datasets all

# Download specific dataset
./bin/setup-datasets spider2_lite
./bin/setup-datasets bird_minidev

# Clean and re-download
./bin/setup-datasets --clean all

# Custom data directory
./bin/setup-datasets -d /path/to/data bird_minidev
```
