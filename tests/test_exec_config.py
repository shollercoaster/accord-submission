from nl2sql.eval import spider2_lite
from nl2sql.tools import exec as exec_tools
from nl2sql.tools.exec import _resolve_bigquery_target, _resolve_snowflake_config, check_exec_available


def test_spider2_loader_uses_remote_db_name_as_exec_target(tmp_path):
    data_dir = tmp_path
    (data_dir / 'dev.json').write_text(
        '[{"instance_id":"bq001","db":"ga4","question":"q"},'
        ' {"instance_id":"sf001","db":"PATENTS","question":"q2"}]'
    )

    tasks = spider2_lite.load_tasks(str(data_dir))

    assert tasks[0].dialect == 'bigquery'
    assert tasks[0].db_id == 'ga4'
    assert tasks[0].db_path == 'ga4'
    assert tasks[1].dialect == 'snowflake'
    assert tasks[1].db_id == 'PATENTS'
    assert tasks[1].db_path == 'PATENTS'


def test_bigquery_target_uses_task_dataset(monkeypatch):
    monkeypatch.setenv('NL2SQL_BIGQUERY_PROJECT', 'demo-project')

    project, dataset, location, credentials_path = _resolve_bigquery_target('ga4')

    assert project == 'demo-project'
    assert dataset == 'ga4'
    assert location is None
    assert credentials_path is None


def test_bigquery_exec_requires_auth_even_with_task_dataset(monkeypatch):
    monkeypatch.setenv('NL2SQL_BIGQUERY_PROJECT', 'demo-project')
    monkeypatch.delenv('NL2SQL_BIGQUERY_DATASET', raising=False)
    monkeypatch.delenv('NL2SQL_BIGQUERY_CREDENTIALS', raising=False)
    monkeypatch.delenv('GOOGLE_APPLICATION_CREDENTIALS', raising=False)
    monkeypatch.delenv('GOOGLE_CLOUD_PROJECT', raising=False)
    monkeypatch.setattr(exec_tools, '_default_adc_credentials_path', lambda: None)
    monkeypatch.setattr(exec_tools, '_default_gcloud_project', lambda: None)
    monkeypatch.setattr(exec_tools, '_has_bigquery_driver', lambda: True)

    ok, reason = check_exec_available('bigquery', 'ga4')

    assert ok is False
    assert reason == 'missing bigquery authentication config'


def test_bigquery_exec_accepts_adc_defaults(monkeypatch, tmp_path):
    credentials_path = tmp_path / 'adc.json'
    credentials_path.write_text('{}')
    monkeypatch.delenv('NL2SQL_BIGQUERY_PROJECT', raising=False)
    monkeypatch.delenv('NL2SQL_BIGQUERY_CREDENTIALS', raising=False)
    monkeypatch.delenv('GOOGLE_APPLICATION_CREDENTIALS', raising=False)
    monkeypatch.delenv('GOOGLE_CLOUD_PROJECT', raising=False)
    monkeypatch.setattr(exec_tools, '_default_gcloud_project', lambda: 'demo-project')
    monkeypatch.setattr(exec_tools, '_default_adc_credentials_path', lambda: str(credentials_path))
    monkeypatch.setattr(exec_tools, '_has_bigquery_driver', lambda: True)

    ok, reason = check_exec_available('bigquery', 'ga4')

    assert ok is True
    assert reason is None


def test_snowflake_config_uses_task_database_override(monkeypatch):
    monkeypatch.setenv('NL2SQL_SNOWFLAKE_ACCOUNT', 'acct')
    monkeypatch.setenv('NL2SQL_SNOWFLAKE_USER', 'user')
    monkeypatch.setenv('NL2SQL_SNOWFLAKE_PASSWORD', 'pw')
    monkeypatch.setenv('NL2SQL_SNOWFLAKE_DATABASE', 'DEFAULT_DB')

    config = _resolve_snowflake_config('PATENTS')

    assert config is not None
    assert config['database'] == 'PATENTS'
