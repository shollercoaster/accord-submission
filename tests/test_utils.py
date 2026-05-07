import os

import pytest

from nl2sql.utils import extract_json, load_dotenv, normalize_whitespace


def test_extract_json():
    payload = extract_json("prefix {\"a\": 1} suffix")
    assert payload["a"] == 1


def test_extract_json_error():
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_normalize_whitespace():
    assert normalize_whitespace("a  b\n c") == "a b c"


def test_load_dotenv(tmp_path, monkeypatch):
    env_path = tmp_path / ".env"
    env_path.write_text(
        "\n".join(
            [
                "FOO=bar",
                "export BAZ='qux'",
                "KEEP=override",
                "# comment",
            ]
        )
    )
    monkeypatch.setenv("KEEP", "orig")
    monkeypatch.delenv("FOO", raising=False)
    monkeypatch.delenv("BAZ", raising=False)
    loaded = load_dotenv(str(env_path))
    assert loaded is True
    assert os.getenv("FOO") == "bar"
    assert os.getenv("BAZ") == "qux"
    assert os.getenv("KEEP") == "orig"
