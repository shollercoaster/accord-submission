from __future__ import annotations

import json
import os
from typing import Any, Dict, Iterable, List, Optional


def _load_json(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("data", "examples", "questions"):
            if key in data and isinstance(data[key], list):
                return data[key]
    raise ValueError("unsupported json format")


def _load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def load_records(path: str) -> List[Dict[str, Any]]:
    if path.endswith(".jsonl"):
        return _load_jsonl(path)
    return _load_json(path)


def _resolve_candidates(data_dir: str, candidates: Iterable[str]) -> Optional[str]:
    for name in candidates:
        if os.path.isabs(name) and os.path.isfile(name):
            return name
        candidate = os.path.join(data_dir, name)
        if os.path.isfile(candidate):
            return candidate
    return None


def resolve_data_path(data_dir: str, candidates: List[str]) -> str:
    if os.path.isfile(data_dir):
        return data_dir
    resolved = _resolve_candidates(data_dir, candidates)
    if resolved:
        return resolved
    json_files = [f for f in os.listdir(data_dir) if f.endswith(".json")]
    if len(json_files) == 1:
        return os.path.join(data_dir, json_files[0])
    jsonl_files = [f for f in os.listdir(data_dir) if f.endswith(".jsonl")]
    if len(jsonl_files) == 1:
        return os.path.join(data_dir, jsonl_files[0])
    raise FileNotFoundError("unable to resolve dataset file")


def infer_db_path(data_dir: str, db_id: str) -> str:
    roots = [
        data_dir,
        os.path.join(data_dir, "database"),
        os.path.join(data_dir, "databases"),
        os.path.join(data_dir, "db"),
        os.path.join(data_dir, "mini_dev_data", "dev_databases"),
        os.path.join(data_dir, "dev_databases"),
        os.path.join(data_dir, "resource", "databases"),
        os.path.join(data_dir, "resource", "databases", "sqlite"),
        os.path.join(data_dir, "resource", "databases", "spider2-localdb"),
        os.path.join(data_dir, "resource", "database"),
        os.path.join(data_dir, "resource", "db"),
    ]
    exts = ("sqlite", "db", "duckdb")
    checked = []
    seen = set()
    for root in roots:
        if not os.path.isdir(root):
            continue
        for ext in exts:
            candidate = os.path.join(root, f"{db_id}.{ext}")
            if candidate not in seen:
                seen.add(candidate)
                checked.append(candidate)
        nested = os.path.join(root, db_id)
        for sub in ("", "sqlite", "database", "databases"):
            base = os.path.join(nested, sub) if sub else nested
            for ext in exts:
                candidate = os.path.join(base, f"{db_id}.{ext}")
                if candidate not in seen:
                    seen.add(candidate)
                    checked.append(candidate)
    for candidate in checked:
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(f"db path not found for {db_id}")


def infer_doc_path(data_dir: str, name: Optional[str]) -> Optional[str]:
    if not name:
        return None
    if os.path.isabs(name) and os.path.isfile(name):
        return name
    roots = [
        data_dir,
        os.path.join(data_dir, "resource", "documents"),
        os.path.join(data_dir, "documents"),
        os.path.join(data_dir, "doc"),
        os.path.join(data_dir, "docs"),
    ]
    for root in roots:
        candidate = os.path.join(root, name)
        if os.path.isfile(candidate):
            return candidate
    return None


def load_text_snippet(path: Optional[str], max_chars: int = 4000) -> Optional[str]:
    if not path:
        return None
    with open(path, "r", encoding="utf-8") as handle:
        text = handle.read(max_chars + 1)
    if len(text) > max_chars:
        return text[:max_chars] + "..."
    return text
