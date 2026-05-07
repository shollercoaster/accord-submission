"""Retrieved few-shot examples for SQL generation.

Provides an ExampleBank that loads examples from JSON and retrieves
the most relevant ones for a given question using TF-IDF cosine
similarity on question tokens and Jaccard similarity on tables used.
"""
from __future__ import annotations

import json
import logging
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence

logger = logging.getLogger("nl2sql")


@dataclass
class Example:
    """A single NL-to-SQL example."""
    question: str
    sql: str
    tables_used: List[str] = field(default_factory=list)
    sql_skeleton: str = ""

    def prompt_sql(self) -> str:
        """Return the schema-agnostic SQL form for prompts when available."""
        return self.sql_skeleton or self.sql

    def format_for_prompt(self) -> str:
        """Format this example for inclusion in a prompt."""
        if not self.sql_skeleton:
            return ""
        return f"Pattern SQL: {self.sql_skeleton}"


@dataclass
class ExampleBank:
    """Collection of NL-to-SQL examples with retrieval."""
    examples: List[Example] = field(default_factory=list)
    _token_cache: Dict[int, Counter] = field(default_factory=dict, repr=False)

    def _get_tokens(self, idx: int) -> Counter:
        if idx not in self._token_cache:
            self._token_cache[idx] = Counter(_tokenize(self.examples[idx].question))
        return self._token_cache[idx]


def _tokenize(text: str) -> List[str]:
    """Tokenize into lowercase alphanumeric tokens."""
    return [t.lower() for t in re.findall(r"[a-zA-Z0-9]+", text) if len(t) > 1]


def _cosine_similarity(a: Counter, b: Counter) -> float:
    """Cosine similarity between two token counters."""
    if not a or not b:
        return 0.0
    common = set(a.keys()) & set(b.keys())
    dot = sum(a[k] * b[k] for k in common)
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _jaccard_similarity(a: set, b: set) -> float:
    """Jaccard similarity between two sets."""
    if not a and not b:
        return 0.0
    intersection = len(a & b)
    union = len(a | b)
    return intersection / union if union > 0 else 0.0


def build_example_bank(examples_path: str | Path) -> ExampleBank:
    """Build an ExampleBank from a JSON file.

    Expected JSON format: list of objects with keys:
    - question: str
    - sql: str
    - tables_used: list[str] (optional)
    - sql_skeleton: str (optional)
    """
    path = Path(examples_path)
    if not path.exists():
        logger.warning("examples file not found: %s", path)
        return ExampleBank()

    with open(path) as f:
        data = json.load(f)

    if not isinstance(data, list):
        logger.warning("examples file must contain a JSON array")
        return ExampleBank()

    examples = []
    for item in data:
        if not isinstance(item, dict):
            continue
        question = str(item.get("question", ""))
        sql = str(item.get("sql", ""))
        if not question or not sql:
            continue
        tables = [str(t) for t in item.get("tables_used", [])]
        skeleton = str(item.get("sql_skeleton", ""))
        examples.append(Example(
            question=question,
            sql=sql,
            tables_used=tables,
            sql_skeleton=skeleton,
        ))

    logger.info("loaded %d examples from %s", len(examples), path)
    return ExampleBank(examples=examples)


def retrieve_examples(
    bank: ExampleBank,
    question: str,
    linked_tables: Sequence[str] = (),
    k: int = 3,
) -> List[Example]:
    """Retrieve the top-k most relevant examples for a question.

    Scoring combines:
    - TF-IDF cosine similarity on question tokens (weight 0.7)
    - Jaccard similarity on tables_used (weight 0.3)
    """
    if not bank.examples:
        return []

    q_tokens = Counter(_tokenize(question))
    q_tables = set(t.lower() for t in linked_tables)

    scored: List[tuple[float, int]] = []
    for i, ex in enumerate(bank.examples):
        ex_tokens = bank._get_tokens(i)
        text_sim = _cosine_similarity(q_tokens, ex_tokens)
        table_sim = _jaccard_similarity(q_tables, set(t.lower() for t in ex.tables_used)) if q_tables else 0.0
        score = 0.7 * text_sim + 0.3 * table_sim
        scored.append((score, i))

    scored.sort(reverse=True)
    top_k = scored[:k]
    return [bank.examples[i] for _, i in top_k if _ > 0.0]


def format_examples_for_prompt(examples: List[Example], max_examples: int = 3) -> str:
    """Format retrieved examples as a prompt section."""
    if not examples:
        return ""

    prompt_examples = [example for example in examples if example.sql_skeleton]
    if not prompt_examples:
        return ""

    lines = ["Here are some similar examples for reference:\n"]
    for i, ex in enumerate(prompt_examples[:max_examples], 1):
        lines.append(f"Example {i}:")
        lines.append(ex.format_for_prompt())
        lines.append("")
    return "\n".join(lines)
