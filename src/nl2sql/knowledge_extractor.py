"""Extract structured rules from external knowledge documents.

Parses optional rule text (for example, segmentation criteria) into SQL-safe
snippets that can be injected into generic prompts without schema assumptions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class SegmentRule:
    """A single segment classification rule."""
    segment_name: str
    conditions: List[str]  # SQL conditions like "recency = 1"


def extract_rfm_rules(external_knowledge: str) -> Optional[str]:
    """Extract RFM segmentation rules and convert to SQL CASE WHEN.
    
    Returns None if no RFM rules detected.
    Returns SQL CASE WHEN block if rules found.
    """
    if not external_knowledge or "rfm" not in external_knowledge.lower():
        return None
    
    rules = _parse_rfm_criteria(external_knowledge)
    if not rules:
        return None
    
    return _rules_to_sql_case(rules)


def _parse_rfm_criteria(text: str) -> List[SegmentRule]:
    """Parse RFM criteria from markdown text.
    
    Expected format:
    - **Segment Name**: description
      - Criteria: Recency = X and Frequency + Monetary score between Y and Z.
    """
    rules = []
    
    # Pattern: - **Segment Name**: ... followed by - Criteria: ...
    # The criteria may span multiple lines for OR conditions
    segment_pattern = re.compile(
        r'-\s*\*\*([^*]+)\*\*:[^\n]*\n\s*-\s*Criteria:\s*(.+?)(?=\n\n-\s*\*\*|\n##|\Z)',
        re.DOTALL
    )
    
    for match in segment_pattern.finditer(text):
        segment_name = match.group(1).strip()
        criteria_text = match.group(2).strip()
        
        conditions = _parse_criteria_text(criteria_text)
        if conditions:
            rules.append(SegmentRule(segment_name=segment_name, conditions=conditions))
    
    return rules


def _parse_criteria_text(criteria: str) -> List[str]:
    """Parse criteria text into SQL conditions.
    
    Examples:
    - "Recency = 1 and Frequency + Monetary score between 1 and 4"
    - "Recency = 4 or 5 and Frequency + Monetary score between 1 and 2"
    - "Recency = 1 and F+M between 5-6 OR Recency = 2 and F+M between 5-8"
    """
    conditions = []
    
    # Handle multi-line OR conditions (like Potential Loyalists)
    or_parts = re.split(r'\n\s*-?\s*OR\s+', criteria, flags=re.IGNORECASE)
    
    for part in or_parts:
        cond = _parse_single_criteria(part)
        if cond:
            conditions.append(cond)
    
    return conditions


def _parse_single_criteria(text: str) -> Optional[str]:
    """Parse a single criteria line into SQL condition."""
    text = text.strip()
    if not text:
        return None
    
    # Normalize text
    text = re.sub(r'\s+', ' ', text)
    
    # Extract recency condition
    recency_cond = _extract_recency(text)
    
    # Extract F+M condition
    fm_cond = _extract_fm_sum(text)
    
    if recency_cond and fm_cond:
        return f"{recency_cond} AND {fm_cond}"
    elif recency_cond:
        return recency_cond
    
    return None


def _extract_recency(text: str) -> Optional[str]:
    """Extract recency condition from text."""
    # "Recency = 4 or 5" or "Recency = 2 or 3" (check first - more specific)
    match = re.search(r'Recency\s*=\s*(\d)\s+or\s+(\d)', text, re.IGNORECASE)
    if match:
        return f"recency IN ({match.group(1)}, {match.group(2)})"
    
    # "Recency IN (4, 5)"
    match = re.search(r'Recency\s+IN\s*\(([^)]+)\)', text, re.IGNORECASE)
    if match:
        vals = match.group(1)
        return f"recency IN ({vals})"
    
    # "Recency = 1" (simple case - check last)
    match = re.search(r'Recency\s*=\s*(\d)', text, re.IGNORECASE)
    if match:
        return f"recency = {match.group(1)}"
    
    return None


def _extract_fm_sum(text: str) -> Optional[str]:
    """Extract Frequency + Monetary sum condition."""
    # "Frequency + Monetary score between 1 and 4"
    match = re.search(
        r'Frequency\s*\+\s*Monetary[^0-9]*between\s*(\d+)\s*and\s*(\d+)',
        text, re.IGNORECASE
    )
    if match:
        low, high = int(match.group(1)), int(match.group(2))
        values = list(range(low, high + 1))
        return f"(frequency + monetary) IN ({','.join(map(str, values))})"
    
    # "F+M between 5-6" style
    match = re.search(r'F\+M\s*between\s*(\d+)-(\d+)', text, re.IGNORECASE)
    if match:
        low, high = int(match.group(1)), int(match.group(2))
        values = list(range(low, high + 1))
        return f"(frequency + monetary) IN ({','.join(map(str, values))})"
    
    return None


def _rules_to_sql_case(rules: List[SegmentRule]) -> str:
    """Convert parsed rules to SQL CASE WHEN block."""
    lines = ["CASE"]

    for rule in rules:
        # Handle segments with OR conditions (multiple condition sets)
        if len(rule.conditions) > 1:
            combined = " OR ".join(f"({c})" for c in rule.conditions)
            lines.append(f'    WHEN {combined} THEN "{rule.segment_name}"')
        elif rule.conditions:
            lines.append(f'    WHEN {rule.conditions[0]} THEN "{rule.segment_name}"')
    
    lines.append("END AS RFM_Bucket")
    
    return "\n".join(lines)


def extract_rules_for_prompt(external_knowledge: str) -> Optional[str]:
    """Main entry point - extract any structured rules from external knowledge.
    
    Returns formatted text to inject into CTE generation prompt.
    Keeps guidance generic and schema-agnostic.
    """
    # Try RFM rules
    rfm_sql = extract_rfm_rules(external_knowledge)
    if rfm_sql:
        return (
            "EXTRACTED SEGMENTATION RULES:\n"
            "- Use these rule conditions exactly when building the segment CASE expression.\n"
            "- Keep segment labels exactly as written below.\n"
            "- Map identifiers/tables from the current schema; do not assume fixed table names.\n\n"
            f"{rfm_sql}\n"
        )
    
    return None
