"""Query classifier for routing to specialized agents.

Detects structural patterns that benefit from specialized prompts
rather than a one-size-fits-all approach.
"""
from __future__ import annotations

import re
import logging
from dataclasses import dataclass
from enum import Enum
from typing import List

logger = logging.getLogger("nl2sql")


class QueryType(Enum):
    """Types of queries that benefit from specialized handling."""
    STANDARD = "standard"           # Default - use standard spec agent
    ANTI_JOIN = "anti_join"         # "X that do NOT have Y" → NOT IN / NOT EXISTS
    SET_EXCEPT = "set_except"       # "X except Y" → EXCEPT
    SET_INTERSECT = "set_intersect" # "X that also Y" → INTERSECT
    SET_UNION = "set_union"         # "X or Y" → UNION
    RANKING = "ranking"             # "top N by X" → window functions or LIMIT


@dataclass
class ClassificationResult:
    """Result of query classification."""
    query_type: QueryType
    confidence: float  # 0.0 - 1.0
    patterns_matched: List[str]
    suggested_approach: str


# Pattern definitions - ordered by specificity
ANTI_JOIN_PATTERNS = [
    (r'\b(?:do\s+)?not\s+have\b', 0.9),
    (r'\b(?:does\s+)?not\s+own\b', 0.9),
    (r'\bwithout\s+(?:any\s+)?', 0.85),
    (r"\bdon'?t\s+have\b", 0.9),
    (r"\bdoesn'?t\s+(?:have|own)\b", 0.9),
    (r'\bnever\s+(?:had|have|has)\b', 0.85),
    (r'\bexcept\s+(?:for\s+)?(?:those|records|entities|people|items)\s+(?:who|that|with)\b', 0.8),
    (r'\bnot\s+in\b', 0.7),
    (r'\bexclude\b', 0.7),
    (r'\bwho\s+(?:has|have)\s+no\b', 0.85),
    (r'\bthat\s+(?:has|have)\s+no\b', 0.85),
    (r'\bwho\s+(?:do|does)\s+not\b', 0.9),
]

SET_EXCEPT_PATTERNS = [
    (r'\bexcept\b(?!\s+(?:for|those|when))', 0.8),
    (r'\bbut\s+not\b', 0.75),
    (r'\bminus\b', 0.7),
]

SET_INTERSECT_PATTERNS = [
    (r'\bboth\s+.+\s+and\b', 0.85),
    (r'\bas\s+well\s+as\b', 0.7),
    (r'\bin\s+common\b', 0.8),
    (r'\balso\s+(?:have|has|had)\b', 0.75),
    (r'\band\s+also\b', 0.7),
]

SET_UNION_PATTERNS = [
    (r'\beither\s+.+\s+or\b', 0.8),
    (r'\bor\s+(?:also|alternatively)\b', 0.7),
    (r'\bcombine\b', 0.6),
]

RANKING_PATTERNS = [
    (r'\btop\s+\d+\b', 0.9),
    (r'\bbottom\s+\d+\b', 0.9),
    (r'\bfirst\s+\d+\b', 0.85),
    (r'\blast\s+\d+\b', 0.85),
    (r'\branked?\b', 0.7),
    (r'\bnth\b|\b\d+(?:st|nd|rd|th)\s+(?:highest|lowest|largest|smallest)\b', 0.85),
]


def _match_patterns(question: str, patterns: List[tuple]) -> tuple[float, List[str]]:
    """Match question against pattern list, return max confidence and matched patterns."""
    question_lower = question.lower()
    matched = []
    max_conf = 0.0
    
    for pattern, confidence in patterns:
        if re.search(pattern, question_lower):
            matched.append(pattern)
            max_conf = max(max_conf, confidence)
    
    return max_conf, matched


def classify_query(question: str) -> ClassificationResult:
    """Classify a question to determine optimal handling strategy.
    
    Returns classification with query type, confidence, and suggested approach.
    """
    # Check each pattern type
    anti_conf, anti_patterns = _match_patterns(question, ANTI_JOIN_PATTERNS)
    except_conf, except_patterns = _match_patterns(question, SET_EXCEPT_PATTERNS)
    intersect_conf, intersect_patterns = _match_patterns(question, SET_INTERSECT_PATTERNS)
    union_conf, union_patterns = _match_patterns(question, SET_UNION_PATTERNS)
    ranking_conf, ranking_patterns = _match_patterns(question, RANKING_PATTERNS)
    
    # ANTI_JOIN takes priority if it matches - exclusion queries are common
    # and "and also" can appear in questions that are primarily about exclusion
    if anti_conf >= 0.7:
        logger.info("query classified as %s (confidence=%.2f, patterns=%s)", 
                   QueryType.ANTI_JOIN.value, anti_conf, anti_patterns)
        return ClassificationResult(
            query_type=QueryType.ANTI_JOIN,
            confidence=anti_conf,
            patterns_matched=anti_patterns,
            suggested_approach="Use NOT IN subquery or NOT EXISTS",
        )
    
    # Find the best match among remaining types
    candidates = [
        (QueryType.SET_EXCEPT, except_conf, except_patterns,
         "Use EXCEPT to subtract result sets"),
        (QueryType.SET_INTERSECT, intersect_conf, intersect_patterns,
         "Use INTERSECT to find common rows"),
        (QueryType.SET_UNION, union_conf, union_patterns,
         "Use UNION to combine result sets"),
        (QueryType.RANKING, ranking_conf, ranking_patterns,
         "Use ROW_NUMBER() or LIMIT with ORDER BY"),
    ]
    
    # Sort by confidence
    candidates.sort(key=lambda x: x[1], reverse=True)
    best = candidates[0]
    
    # Only use specialized handling if confidence is high enough
    if best[1] >= 0.7:
        logger.info("query classified as %s (confidence=%.2f, patterns=%s)", 
                   best[0].value, best[1], best[2])
        return ClassificationResult(
            query_type=best[0],
            confidence=best[1],
            patterns_matched=best[2],
            suggested_approach=best[3],
        )
    
    # Default to standard
    return ClassificationResult(
        query_type=QueryType.STANDARD,
        confidence=1.0,
        patterns_matched=[],
        suggested_approach="Use standard spec generation",
    )


def needs_specialized_agent(classification: ClassificationResult) -> bool:
    """Check if this classification requires a specialized agent."""
    return classification.query_type != QueryType.STANDARD
