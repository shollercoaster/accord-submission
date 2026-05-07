from __future__ import annotations

from typing import Optional, TYPE_CHECKING

from ..contracts import Evidence, Plan, Spec
from ..llm import LLMClient

if TYPE_CHECKING:
    from ..model_registry import ModelRegistry


def plan_sql(
    spec: Spec,
    evidence: Evidence,
    llm: Optional[LLMClient] = None,
    registry: Optional["ModelRegistry"] = None,
) -> Plan:
    # Resolve provider
    if registry is not None:
        from ..model_registry import ModelRole
        provider = registry.get_with_fallback(ModelRole.REASONER)
        complete_json = provider.complete_json
    elif llm is not None:
        complete_json = llm.complete_json
    else:
        complete_json = None
    
    if complete_json is None:
        steps = []
        # SELECT
        if spec.select:
            select_parts = []
            for s in spec.select:
                if s.aggregation:
                    select_parts.append(f"{s.aggregation}({s.column})")
                else:
                    select_parts.append(s.column)
            steps.append("SELECT " + ", ".join(select_parts))
        # FROM
        if spec.from_tables:
            steps.append(f"FROM {', '.join(spec.from_tables)}")
        elif evidence.tables:
            steps.append(f"FROM {evidence.tables[0]}")
        # WHERE
        if spec.where:
            steps.append("WHERE " + " AND ".join(f"{f.column} {f.op} {f.value}" for f in spec.where))
        # GROUP BY
        if spec.group_by:
            steps.append("GROUP BY " + ", ".join(spec.group_by))
        # ORDER BY
        if spec.order_by:
            steps.append("ORDER BY " + ", ".join(f"{o.column} {o.direction}" for o in spec.order_by))
        # LIMIT
        if spec.limit is not None:
            steps.append(f"LIMIT {spec.limit}")
        if spec.offset is not None and spec.offset > 0:
            steps.append(f"OFFSET {spec.offset}")
        return Plan(steps=steps)
    prompt = (
        "You are SQLPlanner. Return JSON {steps:[...]} describing a plan.\n"
        f"Spec: {spec}\n"
        f"Tables: {', '.join(evidence.tables)}\n"
        f"Columns: {', '.join(evidence.columns[:40])}\n"
        "Return JSON only."
    )
    try:
        payload = complete_json(prompt)
        steps = payload.get("steps", []) or []
        return Plan(steps=[str(step) for step in steps])
    except Exception:
        return Plan(steps=[])
