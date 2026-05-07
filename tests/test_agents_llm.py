from nl2sql.agents.generator import generate_candidates
from nl2sql.agents.planner import plan_sql
from nl2sql.agents.repair import repair_candidate
from nl2sql.agents.spec import build_spec
from nl2sql.agents.verifier import verify_candidate
from nl2sql.config import Config
from nl2sql.contracts import Evidence, ExecResult, Task
from nl2sql.llm import LLMClient


class QueueLLM:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.prompts = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.outputs.pop(0)


def test_agents_with_llm(sample_db):
    # Note: generator now does direct spec-to-sql for c1, so fewer LLM calls needed
    queue = QueueLLM(
        [
            # 1. SpecGen
            '{"intent_summary":"list items","select":[{"column":"name","aggregation":null,"alias":null}],"from_tables":["items"],"where":[],"group_by":[],"order_by":[],"limit":1}',
            # 2. Planner
            '{"steps":["SELECT name","FROM items","LIMIT 1"]}',
            # 3. Verifier (generator uses spec-to-sql, no LLM call for max_candidates=1)
            '{"alignment_score":0.9,"issues":[]}',
            # 4. Repair
            '{"sql":"SELECT name FROM items LIMIT 1"}',
        ]
    )
    llm = LLMClient(complete_fn=queue)
    task = Task(task_id="1", question="list items", db_id="sample", dialect="sqlite", db_path=sample_db)
    evidence = Evidence(tables=["items"], columns=["items.name"])
    spec = build_spec(task, evidence, llm=llm)
    plan = plan_sql(spec, evidence, llm=llm)
    candidates = generate_candidates(spec, plan, evidence, Config(max_candidates=1), llm=llm)
    assert candidates
    exec_result = ExecResult(status="ok", columns=["name"], sample_rows=[["alpha"]])
    report = verify_candidate(spec, candidates[0], exec_result, llm=llm)
    assert report.alignment_score > 0
    repair_result = repair_candidate(spec, plan, evidence, candidates[0], llm=llm)
    assert repair_result.candidate.sql

    prompt_text = "\n".join(queue.prompts).lower()
    banned_tokens = [
        "has_pet",
        "pettype",
        "students_with_dogs",
        "car_makers",
        "concert_singer",
        "yash chopra",
    ]
    for token in banned_tokens:
        assert token not in prompt_text
