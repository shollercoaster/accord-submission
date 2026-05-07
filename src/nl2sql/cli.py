from __future__ import annotations

import argparse
import json
import logging
import os
from typing import Any, Callable, Dict, Optional

from .config import Config
from .contracts import Task
from .eval import bird_interact, bird_minidev, spider, spider2_lite
from .eval.ablation import run_ablation_suite
from .eval.baselines import run_baseline_suite
from .eval.faithfulness import (
    compute_faithfulness_metrics,
    load_faithfulness_labels,
    write_adjudication_records,
)
from .eval.metrics import execution_match_details
from .logging_utils import setup_logging
from .llm_providers import (
    CacheConfig,
    create_anthropic_client,
    create_openai_client,
    create_openai_compatible_client,
    lookup_model_pricing,
)
from .model_registry import ModelRegistry
from .usage import UsageTracker
from .utils import load_dotenv, parse_bool

logger = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = ".cache/nl2sql"
DEFAULT_CACHE_NAMESPACE_TEMPLATE = "nl2sql:{dataset}:{model}"
DEFAULT_CACHE_BATCH_SIZE = 1


def _resolve_provider(name: str, base_url: Optional[str] = None) -> str:
    # If base_url is provided, use openai-compatible
    if base_url:
        return "openai-compatible"
    if name != "auto":
        return name
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    if os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic"
    return "none"


def _resolve_cache_config(args) -> Optional[CacheConfig]:
    env_flag = parse_bool(os.getenv("NL2SQL_CACHE"))
    if args.cache:
        enabled = True
    elif env_flag is not None:
        enabled = env_flag
    else:
        enabled = True
    if not enabled:
        return None
    cache_dir = args.cache_dir or os.getenv("NL2SQL_CACHE_DIR") or DEFAULT_CACHE_DIR
    namespace = args.cache_namespace or os.getenv("NL2SQL_CACHE_NAMESPACE")
    if not namespace:
        namespace = DEFAULT_CACHE_NAMESPACE_TEMPLATE.format(
            dataset=args.dataset, model=args.model
        )
    batch_size = args.cache_batch_size or int(
        os.getenv("NL2SQL_CACHE_BATCH_SIZE", str(DEFAULT_CACHE_BATCH_SIZE))
    )
    if batch_size <= 0:
        raise ValueError("cache batch size must be positive")
    return CacheConfig(
        enabled=True,
        cache_dir=cache_dir,
        namespace=namespace,
        batch_size=batch_size,
    )


def _resolve_pricing(args) -> tuple[float, float]:
    """Resolve per-1k token pricing from CLI flags, falling back to model table.

    CLI flags override the table when explicitly non-zero. When both flags are
    0.0 (the argparse default), we look up known pricing for args.model so
    cost reporting reflects real spend instead of $0.00.
    """
    in_cost = args.input_cost_per_1k
    out_cost = args.output_cost_per_1k
    if in_cost == 0.0 and out_cost == 0.0:
        in_cost, out_cost = lookup_model_pricing(args.model)
        if in_cost == 0.0 and out_cost == 0.0:
            logger.warning(
                "no pricing found for model=%s; cost tracking will report $0.00. "
                "Pass --input-cost-per-1k/--output-cost-per-1k or extend MODEL_PRICING_USD_PER_1K.",
                args.model,
            )
        else:
            logger.info(
                "resolved pricing for model=%s: input=$%.5f/1K output=$%.5f/1K",
                args.model,
                in_cost,
                out_cost,
            )
    return in_cost, out_cost


def _build_llm(
    args, tracker: UsageTracker, provider: str, cache_cfg: Optional[CacheConfig]
):
    if provider == "none":
        return None
    in_cost, out_cost = _resolve_pricing(args)
    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required for provider=openai")
        return create_openai_client(
            model=args.model,
            api_key=api_key,
            tracker=tracker,
            input_cost_per_1k=in_cost,
            output_cost_per_1k=out_cost,
            cache=cache_cfg,
        )
    if provider == "anthropic":
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY is required for provider=anthropic")
        return create_anthropic_client(
            model=args.model,
            api_key=api_key,
            tracker=tracker,
            input_cost_per_1k=in_cost,
            output_cost_per_1k=out_cost,
        )
    if provider == "openai-compatible":
        if not args.base_url:
            raise ValueError("--base-url is required for openai-compatible provider")
        # TODO: Add caching support for openai-compatible provider.
        # Currently only OpenAI provider supports cachesaver.
        return create_openai_compatible_client(
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            tracker=tracker,
            input_cost_per_1k=in_cost,
            output_cost_per_1k=out_cost,
        )
    raise ValueError("unsupported provider")


def _print_metrics(metrics: Dict[str, Any]) -> None:
    print(json.dumps(metrics, indent=2))


def _augment_standard_metrics(tasks, solutions, metrics: Dict[str, Any], args) -> Dict[str, Any]:
    enriched = dict(metrics)
    if args.write_adjudication:
        write_adjudication_records(args.write_adjudication, tasks, solutions)
    if args.faithfulness_labels:
        labels = load_faithfulness_labels(args.faithfulness_labels)
        execution_flags: Dict[str, bool] = {}
        for task in tasks:
            if not task.gold_sql or not task.db_path:
                continue
            solution = next((item for item in solutions if item.task_id == task.task_id), None)
            if solution is None:
                continue
            match, _details = execution_match_details(
                task.db_path,
                solution.candidate.sql,
                task.gold_sql,
                task.dialect,
            )
            execution_flags[task.task_id] = match
        enriched.update(
            compute_faithfulness_metrics(
                tasks,
                solutions,
                labels,
                execution_flags=execution_flags,
            )
        )
    return enriched


def main() -> None:
    if not load_dotenv():
        repo_root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "..")
        )
        load_dotenv(os.path.join(repo_root, ".env"))
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["canary", "spider", "spider2_lite", "bird_minidev", "bird_interact"],
    )
    parser.add_argument("--data-dir", required=True)
    parser.add_argument(
        "--provider",
        default="openai",
        choices=["auto", "none", "openai", "anthropic", "openai-compatible"],
    )
    parser.add_argument("--model", default="gpt-4o")
    parser.add_argument(
        "--base-url",
        default=None,
        help="Base URL for OpenAI-compatible API (e.g., http://localhost:8000/v1)",
    )
    parser.add_argument(
        "--api-key", default=None, help="API key for OpenAI-compatible providers"
    )
    parser.add_argument("--cost-cap", type=float, default=1.0)
    parser.add_argument("--wall-time", type=int, default=60)
    parser.add_argument("--max-candidates", type=int, default=24)
    parser.add_argument("--max-rounds", type=int, default=2)
    parser.add_argument("--exec-timeout", type=int, default=20)
    parser.add_argument("--sample-limit", type=int, default=200)
    parser.add_argument("--early-stop", type=float, default=0.85)
    parser.add_argument(
        "--repair-alignment-threshold",
        type=float,
        default=0.7,
        help=(
            "Alignment score below which the repair branch fires on an "
            "executable candidate. Set to 0.0 to disable the low-alignment "
            "trigger (exec-fail trigger remains active)."
        ),
    )
    parser.add_argument(
        "--candidate-parallelism",
        type=int,
        default=int(os.getenv("NL2SQL_CANDIDATE_PARALLELISM", "4")),
    )
    parser.add_argument("--input-cost-per-1k", type=float, default=0.0)
    parser.add_argument("--output-cost-per-1k", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--skip", type=int, default=0, help="Skip first N tasks")
    parser.add_argument(
        "--tasks",
        type=str,
        default="",
        help="Comma-separated task IDs to run (e.g., '13,16,22,23')",
    )
    parser.add_argument("--submission-dir", default="")
    parser.add_argument("--submission-path", default="")
    parser.add_argument(
        "--experiment",
        default="standard",
        choices=["standard", "ablation", "baselines"],
        help="Run the normal evaluator, the paper ablation suite (A0-A4), or the B0-B9 baseline suite.",
    )
    parser.add_argument("--faithfulness-labels", default="")
    parser.add_argument("--write-adjudication", default="")
    parser.add_argument("--test-suite-repo", default=os.getenv("NL2SQL_TEST_SUITE_REPO", ""))
    parser.add_argument("--auto-fetch-test-suite", action="store_true")
    parser.add_argument(
        "--log-path", default=os.getenv("NL2SQL_LOG_PATH", "logs/nl2sql.log")
    )
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--cache-namespace", default=None)
    parser.add_argument("--cache-batch-size", type=int, default=None)
    parser.add_argument(
        "--model-config", default=None, help="Path to YAML/TOML model config file"
    )
    args = parser.parse_args()
    setup_logging(args.log_path or None, args.verbose)

    # Check for model config file
    registry: Optional[ModelRegistry] = None
    model_config_path = args.model_config or os.environ.get("NL2SQL_MODEL_CONFIG")
    if model_config_path:
        from .model_config import load_model_config

        try:
            registry = load_model_config(model_config_path)
            logger.info("Loaded model config from %s", model_config_path)
        except Exception as exc:
            logger.error("Failed to load model config: %s", exc)
            raise

    provider = _resolve_provider(args.provider, args.base_url)
    cache_cfg = _resolve_cache_config(args)
    if cache_cfg is not None and provider != "openai":
        logger.warning("cachesaver only supports OpenAI; cache disabled")
        cache_cfg = None
    logger.debug(
        "cachesaver enabled=%s namespace=%s dir=%s batch_size=%s",
        bool(cache_cfg),
        cache_cfg.namespace if cache_cfg else None,
        cache_cfg.cache_dir if cache_cfg else None,
        cache_cfg.batch_size if cache_cfg else None,
    )

    resolved_in_cost, resolved_out_cost = _resolve_pricing(args)
    cfg = Config(
        cost_cap_usd=args.cost_cap,
        wall_time_cap_s=args.wall_time,
        max_candidates=args.max_candidates,
        max_rounds=args.max_rounds,
        exec_timeout_s=args.exec_timeout,
        sample_limit=args.sample_limit,
        early_stop_confidence=args.early_stop,
        input_cost_per_1k=resolved_in_cost,
        output_cost_per_1k=resolved_out_cost,
        candidate_parallelism=args.candidate_parallelism,
        repair_alignment_threshold=args.repair_alignment_threshold,
    )

    # Create LLM factory - either from registry or traditional provider
    llm_factory: Callable[[UsageTracker], Any]
    if registry is not None:
        # When using model config, create LLMClient wrapper from registry
        from .llm import LLMClient

        def _from_registry(task_tracker: UsageTracker):
            # Get default provider and wrap as LLMClient for compatibility
            provider_obj = registry.default
            if provider_obj is None:
                from .model_registry import ModelRole

                provider_obj = registry.get_with_fallback(ModelRole.REASONER)
            return LLMClient(
                complete_fn=provider_obj.complete,
                name=provider_obj.model_id,
                tracker=task_tracker,
            )

        llm_factory = _from_registry
    else:

        def _from_provider(task_tracker: UsageTracker):
            return _build_llm(args, task_tracker, provider, cache_cfg)

        llm_factory = _from_provider

    if args.dataset == "canary":
        spider_tasks = spider.load_tasks(args.data_dir)
        if args.limit:
            spider_tasks = spider_tasks[: args.limit]
        if args.experiment == "ablation":
            _print_metrics(run_ablation_suite(spider_tasks, cfg, llm_factory=llm_factory))
            return
        if args.experiment == "baselines":
            _print_metrics(run_baseline_suite(spider_tasks, cfg, llm_factory=llm_factory))
            return
        solutions, metrics = spider.evaluate(
            spider_tasks,
            cfg,
            llm_factory=llm_factory,
            data_dir=args.data_dir,
            test_suite_repo_path=args.test_suite_repo or None,
            auto_fetch_test_suite=args.auto_fetch_test_suite,
        )
        _print_metrics(_augment_standard_metrics(spider_tasks, solutions, metrics, args))
        return
    if args.dataset == "spider":
        spider_tasks = spider.load_tasks(args.data_dir)
        if args.tasks:
            # Run specific task IDs
            task_ids = set(int(t.strip()) for t in args.tasks.split(",") if t.strip())
            spider_tasks = [t for i, t in enumerate(spider_tasks) if i in task_ids]
        else:
            if args.skip:
                spider_tasks = spider_tasks[args.skip :]
            if args.limit:
                spider_tasks = spider_tasks[: args.limit]
        if args.experiment == "ablation":
            _print_metrics(run_ablation_suite(spider_tasks, cfg, llm_factory=llm_factory))
            return
        if args.experiment == "baselines":
            _print_metrics(run_baseline_suite(spider_tasks, cfg, llm_factory=llm_factory))
            return
        solutions, metrics = spider.evaluate(
            spider_tasks,
            cfg,
            llm_factory=llm_factory,
            data_dir=args.data_dir,
            test_suite_repo_path=args.test_suite_repo or None,
            auto_fetch_test_suite=args.auto_fetch_test_suite,
        )
        _print_metrics(_augment_standard_metrics(spider_tasks, solutions, metrics, args))
        return
    if args.dataset == "spider2_lite":
        spider2_tasks = spider2_lite.load_tasks(args.data_dir)
        if args.tasks:
            # Filter by task_id (string IDs like "local002", "bq011")
            task_ids = set(t.strip() for t in args.tasks.split(",") if t.strip())
            spider2_tasks = [t for t in spider2_tasks if t.task_id in task_ids]
        elif args.limit:
            spider2_tasks = spider2_tasks[: args.limit]
        if args.experiment == "ablation":
            _print_metrics(run_ablation_suite(spider2_tasks, cfg, llm_factory=llm_factory))
            return
        if args.experiment == "baselines":
            _print_metrics(run_baseline_suite(spider2_tasks, cfg, llm_factory=llm_factory))
            return
        solutions, metrics = spider2_lite.evaluate(
            spider2_tasks, cfg, llm_factory=llm_factory
        )
        if args.submission_dir:
            spider2_lite.write_submission(solutions, args.submission_dir)
        _print_metrics(_augment_standard_metrics(spider2_tasks, solutions, metrics, args))
        return
    if args.dataset == "bird_minidev":
        bird_tasks = bird_minidev.load_tasks(args.data_dir)
        if args.tasks:
            task_ids = set(t.strip() for t in args.tasks.split(",") if t.strip())
            bird_tasks = [t for t in bird_tasks if t.task_id in task_ids]
        else:
            if args.skip:
                bird_tasks = bird_tasks[args.skip :]
            if args.limit:
                bird_tasks = bird_tasks[: args.limit]
        if args.experiment == "ablation":
            _print_metrics(run_ablation_suite(bird_tasks, cfg, llm_factory=llm_factory))
            return
        if args.experiment == "baselines":
            _print_metrics(run_baseline_suite(bird_tasks, cfg, llm_factory=llm_factory))
            return
        solutions, metrics = bird_minidev.evaluate(
            bird_tasks, cfg, llm_factory=llm_factory
        )
        if args.submission_path:
            bird_minidev.write_submission(bird_tasks, solutions, args.submission_path)
        _print_metrics(_augment_standard_metrics(bird_tasks, solutions, metrics, args))
        return
    if args.dataset == "bird_interact":
        interact_tasks = bird_interact.load_tasks(args.data_dir)
        if args.limit:
            interact_tasks = interact_tasks[: args.limit]
        experiment_tasks = [
            Task(
                task_id=task.task_id,
                question=task.question,
                db_id=task.db_id,
                dialect=task.dialect,
                db_path=task.db_path,
                gold_sql=task.gold_sql,
                meta={**dict(task.meta), "mode": task.mode, "history": list(task.history)},
            )
            for task in interact_tasks
        ]
        if args.experiment == "ablation":
            _print_metrics(run_ablation_suite(experiment_tasks, cfg, llm_factory=llm_factory))
            return
        if args.experiment == "baselines":
            _print_metrics(run_baseline_suite(experiment_tasks, cfg, llm_factory=llm_factory))
            return
        solutions, metrics = bird_interact.evaluate(
            interact_tasks, cfg, llm_factory=llm_factory
        )
        if args.submission_path:
            bird_interact.write_submission(
                interact_tasks, solutions, args.submission_path
            )
        _print_metrics(_augment_standard_metrics(interact_tasks, solutions, metrics, args))


if __name__ == "__main__":
    main()
