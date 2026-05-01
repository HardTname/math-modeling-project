"""Command-line entry point for the full modeling pipeline."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

from campus_social.config import load_config, resolve_existing_path, resolve_output_path
from campus_social.graph_build import build_social_graph
from campus_social.io_excel import read_campus_excel
from campus_social.native_loader import native_status_text
from campus_social.progress import ProgressBar
from campus_social.q1_community import run_q1
from campus_social.q2_recommend import run_q2
from campus_social.q3_diffusion import run_q3
from campus_social.q4_push_opt import run_q4
from campus_social.report_writer import write_overall_summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Campus social network modeling pipeline.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML configuration.")
    parser.add_argument("--input", default=None, help="Path to the input Excel workbook.")
    parser.add_argument("--output", default=None, help="Directory for final outputs.")
    parser.add_argument("--progress", action=argparse.BooleanOptionalAction, default=None, help="Show progress bars.")
    parser.add_argument("--q3-iterations", type=int, default=None, help="Q3 Monte Carlo iterations.")
    parser.add_argument(
        "--q3-candidate-iterations",
        type=int,
        default=None,
        help="Q3 candidate validation Monte Carlo iterations.",
    )
    parser.add_argument("--q4-candidate-pool-size", type=int, default=None, help="Q4 active candidate pool size.")
    parser.add_argument("--q4-greedy-iterations", type=int, default=None, help="Q4 native greedy iterations.")
    parser.add_argument("--q4-python-iterations", type=int, default=None, help="Q4 Python fallback greedy iterations.")
    parser.add_argument("--q4-final-iterations", type=int, default=None, help="Q4 final simulation iterations.")
    parser.add_argument(
        "--q4-stability-iterations",
        type=int,
        default=None,
        help="Q4 stability iterations per seed.",
    )
    parser.add_argument("--q4-stability-seeds", type=int, default=None, help="Q4 stability seed count.")
    parser.add_argument("--q4-progress-chunks", type=int, default=None, help="Q4 progress chunks per native batch.")
    parser.add_argument(
        "--q4-local-search",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run one-action replacement validation after greedy Q4 planning.",
    )
    parser.add_argument(
        "--q4-local-search-iterations",
        type=int,
        default=None,
        help="Q4 local replacement native iterations.",
    )
    parser.add_argument(
        "--q4-local-search-python-iterations",
        type=int,
        default=None,
        help="Q4 local replacement Python fallback iterations.",
    )
    parser.add_argument(
        "--q4-local-search-min-improvement",
        type=float,
        default=None,
        help="Minimum expected reached-user improvement required to adopt a local replacement.",
    )
    parser.add_argument(
        "--q4-local-search-rounds",
        type=int,
        default=None,
        help="Maximum rounds of Q4 local replacement search.",
    )
    parser.add_argument(
        "--q4-plan-validation",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run unified validation across Q4 candidate plans.",
    )
    parser.add_argument(
        "--q4-plan-validation-iterations",
        type=int,
        default=None,
        help="Q4 plan validation iterations per seed.",
    )
    parser.add_argument(
        "--q4-plan-validation-seeds",
        type=int,
        default=None,
        help="Q4 plan validation seed count.",
    )
    parser.add_argument(
        "--q4-plan-validation-top-k",
        type=int,
        default=None,
        help="Number of local-swap candidates to include in Q4 plan validation.",
    )
    return parser.parse_args(argv)


def _set_nested(config: dict, section: str, key: str, value: object | None) -> None:
    if value is None:
        return
    config.setdefault(section, {})[key] = value


def apply_cli_overrides(config: dict, args: argparse.Namespace) -> dict:
    """Apply optional command-line overrides to the loaded config."""

    _set_nested(config, "project", "progress", args.progress)
    _set_nested(config, "diffusion", "monte_carlo_iterations", args.q3_iterations)
    _set_nested(config, "diffusion", "candidate_validation_iterations", args.q3_candidate_iterations)
    _set_nested(config, "push", "candidate_pool_size", args.q4_candidate_pool_size)
    _set_nested(config, "push", "greedy_iterations_native", args.q4_greedy_iterations)
    _set_nested(config, "push", "greedy_iterations_python", args.q4_python_iterations)
    _set_nested(config, "push", "final_iterations", args.q4_final_iterations)
    _set_nested(config, "push", "stability_iterations_per_seed", args.q4_stability_iterations)
    _set_nested(config, "push", "stability_seed_count", args.q4_stability_seeds)
    _set_nested(config, "push", "progress_chunks", args.q4_progress_chunks)
    _set_nested(config, "push", "local_search_enabled", args.q4_local_search)
    _set_nested(config, "push", "local_search_iterations_native", args.q4_local_search_iterations)
    _set_nested(config, "push", "local_search_iterations_python", args.q4_local_search_python_iterations)
    _set_nested(config, "push", "local_search_min_improvement", args.q4_local_search_min_improvement)
    _set_nested(config, "push", "local_search_max_rounds", args.q4_local_search_rounds)
    _set_nested(config, "push", "plan_validation_enabled", args.q4_plan_validation)
    _set_nested(config, "push", "plan_validation_iterations_per_seed", args.q4_plan_validation_iterations)
    _set_nested(config, "push", "plan_validation_seed_count", args.q4_plan_validation_seeds)
    _set_nested(config, "push", "plan_validation_top_k", args.q4_plan_validation_top_k)
    return config


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = apply_cli_overrides(load_config(args.config), args)
    seed = int(cfg.get("project", {}).get("random_seed", 20260430))
    show_progress = bool(cfg.get("project", {}).get("progress", False))
    random.seed(seed)
    np.random.seed(seed)

    input_value = args.input or cfg.get("paths", {}).get("input", "data/校园圈抽样数据.xlsx")
    output_value = args.output or cfg.get("paths", {}).get("output", "runs/final")
    input_path = resolve_existing_path(input_value, config_path=args.config)
    output_dir = resolve_output_path(output_value)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[campus_social] input: {input_path}")
    print(f"[campus_social] output: {output_dir.resolve()}")
    print(f"[campus_social] {native_status_text()}")

    pipeline = ProgressBar(10000, "pipeline", enabled=show_progress)
    data = read_campus_excel(input_path)
    pipeline.update(500, detail="read input")
    graph = build_social_graph(data)
    pipeline.update(800, detail="build graph")
    print(f"[campus_social] graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")

    q1 = run_q1(graph, output_dir, cfg)
    pipeline.update(1800, detail="Q1")
    print("[campus_social] Q1 complete")
    q2 = run_q2(graph, output_dir, cfg)
    pipeline.update(2800, detail="Q2")
    print("[campus_social] Q2 complete")
    q3 = run_q3(graph, output_dir, cfg)
    pipeline.update(3800, detail="Q3")
    print("[campus_social] Q3 complete")
    q4 = run_q4(graph, output_dir, cfg, progress=pipeline, progress_start=3800, progress_end=9800)
    pipeline.update(9800, detail="Q4")
    print("[campus_social] Q4 complete")

    write_overall_summary(
        output_dir,
        {
            "Q1 社群发现": str(q1["summary"]),
            "Q2 好友推荐": str(q2["summary"]),
            "Q3 信息传播": str(q3["summary"]),
            "Q4 推送优化": str(q4["summary"]),
        },
    )
    pipeline.close("summary")
    print("[campus_social] summary complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
