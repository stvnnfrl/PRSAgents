"""Run both Stage 3 controllers on matched replicates with fitted Stage 1 scores."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from threadpoolctl import threadpool_limits

from cv_tools import TrainingCVEvaluator
from fixed_search import run_fixed
from harness import Dataset, SCENARIOS
from paired_contrasts import summarize
from qwen_prs_agent import local_model, run_search
from stage2_baselines import load_experts


def prepare_fixed(job):
    scenario, rep, root = job
    out = root / scenario / f"rep{rep}"
    target = out / "fixed"
    if target.exists():
        return
    path = Path("data") / scenario
    scores = Path("outputs/stage1") / scenario / f"rep{rep}" / "target_scores.csv"
    dataset = load_experts(Dataset(path, rep), scores)
    out.mkdir(parents=True, exist_ok=True)

    # write the whole run in scratch first so a cancelled worker leaves nothing to reuse
    with TemporaryDirectory(dir=out, prefix="fixed_work_") as scratch:
        staging = Path(scratch) / "fixed"

        # each worker gets one BLAS thread so the workers don't fight over the CPU
        with threadpool_limits(limits=1, user_api="blas"):
            run_fixed(dataset, staging)
        try:
            staging.rename(target)
        except OSError:
            if not target.exists():
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=SCENARIOS)
    parser.add_argument("--replicates", nargs="+", type=int, choices=range(10), default=range(10))
    parser.add_argument("--out", type=Path, default=Path("outputs/stage3"))
    parser.add_argument("--prepare-fixed", type=int, metavar="WORKERS",
                        help="Precompute only the seeded fixed search using CPU workers")
    args = parser.parse_args()
    if args.prepare_fixed is not None:
        if args.prepare_fixed < 1:
            parser.error("--prepare-fixed requires at least one worker")
        jobs = [(s, r, args.out) for s in dict.fromkeys(args.scenarios)
                for r in dict.fromkeys(args.replicates)]
        with ProcessPoolExecutor(max_workers=args.prepare_fixed) as pool:
            for _ in pool.map(prepare_fixed, jobs):
                pass
        return
    chat, identity = local_model()
    rows = []
    candidate_rows = []
    for scenario in dict.fromkeys(args.scenarios):
        for rep in dict.fromkeys(args.replicates):
            path = Path("data") / scenario
            scores = Path("outputs/stage1") / scenario / f"rep{rep}" / "target_scores.csv"
            out = args.out / scenario / f"rep{rep}"
            agent_out, fixed_out = out / "qwen", out / "fixed"

            # both searches use the same five Stage 1 scores for this replicate
            dataset = load_experts(Dataset(path, rep), scores)
            with threadpool_limits(limits=1, user_api="blas"):
                # reuse a finished trace when resuming a batch; an interrupted search starts over
                trace_path = agent_out / "trace.json"
                agent = json.loads(trace_path.read_text(encoding="utf-8")) if trace_path.exists() else {}
                run_identity = {**identity, "data": str(path), "replicate": rep, "scores": str(scores)}
                if agent.get("status") != "complete":
                    agent = run_search(TrainingCVEvaluator(dataset), agent_out,
                                       chat=chat, identity=run_identity)
                elif agent["identity"]["digest"] != identity["digest"]:
                    raise ValueError(f"Existing output has a different model digest: {trace_path}")
                # the CPU search can be precomputed with --prepare-fixed
                fixed_path = fixed_out / "cv_results.json"
                fixed = (json.loads(fixed_path.read_text(encoding="utf-8")) if fixed_path.exists()
                         else run_fixed(dataset, fixed_out))
            # keep every CV candidate and add validation scores only for models we confirmed
            for controller, result in (("qwen_agent", agent), ("fixed_search", fixed)):
                for candidate in result["experiments"]:
                    name = candidate["name"]
                    candidate_rows.append({
                        "scenario": scenario, "replicate": rep, "controller": controller,
                        **candidate, **result["confirmation"].get(name, {}),
                        "proposed": name == result["proposed"],
                        "selected": name == result["selected"],
                        "model_calls": result["model_calls"],
                        "search_fit_attempts": result["search_fit_attempts"],
                        "confirmation_fits": result["confirmation_fits"],
                    })
            # these are the three frozen choices that go into the paired comparison
            for method, result, selected in (
                ("stage2_moe", agent, agent["baseline"]),
                ("qwen_agent", agent, agent["selected"]),
                ("fixed_search", fixed, fixed["selected"]),
            ):
                metrics = result["confirmation"][selected]
                rows.append({
                    "scenario": scenario, "replicate": rep, "method": method,
                    "selected": selected, "score": metrics["validation_incremental_r2"],
                    "validation_mse": metrics["validation_mse"],
                    "development": (scenario, rep) == ("shared_effects", 0),
                })
            pd.DataFrame(rows).to_csv(args.out / "validation_results.csv", index=False)
            print(f"{scenario} rep{rep}: Qwen {agent['selected']} "
                  f"({agent['candidate_evaluations']} candidates, {agent['model_calls']} calls); "
                  f"fixed {fixed['selected']}", flush=True)
    results = pd.DataFrame(rows)
    pd.json_normalize(candidate_rows).to_csv(args.out / "candidate_comparison.csv", index=False)
    # we used shared effects replicate 0 to debug the search, so leave it out of assessment
    assessment = results[~results.development]
    if assessment.empty:
        return
    contrasts = []
    # flip the MSE sign so positive differences favor the candidate in both tables
    for metric, frame in (
        ("validation_incremental_r2", assessment),
        ("validation_mse_reduction", assessment.assign(score=-assessment.validation_mse)),
    ):
        for baseline, candidate in (("stage2_moe", "qwen_agent"), ("stage2_moe", "fixed_search"),
                                    ("fixed_search", "qwen_agent")):
            contrasts.append(summarize(frame, baseline, candidate).assign(
                metric=metric, baseline=baseline, candidate=candidate))
    pd.concat(contrasts, ignore_index=True).to_csv(args.out / "validation_contrasts.csv", index=False)


if __name__ == "__main__":
    main()
