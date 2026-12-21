"""Fixed seeded random-search comparison using the same CV tool and budget."""
import argparse
from itertools import product
import random
import time
from harness import Dataset
from stage2_baselines import load_experts
from cv_tools import TrainingCVEvaluator
from threadpoolctl import threadpool_limits


def run_fixed(dataset, out, *, budget=12, seed=0):
    started = time.monotonic()
    tool = TrainingCVEvaluator(dataset, budget=budget, seed=seed)
    configs = list(product(tool.PC_COUNTS, tool.PENALTIES, tool.GATES, tool.EXPERTS))
    random.Random(seed).shuffle(configs)
    for pc, penalty, gate, expert in configs:
        if tool.used >= tool.budget:
            break
        tool.evaluate(pc, penalty, gate, expert, reason="Fixed seeded random order")
    best = min((r for r in tool.records.values() if r["ok"]), key=lambda r: r["oof_mse"])
    return tool.finalize(best["name"], out, metadata={
        "search_seed": seed, "model_calls": 0, "search_seconds": time.monotonic() - started,
    })


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('data',nargs='?',default='data/shared_effects')
    ap.add_argument('--replicate', type=int, default=0)
    ap.add_argument('--budget',type=int,default=12)
    ap.add_argument('--scores');ap.add_argument('--out',default='outputs/fixed_search')
    a=ap.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        result = run_fixed(load_experts(Dataset(a.data, a.replicate), a.scores),
                           a.out, budget=a.budget)
    print(f"Selected {result['selected']} from {result['candidate_evaluations']} candidates.")
