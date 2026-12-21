"""Run the Stage 3 experiment with local Qwen and a bounded training-CV tool."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time
from urllib.request import urlopen

from ollama import Client
from threadpoolctl import threadpool_limits

from cv_tools import TrainingCVEvaluator
from harness import Dataset
from stage2_baselines import load_experts

OLLAMA_HOST = "http://127.0.0.1:11434"
MODEL = "qwen3:8b"
CHAT_OPTIONS = {"temperature": 0, "seed": 0, "num_predict": 400, "num_ctx": 8192}
MAX_TURNS = 16
PROMPT = """# Stage 3 MoEPRS search

Start with Stage 2. Look at its three training folds and pick one change worth testing. Keep the five source PRS fixed. The softmax gate uses genetic PCs only. Age and sex stay in the global additive part of the model.

## Pick an experiment

- You can change the number of gate PCs, the L2 penalty, the linear or quadratic gate, and the linear or signed-power expert scores. Change one setting at a time when you can, so you can tell what helped.
- For a gate change, look at residual PRS-by-PC1 correlations and the errors in each PC1 third. A residual correlation with PC1 alone is weak evidence for changing the gate.
- For an expert-score change, check whether the residuals still track the squared genetic prediction. Test a nonlinear option when the diagnostics give you a reason to try it.
- A positive `paired_mse_gain` means the candidate made smaller squared errors than Stage 2 on the same people. Check `fold_mse_gains` to see if the gain comes from one fold. The standard error describes these predictions. The search itself adds uncertainty.

## Use the tools

1. Start with `evaluate_variant`. In `reason`, say what you’re changing and why you think it will help. Call one tool per reply. A new candidate uses one slot. Stage 2 already counts toward the budget.
2. Read the result before choosing what to try next. Use `diagnose` to revisit a candidate or `history` to check what you’ve already tried. Look for gains that hold across folds and prefer the simpler model when the evidence is close.
3. Call `select_variant` before you run out of turns. Pick a successful candidate whose pooled out-of-fold MSE is at least as good as Stage 2. Keep Stage 2 if the alternatives don’t make a convincing case. Give a short reason based on the training CV results.

Use training CV for the whole search. Validation happens once, after you lock in a choice. Test results are held out.
"""


def run_search(evaluator, out, *, chat=None, max_turns=MAX_TURNS, identity=None):
    if max_turns < 1:
        raise ValueError("max_turns must be positive")
    started = time.monotonic()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    baseline = evaluator.records[evaluator.baseline_name]
    messages = [
        {"role": "system", "content": PROMPT},
        {"role": "user", "content": json.dumps({
            "baseline": baseline, "remaining": evaluator.budget - evaluator.used,
            "max_turns": max_turns,
        })},
    ]
    selection = None

    def evaluate_variant(n_pc: int, l2_gate: float, gate: str, expert: str, reason: str):
        """Evaluate a configuration on the same three folds as Stage 2.

        Args:
            n_pc: Gate PC count, one of 2, 3, 5, 10.
            l2_gate: Gate penalty, one of 0.001, 0.01, 0.1, 1.0.
            gate: PC basis, linear or quadratic.
            expert: Score basis, linear or power (signed power of 1.5).
            reason: Specific hypothesis based on the evidence so far.
        """
        if not reason.strip():
            raise ValueError("State a hypothesis")
        evidence = evaluator.evaluate(n_pc, l2_gate, gate, expert, reason)
        return {**evidence, "remaining": evaluator.budget - evaluator.used}

    def diagnose(name: str):
        """Return held-out diagnostic evidence for an already evaluated variant.

        Args:
            name: Candidate name returned in the baseline evidence or by evaluate_variant.
        """
        return evaluator.records[name]

    def history():
        """Read experiment hypotheses, results, failures and remaining budget."""
        return evaluator.history()

    def select_variant(name: str, reason: str):
        """Lock a successful candidate before the one-time validation confirmation.

        Args:
            name: Name of an already evaluated candidate.
            reason: Explain the choice using the training CV evidence.
        """
        nonlocal selection
        if name not in evaluator.predictions or not reason.strip():
            raise ValueError("Choose a successful candidate and give an evidence-based reason")
        if evaluator.records[name]["oof_mse"] > baseline["oof_mse"]:
            raise ValueError("Candidate has worse pooled OOF MSE than Stage 2")
        selection = {"name": name, "reason": reason, "source": "agent"}
        return selection

    tools = {fn.__name__: fn for fn in (evaluate_variant, diagnose, history, select_variant)}
    trace = {"identity": identity, "offline_smoke": chat is None, "options": CHAT_OPTIONS,
             "max_turns": max_turns, "messages": messages, "model_calls": 0,
             "model_call_timings": [], "status": "searching"}

    def save_trace():
        trace["seconds"] = time.monotonic() - started
        pending = out / "trace.json.tmp"
        pending.write_text(json.dumps(trace, indent=2, allow_nan=False), encoding="utf-8")
        pending.replace(out / "trace.json")

    save_trace()
    try:
        if chat is not None:
            for turn in range(max_turns):
                before = time.monotonic()
                trace["model_calls"] += 1
                reply = chat(messages, list(tools.values()))
                trace["model_call_timings"].append({
                    "seconds": time.monotonic() - before,
                    "prompt_tokens": reply.prompt_eval_count,
                    "output_tokens": reply.eval_count,
                })
                message = reply.message
                messages.append(message.model_dump(exclude_none=True))
                for call in message.tool_calls or []:
                    name = call.function.name
                    try:
                        if selection is not None:
                            raise ValueError("Selection is locked")
                        result = tools[name](**call.function.arguments)
                    except (KeyError, ValueError, TypeError, AttributeError, RuntimeError) as exc:
                        result = {"error": str(exc)}
                    messages.append({"role": "tool", "tool_name": name,
                                     "content": json.dumps(result, allow_nan=False)})
                if selection is None:
                    messages.append({"role": "user", "content": (
                        f"Turns left: {max_turns - turn - 1}. "
                        f"Candidate slots left: {evaluator.budget - evaluator.used}. "
                        "Call select_variant if ready or if this is your last turn."
                    )})
                save_trace()
                if selection is not None:
                    break
        if selection is None:
            selection = {"name": evaluator.baseline_name, "source": "fallback",
                         "reason": "Offline smoke test" if chat is None else
                                   "Qwen did not finalize within the turn limit"}
        trace["selection"] = selection
        save_trace()
        trace.update(evaluator.finalize(selection["name"], out))
        shutil.copyfile(out / "selected_predictions.csv", out / "predictions.csv")
        trace["status"] = "complete"
    except Exception as exc:
        trace.update(status="failed", error=str(exc))
        raise
    finally:
        save_trace()
    return trace


def local_model(model=MODEL):
    client = Client(host=OLLAMA_HOST, timeout=180)
    installed = next((m for m in client.list().models if m.model == model), None)
    if installed is None or str(installed.model).endswith("-cloud"):
        raise RuntimeError(f"Install the local model first: ollama pull {model}")
    with urlopen(f"{OLLAMA_HOST}/api/version", timeout=10) as response:
        server_version = json.load(response)["version"]
    try:
        gpu = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            text=True, timeout=10,
        ).strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        gpu = []
    identity = {
        "model": model, "digest": installed.digest, "ollama": server_version,
        "python": platform.python_version(), "platform": platform.platform(),
        "cpu_count": os.cpu_count(), "gpu": gpu, "think": False,
        "packages": {p: version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn", "ollama")},
    }

    def chat(messages, tools):
        return client.chat(model=model, messages=messages, tools=tools,
                           options=CHAT_OPTIONS, think=False)

    return chat, identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--data", type=Path, default=Path("data/shared_effects"))
    parser.add_argument("--replicate", type=int, default=0)

    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--budget", type=int, default=12)
    parser.add_argument("--max-turns", type=int, default=MAX_TURNS)

    parser.add_argument("--out", type=Path, default=Path("qwen_agent_output"))
    parser.add_argument("--offline-smoke", action="store_true")

    args = parser.parse_args()
    chat, identity = (None, {}) if args.offline_smoke else local_model(args.model)

    identity.update(data=str(args.data), replicate=args.replicate,
                    scores=str(args.scores) if args.scores else "supplied VIPRS")

    dataset = load_experts(Dataset(args.project / args.data, args.replicate),
                           args.project / args.scores if args.scores else None)

    with threadpool_limits(limits=1, user_api="blas"):
        evaluator = TrainingCVEvaluator(dataset, budget=args.budget)
        result = run_search(evaluator, args.out, chat=chat,
                            max_turns=args.max_turns, identity=identity)

    print(f"Selected {result['selected']} from {result['candidate_evaluations']} candidates.")
    print(f"Evidence and predictions: {args.out.resolve()}")


if __name__ == "__main__":
    main()
