"""Report validation diagnostics for the already selected, frozen course models."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cv_tools import FrozenMoE
from harness import Dataset
from models import incremental_r2
from stage2_baselines import load_experts


def diagnostics(y, pred, covariates, pc1):
    """Score the observed-on-predicted slope and incremental R² by PC1 rank."""
    centered = pred - pred.mean()
    variance = centered @ centered
    result = {
        "incremental_r2": incremental_r2(y, pred, covariates),
        "calibration_slope": centered @ (y - y.mean()) / variance if variance else np.nan,
        "mse": np.mean((y - pred) ** 2),
    }
    for tercile, indices in enumerate(np.array_split(np.argsort(pc1, kind="stable"), 3), 1):
        result[f"pc1_tercile_{tercile}_n"] = len(indices)
        result[f"pc1_tercile_{tercile}_r2"] = incremental_r2(
            y[indices], pred[indices], covariates[indices]
        )
    return result


def predictions(path, ids):
    frame = pd.read_csv(path)
    if list(frame.columns) != ["iid", "prediction"]:
        raise ValueError(f"Unexpected prediction columns in {path}")
    if not np.array_equal(frame.iid.to_numpy(), ids) or not np.isfinite(frame.prediction).all():
        raise ValueError(f"Unexpected IDs or nonfinite predictions in {path}")
    return frame.prediction.to_numpy()


def confirmed_predictions(directory, test_filename, train, validation, test):
    record = json.loads((directory / "cv_results.json").read_text(encoding="utf-8"))
    selected = record["selected"]
    validation_file = directory / "selected_validation_predictions.csv"
    scores, covariates, y, ids = validation
    test_scores, test_covariates, test_ids = test
    saved_test = predictions(directory / test_filename, test_ids)

    if validation_file.exists():
        pred = predictions(validation_file, ids)
    else:
        config = next(item["config"] for item in record["experiments"] if item["name"] == selected)
        # Reconstruct the recorded full-training fit without reopening selection.
        model = FrozenMoE(config).fit(*train)
        pred = model.predict(scores, covariates)
        np.testing.assert_allclose(model.predict(test_scores, test_covariates), saved_test, rtol=5e-8, atol=1e-9)
    confirmation = record["confirmation"][selected]

    np.testing.assert_allclose(
        [incremental_r2(y, pred, covariates), np.mean((y - pred) ** 2)],
        [confirmation["validation_incremental_r2"], confirmation["validation_mse"]],
        rtol=5e-8, atol=1e-9,
    )
    if not validation_file.exists():
        pd.DataFrame({"iid": ids, "prediction": pred}).to_csv(validation_file, index=False)
    return pred


def main(root):
    outputs = root / "outputs"
    methods = ("best_single", "multiprs", "genotype_ridge", "stage2_moe")
    stage3 = pd.read_csv(outputs / "stage3" / "validation_results.csv")
    rows = []
    for (scenario, replicate), runs in stage3.groupby(["scenario", "replicate"], sort=True):
        key = Path(scenario) / f"rep{replicate}"
        scores = outputs / "stage1" / key / "target_scores.csv"
        d = load_experts(Dataset(str(root / "data" / scenario), int(replicate)), scores)
        s, _, c, y, _ = d.part("train")
        sv, _, cv, yv, iv = d.part("val")
        st, _, ct, _, it = d.part("test")
        full_fit = outputs / "stage2" / key / "n2000"
        entries = {name: predictions(full_fit / f"{name}_validation_predictions.csv", iv) for name in methods}
        run_dir = outputs / "stage3" / key
        for method, directory, test_file in (
            ("qwen_agent", "qwen", "predictions.csv"),
            ("fixed_search", "fixed", "selected_predictions.csv"),
        ):
            entries[method] = confirmed_predictions(
                run_dir / directory, test_file, (s, c, y), (sv, cv, yv, iv), (st, ct, it)
            )
        for method, pred in entries.items():
            rows.append({"scenario": scenario, "replicate": replicate, "method": method,
                         "development": bool(runs.development.iloc[0]),
                         **diagnostics(yv, pred, cv, cv[:, d.cov_names.index("PC1")])})

    out = outputs / "section9"
    out.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)
    results.to_csv(out / "validation_diagnostics.csv", index=False)
    metrics = ["incremental_r2", "mse", "calibration_slope", *[f"pc1_tercile_{i}_r2" for i in (1, 2, 3)]]
    rows = []
    for label, sample in (("all", results), ("assessment", results[~results.development])):
        for scenario, part in [("pooled", sample), *sample.groupby("scenario", sort=True)]:
            for method, group in part.groupby("method", sort=True):
                for metric in metrics:
                    values = group[metric].dropna()
                    rows.append((label, scenario, "method", method, "", metric, len(values), values.mean(), values.sem()))
            for metric in metrics:
                paired = part.pivot(index=["scenario", "replicate"], columns="method", values=metric)
                for method, baseline in (("stage2_moe", "multiprs"), ("qwen_agent", "stage2_moe"),
                                         ("fixed_search", "stage2_moe"), ("qwen_agent", "fixed_search")):
                    diff = (paired[method] - paired[baseline]).dropna()
                    rows.append((label, scenario, "paired_difference", method, baseline, metric,
                                 len(diff), diff.mean(), diff.sem()))
    pd.DataFrame(rows, columns=["sample", "scenario", "statistic", "method", "baseline", "metric",
                               "n", "mean", "se"]).to_csv(out / "validation_summary.csv", index=False)
    print(f"Wrote {len(results)} validation rows to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    main(parser.parse_args().root)
