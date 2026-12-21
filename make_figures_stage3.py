"""
Stage 3 figures: paired validation gains, CV vs validation for each proposal,
and out-of-fold evidence on the candidate space.
Reads outputs/stage3/candidate_comparison.csv and validation_results.csv.
"""
import ast
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("outputs/stage3"); FIG = OUT / "figures"; FIG.mkdir(parents=True, exist_ok=True)
SCENARIOS = ["shared_effects", "ancestry_dependent", "locus_varying", "nonlinear_link"]
BASE = "pc10_l20.01_linear_linear"
QWEN, RAND = "#1f5fa8", "#d1661a"          # blue / orange, also split by marker shape
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

def se(v):
    v = np.asarray(v, float)
    return v.std(ddof=1) / np.sqrt(len(v))

cand = pd.read_csv(OUT / "candidate_comparison.csv")
res = pd.read_csv(OUT / "validation_results.csv")
# shared_effects replicate 0 was the development replicate: excluded everywhere below
cand = cand[~((cand.scenario == "shared_effects") & (cand.replicate == 0))]
res = res[~res.development]

# 1) Paired validation gain over Stage 2, per scenario and pooled
wide_r2 = res.pivot_table(index=["scenario", "replicate"], columns="method", values="score")
wide_mse = res.pivot_table(index=["scenario", "replicate"], columns="method", values="validation_mse")
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True, constrained_layout=True)
labels = SCENARIOS + ["pooled"]
ypos = np.arange(len(labels))[::-1]
for ax, (wide, sign, title, scale, unit) in zip(axes, [
        (wide_r2, 1, "Δ incremental R² vs Stage 2", 1, ""),
        (wide_mse, -1, "Frozen MSE reduction vs Stage 2", 1e3, " (×10⁻³)")]):
    for off, (m, col, mk, name) in zip((0.14, -0.14), [("qwen_agent", QWEN, "o", "Qwen agent"),
                                                        ("fixed_search", RAND, "s", "Random search")]):
        d = sign * (wide[m] - wide["stage2_moe"])
        groups = [d.xs(s, level="scenario") for s in SCENARIOS] + [d]
        ax.errorbar([g.mean() * scale for g in groups], ypos + off,
                    xerr=[se(g) * scale for g in groups], fmt=mk, color=col, capsize=3, label=name)
    ax.axvline(0, color="k", ls=":", lw=0.8)
    ax.axhline(0.5, color="0.8", lw=0.8)
    ax.set_xlabel(title + unit + ", mean ± SE")
axes[0].set_yticks(ypos); axes[0].set_yticklabels(labels); axes[0].legend(fontsize=8, loc="lower right")
fig.savefig(FIG / "validation_gain_vs_stage2.png", dpi=200); plt.close(fig)

# 2) Each proposed change: training-CV gain against validation gain
rows = []
for (s, r, c), g in cand.groupby(["scenario", "replicate", "controller"]):
    base, prop = g[g.name == BASE].iloc[0], g[g.proposed].iloc[0]
    if prop["name"] != BASE:
        rows.append(dict(scenario=s, replicate=r, controller=c, name=prop["name"],
                         cv=prop.paired_mse_gain, val=base.validation_mse - prop.validation_mse))
prop = pd.DataFrame(rows); prop.to_csv(OUT / "proposal_cv_vs_validation.csv", index=False)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True, sharey=True, constrained_layout=True)
for ax, (c, col, name) in zip(axes, [("qwen_agent", QWEN, "Qwen agent"), ("fixed_search", RAND, "Random search")]):
    d = prop[prop.controller == c]; kept = d.val >= 0
    ax.scatter(d.cv[kept] * 1e3, d.val[kept] * 1e3, color=col, marker="o", s=34, label=f"retained ({kept.sum()})")
    ax.scatter(d.cv[~kept] * 1e3, d.val[~kept] * 1e3, color=col, marker="x", s=40, label=f"reverted to Stage 2 ({(~kept).sum()})")
    ax.axhline(0, color="k", ls=":", lw=0.8)
    ax.set_title(f"{name}: {len(d)} proposed changes in 39 replicates", fontsize=10)
    ax.set_xlabel("training out-of-fold MSE reduction (×10⁻³)"); ax.legend(fontsize=8, loc="lower left")
axes[0].set_ylabel("validation MSE reduction (×10⁻³)")
fig.savefig(FIG / "proposal_cv_vs_validation.png", dpi=200); plt.close(fig)

# 3) Candidate space seen through the 11 random-search configurations, and the curvature diagnostic
fx = cand[cand.controller == "fixed_search"]
alt = fx[fx.name != BASE]
order = alt.groupby("name").paired_mse_gain.mean().sort_values().index
fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), constrained_layout=True, gridspec_kw={"width_ratios": [1.5, 1]})
ax = axes[0]
for i, n in enumerate(order):
    g = alt[alt.name == n].paired_mse_gain
    power = n.endswith("power")
    ax.errorbar(g.mean() * 1e3, i, xerr=se(g) * 1e3, fmt="^" if power else "o",
                color=RAND if power else QWEN, capsize=3)
ax.axvline(0, color="k", ls=":", lw=0.8)
ax.set_yticks(range(len(order)))
ax.set_yticklabels([n.replace("_l2", ", λ=").replace("pc", "PCs=").replace("_", ", ") for n in order], fontsize=8)
ax.set_xlabel("out-of-fold MSE reduction vs Stage 2 (×10⁻³), mean ± SE over 39 replicates")
ax.plot([], [], "o", color=QWEN, label="linear experts"); ax.plot([], [], "^", color=RAND, label="power experts")
ax.legend(fontsize=8, loc="lower right")
ax = axes[1]
b = fx[fx.name == BASE]
m = [b[b.scenario == s].residual_genetic_squared_correlation for s in SCENARIOS]
ax.errorbar(range(4), [v.mean() for v in m], yerr=[se(v) for v in m], fmt="o", color="0.25", capsize=3)
ax.axhline(0, color="k", ls=":", lw=0.8)
ax.set_xticks(range(4)); ax.set_xticklabels([s.replace("_", "\n") for s in SCENARIOS], fontsize=8)
ax.set_ylabel("corr(Stage 2 OOF residual, ĝ²), mean ± SE")
fig.savefig(FIG / "candidate_space_and_curvature.png", dpi=200); plt.close(fig)
print("wrote", sorted(p.name for p in FIG.glob("*.png")))
