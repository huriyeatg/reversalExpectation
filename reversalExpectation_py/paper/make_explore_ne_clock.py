"""
make_explore_ne_clock.py
========================
Exploratory figure: does pre-cue NE (and ACh) follow choice history or the time
since a subjective reversal? Spec "precue_clock" of
neuromodulator/neuromodulator_state_baseline.py: history-only base (choice,
outcome and their interaction at n-1, n-2; reward moving average and cumulative
reward up to n-1) + predicted GLM-HMM state + latents of the history model
(belief-CK + run clock, pooled fit on the imaging cohort's behaviour):
  run length          log(1 + trials since the mouse's own last switch)
  choice-kernel pull  CK(last chosen side) - CK(other side)
  since belief flip   log(1 + trials since the belief about the better side flipped)
Window -3 to 0 s; coefficients in SD of the signal per SD of the predictor;
p from 1000 circular shifts per session; animal-weighted; BH-FDR.

  A  NE  (7 mice)  per-mouse coefficients, mean + bootstrap 95% CI, null mean
  B  ACh (4 mice)  same
  C  median within-session correlation between the predictors (NE sessions):
     the GLM-HMM state, run length and choice-kernel pull form one collinear
     history / engagement block; time since the belief flip is independent of it.

Input:  data/figs/neuromodulator-state-baseline-clock/{baseline_stats_all_specs,
        session_status}.csv
Output: paper_figures/explore_ne_clock.svg
Usage (from reversalExpectation_py/): python paper/make_explore_ne_clock.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402
from make_fig_ne_precue import parse_per_animal  # noqa: E402


def p_label(q):
    """Stars on the FDR-corrected p (q), with its value."""
    stars = "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else "n.s."
    return f"{stars}\nq = {q:.2g}"
import matplotlib.pyplot as plt  # noqa: E402

DIR = fs.PY_ROOT / "data" / "figs" / "neuromodulator-state-baseline-clock"
PREDICTORS = [("p_exploit", "P(engaged)\n(t−1)"),
              ("run_length", "Run\nlength"),
              ("ck_pull", "Choice-\nkernel pull"),
              ("since_belief_flip", "Since belief\nflip")]
COHORTS = [("NE", fs.CORAL), ("ACh", fs.GOLD)]


def main() -> None:
    fs.apply_style()
    df = pd.read_csv(DIR / "baseline_stats_all_specs.csv")
    df = df[(df["spec"] == "precue_clock") & (df["window"] == "pre_cue")]
    st = pd.read_csv(DIR / "session_status.csv")
    st = st[st["status"] == "ok"]

    fig, axes = plt.subplots(1, 3, figsize=(fs.mm(fs.DOUBLE_COL_MM), fs.mm(64)),
                             gridspec_kw={"width_ratios": [1, 1, 0.75]}, layout="constrained")
    rng = np.random.default_rng(0)
    for ax, (cohort, color), letter in zip(axes[:2], COHORTS, "AB"):
        sub = df[df["cohort"] == cohort].set_index("stat")
        for i, (stat, _) in enumerate(PREDICTORS):
            row = sub.loc[stat]
            vals = np.array(list(parse_per_animal(row["per_animal"]).values()))
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(vals)), vals, s=9, color=color,
                       alpha=0.75, lw=0, zorder=2)
            ax.errorbar(i, row["obs"], yerr=[[row["obs"] - row["ci_low"]], [row["ci_high"] - row["obs"]]],
                        color=fs.INK, marker="_", ms=12, mew=1.4, lw=1.0, capsize=0, zorder=3)
            ax.plot([i - 0.22, i + 0.22], [row["null_mean"]] * 2, color=fs.GREY, lw=1.0,
                    ls=(0, (2, 1.5)), zorder=1)
            ax.text(i, 0.985, p_label(row["p_fdr_bh"]), transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=fs.BASE_FONT_PT - 1.5,
                    color=fs.INK if row["p_fdr_bh"] < 0.05 else fs.MUTED)
        # the collinear history / engagement block
        ax.axvspan(-0.45, 2.45, color=fs.LIGHT, alpha=0.25, lw=0, zorder=0)
        ax.axhline(0, color=fs.MUTED, lw=0.5, zorder=0)
        ax.set_xticks(range(len(PREDICTORS)), [lab for _, lab in PREDICTORS],
                      fontsize=fs.BASE_FONT_PT - 1)
        ax.set_xlim(-0.6, len(PREDICTORS) - 0.4)
        ax.set_ylim(-0.32, 0.42)
        n_a, n_s = int(sub["n_animals"].iloc[0]), int(sub["n_sessions"].iloc[0])
        ax.set_title(f"{cohort}   ({n_a} mice, {n_s} sessions)", color=color, loc="center")
        ax.text(-0.18 if letter == "A" else -0.08, 1.06, letter, transform=ax.transAxes,
                fontsize=fs.BASE_FONT_PT + 3, fontweight="bold", va="bottom")
    axes[0].set_ylabel("Pre-cue coefficient (−3 to 0 s)\nSD signal / SD predictor")

    # ---- C: correlation matrix (NE sessions, median over sessions)
    ax = axes[2]
    ne = st[st["cohort"] == "NE"]
    labs = ["State", "Run", "CK", "Flip"]
    keys = {("State", "Run"): "corr_state_run_length", ("State", "CK"): "corr_state_ck_pull",
            ("State", "Flip"): "corr_state_since_belief_flip", ("Run", "CK"): "corr_run_ck",
            ("Run", "Flip"): "corr_run_flip", ("CK", "Flip"): "corr_ck_flip"}
    M = np.eye(4)
    for (a, b), k in keys.items():
        i, j = labs.index(a), labs.index(b)
        M[i, j] = M[j, i] = ne[k].median()
    im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                    fontsize=fs.BASE_FONT_PT - 1.5, color="white" if abs(M[i, j]) > 0.6 else fs.INK)
    ax.set_xticks(range(4), labs, fontsize=fs.BASE_FONT_PT - 1)
    ax.set_yticks(range(4), labs, fontsize=fs.BASE_FONT_PT - 1)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("Predictor correlation (NE)", loc="center", fontweight="normal")
    ax.text(-0.3, 1.06, "C", transform=ax.transAxes, fontsize=fs.BASE_FONT_PT + 3,
            fontweight="bold", va="bottom")

    fig.text(0.0, -0.06,
             "Dots: mice. Black: animal-weighted mean ± bootstrap 95% CI. Grey dash: circular-shift "
             "null mean. q: Benjamini–Hochberg FDR-corrected p. Shaded: GLM-HMM state, run length and "
             "choice-kernel pull\nare collinear (C), so their separate coefficients are not "
             "interpretable on their own; time since the belief flip is independent of them.",
             fontsize=fs.BASE_FONT_PT - 1, color=fs.MUTED, va="top")
    fs.save(fig, "explore_ne_clock")


if __name__ == "__main__":
    main()
