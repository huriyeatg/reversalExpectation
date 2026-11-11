"""
make_fig_ne_precue.py
=====================
Pre-cue neuromodulator baseline vs. behavioural latents, fully pre-cue
specification (spec = "precue" in neuromodulator/neuromodulator_state_baseline.py):

  - base regressors: history only (choice, outcome, choice x outcome at n-1
    and n-2; reward moving average and cumulative reward up to n-1);
  - state: one-step-ahead predicted P(engaged) from the primary GLM-HMM
    (K = 2, sigma = 1), i.e. using choices/outcomes up to trial n-1 only;
  - belief latents known at cue onset: confidence and tau at decision time,
    value of the chosen option and |RPE| of trial n-1.

Window: -3 to 0 s before cue. Coefficients are standardised (SD of signal per
SD of predictor). Statistic = mean over animals of each animal's mean over
sessions; p from 1000 circular shifts per session; Benjamini-Hochberg FDR
across all tests of the spec.

Panels
  A  NE  (7 mice)   per-mouse coefficient (dots), animal-weighted mean with
                    bootstrap 95% CI (black), circular-shift null mean (grey dash)
  B  ACh (4 mice)   same layout - control cohort

Input (no refitting):
    data/figs/neuromodulator-state-baseline-primary/baseline_stats_all_specs.csv
Output:
    paper_figures/fig_ne_precue_baseline.svg

Usage (from reversalExpectation_py/):
    python paper/make_fig_ne_precue.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

STATS_CSV = (fs.PY_ROOT / "data" / "figs" / "neuromodulator-state-baseline-primary"
             / "baseline_stats_all_specs.csv")
SPEC = "precue"
WINDOW = "pre_cue"

# Predictors to show (coefficients only; the nested-model F tests are left out)
PREDICTORS = [
    ("p_exploit", "P(engaged)\n(predicted, t−1)"),
    ("confidence", "Belief\nconfidence"),
    ("tau", "τ (trials\nsince criterion)"),
    ("v_chosen", "Value of\nchoice n−1"),
    ("abs_rpe", "|RPE|\nn−1"),
]
COHORTS = [("NE", fs.CORAL), ("ACh", fs.GOLD)]


def parse_per_animal(s: str) -> dict[str, float]:
    """'19307:-0.044 19308:+0.042 ...' -> {'19307': -0.044, ...}"""
    out = {}
    for tok in str(s).split():
        animal, val = tok.split(":")
        out[animal] = float(val)
    return out


def p_label(p_fdr: float) -> str:
    """Star code on FDR-corrected p, with the value for transparency."""
    stars = "***" if p_fdr < 0.001 else "**" if p_fdr < 0.01 else "*" if p_fdr < 0.05 else "n.s."
    return f"{stars}\n$p_{{FDR}}$ = {p_fdr:.2g}"


def main() -> None:
    fs.apply_style()
    df = pd.read_csv(STATS_CSV)
    df = df[(df["spec"] == SPEC) & (df["window"] == WINDOW)]

    fig, axes = plt.subplots(1, 2, figsize=(fs.mm(fs.DOUBLE_COL_MM), fs.mm(62)),
                             sharey=True)
    rng = np.random.default_rng(0)

    for ax, (cohort, color), letter in zip(axes, COHORTS, "AB"):
        sub = df[df["cohort"] == cohort].set_index("stat")
        n_animals = int(sub["n_animals"].iloc[0])
        n_sessions = int(sub["n_sessions"].iloc[0])

        for i, (stat, _) in enumerate(PREDICTORS):
            row = sub.loc[stat]
            vals = np.array(list(parse_per_animal(row["per_animal"]).values()))

            # Per-mouse coefficients
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(vals)), vals, s=9,
                       color=color, alpha=0.75, lw=0, zorder=2)
            # Animal-weighted mean with bootstrap 95% CI
            ax.errorbar(i, row["obs"],
                        yerr=[[row["obs"] - row["ci_low"]], [row["ci_high"] - row["obs"]]],
                        color=fs.INK, marker="_", ms=12, mew=1.4, lw=1.0, capsize=0, zorder=3)
            # Circular-shift null mean (what autocorrelation alone produces)
            ax.plot([i - 0.22, i + 0.22], [row["null_mean"]] * 2, color=fs.GREY,
                    lw=1.0, ls=(0, (2, 1.5)), zorder=1)
            # Significance after FDR
            ax.text(i, 0.97, p_label(row["p_fdr_bh"]), transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=fs.BASE_FONT_PT - 1,
                    color=fs.INK if row["p_fdr_bh"] < 0.05 else fs.MUTED)

        ax.axhline(0, color=fs.MUTED, lw=0.5, zorder=0)
        ax.set_xticks(range(len(PREDICTORS)), [lab for _, lab in PREDICTORS])
        ax.set_xlim(-0.6, len(PREDICTORS) - 0.4)
        ax.set_title(f"{cohort}   ({n_animals} mice, {n_sessions} sessions)", color=color)
        ax.text(-0.12 if letter == "A" else -0.04, 1.08, letter, transform=ax.transAxes,
                fontsize=fs.BASE_FONT_PT + 3, fontweight="bold", va="bottom")

    axes[0].set_ylabel("Pre-cue coefficient (−3 to 0 s)\nSD signal / SD predictor")
    ymin, ymax = axes[0].get_ylim()
    axes[0].set_ylim(ymin, ymax + 0.35 * (ymax - ymin))     # headroom for p labels
    fig.text(0.0, -0.06,
             "Dots: mice. Black: animal-weighted mean ± bootstrap 95% CI. "
             "Grey dash: circular-shift null mean. Stars: Benjamini–Hochberg FDR.",
             fontsize=fs.BASE_FONT_PT - 1, color=fs.MUTED)
    fig.tight_layout(w_pad=1.5)
    fs.save(fig, "fig_ne_precue_baseline")


if __name__ == "__main__":
    main()
