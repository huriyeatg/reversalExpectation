"""
make_explore_ck_mechanism.py
============================
Exploratory figure: why a choice kernel (CK) mimics anticipation, and which
parameter change reproduces the unilateral lesion effect. Inputs from
behavior/beh_models/ck_anticipation_mechanism.py.

  A  P(choose worse | tau), naive mice (n = 31): real data vs. simulated agents
     with the fitted belief-CK parameters (no clock), the same agents with the
     CK switched off, and belief agents fitted without a CK. Empirical L_Random.
  B  same agents with every L_Random fixed at 40 trials: the belief-CK rise
     saturates (relaxation after the criterion), as expected without a clock.
  C  CK(better) - CK(worse) before each choice in the belief-CK agents (L = 40):
     maximal right after the criterion (10 choices of the better side), then
     relaxing to its steady state.
  D  unilateral lesion (n = 9): change in late P(better) (tau >= 10) when the
     pre-lesion belief-CK (side-specific) parameters are replaced by their
     post-lesion values, all of them or one group at a time; real change for
     reference. Simulated on each mouse's pre-lesion sessions.

Output: paper_figures/explore_ck_mechanism.svg
Usage (from reversalExpectation_py/): python paper/make_explore_ck_mechanism.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402
sys.path.insert(0, str(fs.PY_ROOT / "behavior" / "lesion"))
import lesion_modelfree as lmf  # noqa: E402  (exact sign-flip test)
import matplotlib.pyplot as plt  # noqa: E402

DIR = fs.PY_ROOT / "analysis" / "ck_mechanism"
COND_STYLE = {"real mice": (fs.INK, "-", "o"),
              "belief-CK (fitted)": (fs.GREEN, "-", None),
              "belief-CK, CK off": (fs.GOLD, (0, (3, 2)), None),
              "belief (fitted, no CK)": (fs.GREY, (0, (1, 1.5)), None)}


def letter(ax, l, x=-0.22):
    ax.text(x, 1.04, l, transform=ax.transAxes, fontsize=fs.BASE_FONT_PT + 3,
            fontweight="bold", va="bottom")


def curve(ax, d, cond, tau_max, col="p_worse"):
    c, ls, mk = COND_STYLE[cond]
    w = d[(d["condition"] == cond) & (d["tau"] <= tau_max)].pivot(index="animal", columns="tau",
                                                                    values=col)
    m, s = w.mean(), w.std(ddof=1) / np.sqrt(w.notna().sum())
    ax.fill_between(m.index, m - s, m + s, color=c, alpha=0.15, lw=0)
    ax.plot(m.index, m, color=c, ls=ls, marker=mk, ms=2, lw=1.1, label=cond)


def main() -> None:
    fs.apply_style()
    nv = pd.read_csv(DIR / "naive_curves.csv", dtype={"animal": str})
    ld = pd.read_csv(DIR / "lesion_decomposition.csv", dtype={"animal": str})

    fig, axes = plt.subplots(1, 4, figsize=(fs.mm(fs.DOUBLE_COL_MM), fs.mm(58)),
                             gridspec_kw={"width_ratios": [1, 1.25, 1, 1.25]},
                             layout="constrained")

    # ---- A: empirical L_Random, tau 1-15 (where the real data have enough blocks)
    ax = axes[0]
    emp = nv[nv["blocks"] == "empirical L_Random"]
    for cond in COND_STYLE:
        curve(ax, emp, cond, 15)
    ax.set_xlabel("τ (trials since criterion)")
    ax.set_ylabel("P(choose worse)")
    ax.set_ylim(0, 0.5)
    ax.set_title("Naive mice vs. agents", loc="center", fontweight="normal")
    ax.legend(frameon=False, fontsize=fs.BASE_FONT_PT - 1.5, loc="center",
              bbox_to_anchor=(0.5, 0.62), handlelength=1.6, borderaxespad=0.1, ncol=1)
    letter(ax, "A")

    # ---- B: long blocks
    ax = axes[1]
    l40 = nv[nv["blocks"] == "L_Random = 40"]
    for cond in ["belief-CK (fitted)", "belief-CK, CK off", "belief (fitted, no CK)"]:
        curve(ax, l40, cond, 39)
    ax.set_xlabel("τ (trials since criterion)")
    ax.set_ylabel("P(choose worse)")
    ax.set_ylim(0, 0.5)
    ax.set_title("Agents, L_Random = 40", loc="center", fontweight="normal")
    letter(ax, "B")

    # ---- C: CK difference
    ax = axes[2]
    curve(ax, l40, "belief-CK (fitted)", 39, col="ck_diff")
    ax.set_xlabel("τ (trials since criterion)")
    ax.set_ylabel("CK(better) − CK(worse)")
    ax.set_ylim(0.4, 0.95)
    ax.set_title("CK after criterion", loc="center", fontweight="normal")
    letter(ax, "C")

    # ---- D: lesion decomposition
    ax = axes[3]
    conds = ["real", "all post", "post alpha_K", "post H", "post beta, beta_K"]
    labels = ["Real data", "All post params", "Only $α_K$ post", "Only H post", "Only β, $β_K$ post"]
    rng = np.random.default_rng(0)
    for i, cond in enumerate(conds):
        for j, (bt, col) in enumerate([("lesion-better", fs.CORAL), ("contra-better", fs.INK)]):
            v = ld[(ld["condition"] == cond) & (ld["btype"] == bt)]["change_vs_pre"].to_numpy()
            y = i + (j - 0.5) * 0.32
            ax.scatter(v, y + rng.uniform(-0.05, 0.05, len(v)), s=4, color=col, alpha=0.35, lw=0)
            ax.errorbar(v.mean(), y, xerr=v.std(ddof=1) / np.sqrt(len(v)), color=col, marker="o",
                        ms=2.8, lw=1, capsize=0,
                        label=bt.replace("-better", "-better blocks") if i == 0 else None)
            p = lmf.signflip_p(v)
            if p < 0.05:
                ax.text(0.07, y, "*" if p >= 0.01 else "**", va="center",
                        fontsize=fs.BASE_FONT_PT, color=col)
    ax.axvline(0, color=fs.MUTED, lw=0.5)
    ax.axhline(0.5, color=fs.LIGHT, lw=0.5)
    ax.set_yticks(range(len(conds)), labels)
    ax.set_ylim(len(conds) - 0.5, -0.6)
    ax.set_xlim(-0.2, 0.1)
    ax.set_xlabel("Δ late P(better), τ ≥ 10")
    ax.set_title("Unilateral lesion", loc="center", fontweight="normal")
    ax.text(0.5, 1.0, "red: lesion-better blocks   black: contra-better blocks",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=fs.BASE_FONT_PT - 1.5,
            color=fs.MUTED)
    ax.set_title("Unilateral lesion\n", loc="center", fontweight="normal")
    letter(ax, "D", x=-0.55)

    fig.text(0.0, -0.07,
             "A–C: 31 naive mice, simulated on each mouse's sessions with its fitted parameters "
             "(exact task: 10-hit criterion, then L_Random), 3 simulations per mouse; mean ± SEM "
             "over mice. D: 9 unilateral mice;\nchange vs. pre-lesion parameters (simulated, 10 per "
             "mouse) or real post − pre change; dots: mice. * p < 0.05, ** p < 0.01, exact sign-flip "
             "test across mice.",
             fontsize=fs.BASE_FONT_PT - 1, color=fs.MUTED, va="top")
    fs.save(fig, "explore_ck_mechanism")


if __name__ == "__main__":
    main()
