"""
make_explore_elapsed_time.py
============================
Exploratory figure: does elapsed time since criterion add anything beyond
belief and choice history? Model belief-CK + elapsed-time drive (before each
choice, the value of the side chosen last is lowered by kappa * tau). Inputs
from behavior/beh_models/elapsed_time_model.py.

  A  kappa per naive mouse (n = 31), fitted to the real data, vs. the kappa
     obtained by refitting simulated belief-CK agents without a clock (null:
     what the task criterion alone produces)
  B  held-out LL gain of belief-CK + time over belief-CK, per mouse (all scored
     trials and L_Random trials only), 5-fold CV by session
  C  P(choose worse | tau): mice vs. simulations of both fitted models
  D  unilateral lesion (n = 9): kappa for the contra (+) and lesion (square)
     side, post vs. pre (side-specific version of the model)

Output: paper_figures/explore_elapsed_time.svg
Usage (from reversalExpectation_py/): python paper/make_explore_elapsed_time.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402
sys.path.insert(0, str(fs.PY_ROOT / "behavior" / "lesion"))
sys.path.insert(0, str(fs.PY_ROOT / "behavior" / "beh_models"))
import lesion_modelfree as lmf  # noqa: E402
import ck_anticipation_mechanism as ckm  # noqa: E402  (real P(worse | tau) curves)
import matplotlib.pyplot as plt  # noqa: E402

DIR = fs.PY_ROOT / "analysis" / "elapsed_time"
CK, CKT = "belief_CK_exact", "belief_CK_tau"


def fmt_p(p):
    return f"p = {p:.2g}" if p >= 0.001 else "p < 0.001"


def letter(ax, l, x=-0.25):
    ax.text(x, 1.04, l, transform=ax.transAxes, fontsize=fs.BASE_FONT_PT + 3,
            fontweight="bold", va="bottom")


def main() -> None:
    fs.apply_style()
    rng = np.random.default_rng(0)
    nf = pd.read_csv(DIR / "naive_fits.csv", dtype={"animal": str})
    ncv = pd.read_csv(DIR / "naive_cv.csv", dtype={"animal": str})
    nrec = pd.read_csv(DIR / "naive_recovery.csv", dtype={"animal": str})
    nppc = pd.read_csv(DIR / "naive_ppc.csv", dtype={"animal": str})
    lf = pd.read_csv(DIR / "lesion_fits.csv", dtype={"animal": str})

    fig, axes = plt.subplots(1, 4, figsize=(fs.mm(fs.DOUBLE_COL_MM), fs.mm(60)),
                             gridspec_kw={"width_ratios": [0.8, 0.9, 1.2, 1.0]},
                             layout="constrained")

    # ---- A: kappa real vs null
    ax = axes[0]
    kap = nf[nf["model"] == CKT].set_index("animal")["par_kappa"]
    nul = nrec[nrec["kind"] == "no_clock"].groupby("animal")["kappa_fit"].mean()
    for i, (v, col, lab) in enumerate([(kap, fs.GREEN, "Mice"), (nul, fs.GREY, "No-clock\nagents")]):
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=8, color=col, alpha=0.8, lw=0)
        ax.errorbar(i, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), color=fs.INK,
                    marker="_", ms=12, mew=1.4, lw=1)
    ax.axhline(0, color=fs.MUTED, lw=0.5)
    ax.set_xticks([0, 1], ["Mice", "No-clock\nagents"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("κ (drive per trial since criterion)")
    ax.set_title(f"κ > 0 in {(kap > 0).sum()}/31\n{fmt_p(lmf.signflip_p(kap.to_numpy()))}",
                 loc="center", fontweight="normal", fontsize=fs.BASE_FONT_PT)
    letter(ax, "A", x=-0.45)

    # ---- B: CV gain
    ax = axes[1]
    t = ncv.groupby("animal").sum()
    for i, (num, den, lab) in enumerate([("ll", "n", "All\ntrials"), ("lr", "n_lr", "L_Random\nonly")]):
        g = (t[f"{num}_{CKT}"] - t[f"{num}_{CK}"]) / t[den] * 1e3
        lo = -6.0                                   # display floor; mice below it marked
        gc = g.clip(lower=lo)
        out = g < lo
        ax.scatter(i + rng.uniform(-0.15, 0.15, (~out).sum()), gc[~out], s=8, color=fs.GREEN,
                   alpha=0.8, lw=0)
        if out.any():
            ax.scatter(i + rng.uniform(-0.15, 0.15, out.sum()), gc[out], s=10, marker="v",
                       color=fs.GREEN, lw=0)
            ax.text(i + 0.2, lo, f"{out.sum()} below", fontsize=fs.BASE_FONT_PT - 2,
                    color=fs.MUTED, va="center")
        ax.errorbar(i, g.mean(), yerr=g.std(ddof=1) / np.sqrt(len(g)), color=fs.INK,
                    marker="_", ms=12, mew=1.4, lw=1)
        ax.text(i, 1.0, f"{(g > 0).sum()}/{len(g)} better", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=fs.BASE_FONT_PT - 1.5, color=fs.MUTED)
    ax.axhline(0, color=fs.MUTED, lw=0.5)
    ax.set_xticks([0, 1], ["All\ntrials", "L_Random\nonly"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(-6.6, 4)
    ax.set_ylabel("Held-out LL, + time − belief-CK\n(10⁻³ nats / trial)")
    ax.set_title("\nCross-validation", loc="center", fontweight="normal")
    letter(ax, "B", x=-0.5)

    # ---- C: P(worse | tau)
    ax = axes[2]
    real = ckm.real_curves()
    real = real[real["tau"] <= 15]
    for d, col, ls, mk, lab in [(real, fs.INK, "-", "o", "Mice"),
                                (nppc[nppc.model == CK], fs.GOLD, (0, (3, 2)), None, "belief-CK"),
                                (nppc[nppc.model == CKT], fs.GREEN, "-", None, "belief-CK + time")]:
        w = d.pivot(index="animal", columns="tau", values="p_worse")
        m, s = w.mean(), w.std(ddof=1) / np.sqrt(w.notna().sum())
        ax.fill_between(m.index, m - s, m + s, color=col, alpha=0.12, lw=0)
        ax.plot(m.index, m, color=col, ls=ls, marker=mk, ms=2, lw=1.1, label=lab)
    ax.set_xlabel("τ (trials since criterion)")
    ax.set_ylabel("P(choose worse)")
    ax.set_ylim(0.05, 0.27)
    ax.legend(frameon=False, fontsize=fs.BASE_FONT_PT - 1.5, loc="upper left", handlelength=1.8)
    ax.set_title("\nMice vs. simulated models", loc="center", fontweight="normal")
    letter(ax, "C")

    # ---- D: lesion kappa
    ax = axes[3]
    k8 = lf[(lf["model"] == "belief_CK_tau_bilateral") & (lf["group"] == "unilateral")].copy()
    sgn = k8["lesion_side"].map(lmf.SIDE_SIGN)
    k8["k_lesion"] = np.where(sgn < 0, k8["par_kappa_left"], k8["par_kappa_right"])
    k8["k_contra"] = np.where(sgn < 0, k8["par_kappa_right"], k8["par_kappa_left"])
    w = k8.pivot(index="animal", columns="phase", values=["k_contra", "k_lesion"])
    lims = (-0.08, 0.08)
    ax.plot(lims, lims, color=fs.MUTED, lw=0.6, ls=(0, (3, 2)))
    ax.axhline(0, color=fs.LIGHT, lw=0.4)
    ax.axvline(0, color=fs.LIGHT, lw=0.4)
    ax.scatter(w[("k_contra", "pre")], w[("k_contra", "post")], marker="+", s=24, color=fs.INK,
               lw=0.9, label="Contra side")
    ax.scatter(w[("k_lesion", "pre")], w[("k_lesion", "post")], marker="s", s=16, facecolor="none",
               edgecolor=fs.CORAL, lw=0.9, label="Lesion side")
    pc = lmf.signflip_p((w[("k_contra", "post")] - w[("k_contra", "pre")]).to_numpy())
    pl = lmf.signflip_p((w[("k_lesion", "post")] - w[("k_lesion", "pre")]).to_numpy())
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect("equal")
    ax.set_xlabel("κ pre-lesion")
    ax.set_ylabel("κ post-lesion")
    ax.set_title(f"Unilateral lesion\ncontra {fmt_p(pc)}, lesion {fmt_p(pl)}", loc="center",
                 fontweight="normal", fontsize=fs.BASE_FONT_PT)
    ax.legend(frameon=False, fontsize=fs.BASE_FONT_PT - 1.5, loc="lower right",
              handletextpad=0.1, borderaxespad=0.1)
    letter(ax, "D", x=-0.35)

    fig.text(0.0, -0.08,
             "Model: belief-CK plus a drive away from the last choice that grows with trials since "
             "criterion (V_last − κτ); κ = 0 is belief-CK. A, B, D: fits to the real data; A null: "
             "simulated belief-CK agents (no clock)\nrefitted, 2 per mouse. C: mice = real data; "
             "models = simulations of each fitted model on the exact task, 3 per mouse; mean ± SEM over "
             "mice. p: exact sign-flip test across mice.",
             fontsize=fs.BASE_FONT_PT - 1, color=fs.MUTED, va="top")
    fs.save(fig, "explore_elapsed_time")


if __name__ == "__main__":
    main()
