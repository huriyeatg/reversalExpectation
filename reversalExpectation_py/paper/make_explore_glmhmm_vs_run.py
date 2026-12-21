"""
make_explore_glmhmm_vs_run.py
=============================
Exploratory figure: does run-length persistence survive once the GLM-HMM
behavioural state is accounted for? Naive mice (n = 31). Input:
analysis/glmhmm_vs_run/ (behavior/beh_models/glmhmm_run_persistence.py).

  A  P(switch on next choice | run length so far): mice vs. agents of the
     primary GLM-HMM (K = 2) vs. belief-CK agents (3 simulations per mouse,
     exact task). The states alone reproduce the decline.
  B  kappa_run of belief-CK + run clock fitted per mouse to the real data and
     to the agents (mean of 3 replicates). Mice ~ GLM-HMM agents; belief-CK ~ 0.
  C  Held-out log-likelihood gain per mouse (5-fold session CV): GLM-HMM K = 2
     + run length vs. K = 2, K = 3 vs. K = 2, and K = 2 + run vs. K = 3.

Output: paper_figures/explore_glmhmm_vs_run.svg
Usage (from reversalExpectation_py/): python paper/make_explore_glmhmm_vs_run.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402
sys.path.insert(0, str(fs.PY_ROOT / "behavior" / "lesion"))
import lesion_modelfree as lmf  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

D = fs.PY_ROOT / "analysis" / "glmhmm_vs_run"
SRC = [("mice", "Mice", fs.INK, "o", "-"),
       ("glmhmm", "GLM-HMM agents", fs.CORAL, "s", "--"),
       ("belief_ck", "belief-CK agents", fs.GREEN, "^", ":")]


def fmt_p(p):
    return f"p = {p:.2g}" if p >= 0.001 else "p < 0.001"


def strip(ax, vals, labels, colors, markers, rng):
    """Jittered points per group with a median bar."""
    for i, (v, c, m) in enumerate(zip(vals, colors, markers)):
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=8, marker=m, color=c, alpha=0.6, lw=0)
        ax.plot([i - 0.25, i + 0.25], [np.median(v)] * 2, color=c, lw=1.8)
    ax.axhline(0, color=fs.LIGHT, lw=0.6, zorder=0)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels)
    ax.margins(x=0.08)


def main() -> None:
    fs.apply_style()
    rng = np.random.default_rng(0)
    counts = pd.read_csv(D / "run_switch_counts.csv", dtype={"animal": str})
    kap = pd.read_csv(D / "kappa_by_animal.csv", dtype={"animal": str})
    cv = pd.read_csv(D / "cv_by_animal.csv", dtype={"animal": str})

    fig, axs = plt.subplots(1, 3, figsize=(fs.mm(fs.DOUBLE_COL_MM), fs.mm(62)), layout="constrained",
                            gridspec_kw={"width_ratios": [1.25, 1, 1]})

    # ---- A: pooled P(switch | run length)
    ax = axs[0]
    for key, lab, col, mk, ls in SRC:
        t = counts[counts.source == key].groupby("run")[["n_switch", "n_trials"]].sum()
        ax.plot(t.index, t.n_switch / t.n_trials, ls, marker=mk, ms=2.5, color=col, label=lab)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20]); ax.set_xticklabels(["1", "2", "5", "10", "20"])
    ax.set_ylim(0, 0.62)
    ax.set_xlabel("Run length (same-side choices)")
    ax.set_ylabel("P(switch on next choice)")
    ax.set_title("A  States alone reproduce the decline")
    ax.legend(loc="upper right", frameon=False, handlelength=2.2)

    # ---- B: kappa_run per mouse
    ax = axs[1]
    vals = [kap.kappa_mice.to_numpy(), kap.kappa_glmhmm_agents.to_numpy(), kap.kappa_beliefck_agents.to_numpy()]
    strip(ax, vals, ["Mice", "GLM-HMM\nagents", "belief-CK\nagents"],
          [s[2] for s in SRC], [s[3] for s in SRC], rng)
    d = vals[0] - vals[1]
    ax.text(0.5, 0.97, f"mice − GLM-HMM agents:\n{fmt_p(lmf.signflip_p(d))}", transform=ax.transAxes,
            ha="center", va="top", fontsize=fs.BASE_FONT_PT - 1, color=fs.MUTED)
    ax.set_ylabel("Run-length weight κ_run")
    ax.set_title("B  κ_run: mice ≈ GLM-HMM agents")

    # ---- C: CV gain per mouse
    ax = axs[2]
    cols = ["K2run_minus_K2", "K3_minus_K2", "K2run_minus_K3"]
    gains = [cv[c].to_numpy() * 1e3 for c in cols]
    strip(ax, gains, ["K2+run\nvs K2", "K3\nvs K2", "K2+run\nvs K3"], [fs.INK] * 3, ["o"] * 3, rng)
    top = max(g.max() for g in gains)
    for i, g in enumerate(gains):
        ax.text(i, top * 1.08, f"{(g > 0).sum()}/{len(g)}\n{fmt_p(lmf.signflip_p(g))}", ha="center",
                va="bottom", fontsize=fs.BASE_FONT_PT - 1.5, color=fs.MUTED)
    ax.set_ylim(top=top * 1.45)
    ax.set_ylabel("Held-out LL gain\n(10⁻³ nats / trial)")
    ax.set_title("C  Run length adds prediction")

    fs.save(fig, "explore_glmhmm_vs_run")


if __name__ == "__main__":
    main()
