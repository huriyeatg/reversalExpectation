"""
make_explore_lesion_bias_vs_persistence.py
==========================================
Exploratory figure: unilateral ACAd/MOs lesion, directional bias vs. change
in choice persistence (n = 9 unilateral mice). Input:
analysis/lesion/bias_vs_persistence/ (behavior/lesion/lesion_bias_vs_persistence.py).

Models (one fit per mouse over pre + post sessions, fast K2 + side-split run
bins): 0 = symmetric post-lesion change only (time), A = 0 + bias toward
contra, B = 0 + contra persistence change, C = A + B.

  A  Held-out log-likelihood gain on post-lesion sessions per mouse
     (5-fold CV by session): A, B, C vs. 0 and C vs. A.
  B-F  Change post - pre in each signature, observed (points = mice) and
     simulated from each model on the exact task (mean ± SEM over mice):
     P(switch | runs 1-3) on contra and ipsi runs, fraction of choices to the
     lesioned side, trials to criterion in contra-better and lesion-better
     blocks. Text: p of observed vs. 0 (sign-flip) and of model vs. observed.

Output: paper_figures/explore_lesion_bias_vs_persistence.svg
Usage (from reversalExpectation_py/): python paper/make_explore_lesion_bias_vs_persistence.py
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

D = fs.PY_ROOT / "analysis" / "lesion" / "bias_vs_persistence"
MODELS = ["0", "A", "B", "C"]
MCOL = {"0": fs.GREY, "A": fs.GOLD, "B": fs.GREEN, "C": fs.CORAL}
SIGS = [("sw13_contra", "B  Contra switching (runs 1–3)", "Δ P(switch)"),
        ("sw13_ipsi", "C  Ipsi switching (runs 1–3)", "Δ P(switch)"),
        ("p_lesion_side", "D  Choices to lesioned side", "Δ fraction"),
        ("ttc_contra", "E  Criterion, contra better", "Δ trials to criterion"),
        ("ttc_lesion", "F  Criterion, lesion side better", "Δ trials to criterion")]


def fmt_p(p):
    return f"{p:.2g}" if p >= 0.001 else "<0.001"


def main() -> None:
    fs.apply_style()
    rng = np.random.default_rng(0)
    cv = pd.read_csv(D / "cv.csv", dtype={"animal": str})
    sig = pd.read_csv(D / "signatures.csv", dtype={"animal": str})

    fig, axs = plt.subplots(2, 3, figsize=(fs.mm(fs.DOUBLE_COL_MM), fs.mm(115)), layout="constrained")
    axs = axs.ravel()

    # ---- A: held-out gain
    ax = axs[0]
    post = cv[cv.phase == "post"].groupby(["animal", "model"])[["ll", "n_obs"]].sum()
    lpt = (post.ll / post.n_obs).unstack("model")
    comps = [("A", "0"), ("B", "0"), ("C", "0"), ("C", "A")]
    for i, (a, b) in enumerate(comps):
        v = (lpt[a] - lpt[b]).to_numpy() * 1e3
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=8, color=MCOL[a], alpha=0.8, lw=0)
        ax.plot([i - 0.25, i + 0.25], [np.median(v)] * 2, color=MCOL[a], lw=1.6)
        ax.text(i, 1.0, f"p = {fmt_p(lmf.signflip_p(v))}", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=fs.BASE_FONT_PT - 2, color=fs.MUTED)
    ax.axhline(0, color=fs.LIGHT, lw=0.6, zorder=0)
    ax.set_xticks(range(len(comps))); ax.set_xticklabels([f"{a} − {b}" for a, b in comps])
    ax.set_ylabel("Held-out LL gain, post\n(10⁻³ nats / trial)")
    ax.set_title("A  Prediction", pad=12)

    # ---- B-F: signatures, observed vs simulated
    w = sig.pivot_table(index=["animal", "source"], columns="phase", values=[s for s, *_ in SIGS])
    for ax, (s, title, ylab) in zip(axs[1:], SIGS):
        d = (w[(s, "post")] - w[(s, "pre")]).unstack("source")
        obs = d["observed"].to_numpy()
        x = np.arange(1 + len(MODELS))
        ax.scatter(0 + rng.uniform(-0.12, 0.12, len(obs)), obs, s=8, color=fs.INK, alpha=0.6, lw=0)
        ax.errorbar(0, obs.mean(), yerr=obs.std(ddof=1) / np.sqrt(len(obs)), fmt="o", ms=4, color=fs.INK, capsize=2)
        labels = [f"Obs\n{fmt_p(lmf.signflip_p(obs))}"]
        for i, m in enumerate(MODELS, start=1):
            v = d[m].to_numpy()
            ax.bar(i, v.mean(), width=0.6, color=MCOL[m], alpha=0.85)
            ax.errorbar(i, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), fmt="none", ecolor=fs.INK, capsize=2, lw=0.8)
            labels.append(f"{m}\n{fmt_p(lmf.signflip_p(obs - v))}")
        ax.axhline(obs.mean(), color=fs.INK, lw=0.6, ls=":", zorder=0)
        ax.axhline(0, color=fs.LIGHT, lw=0.6, zorder=0)
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=fs.BASE_FONT_PT - 1.5)
        ax.set_ylabel(ylab)
        ax.set_title(title)
    axs[1].text(0.99, 0.02, "p under labels: Obs vs 0;\nmodel vs observed", transform=axs[1].transAxes,
                ha="right", va="bottom", fontsize=fs.BASE_FONT_PT - 2, color=fs.MUTED)

    fs.save(fig, "explore_lesion_bias_vs_persistence")


if __name__ == "__main__":
    main()
