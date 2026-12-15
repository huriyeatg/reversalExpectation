"""
make_explore_lesion_vhr.py
==========================
Exploratory figure (for discussion, not a paper panel yet): can a variable-
hazard model capture the unilateral lesion effect? Inputs from
behavior/lesion/lesion_vhr_fits.py (step 3). Unilateral mice, n = 9.

Row 1 - belief-CK-VHR with side-specific hazard H_side(tau) = sigmoid(a_side +
b_side * tau) and side-specific alpha_K, per-animal fits, post vs. pre
(same layout as Figure 4 A/C):
  A  hazard at tau = 0 (H0, intercept)      B  hazard growth b (symlog axis)
  C  hazard at tau = 10 (H10)              D  choice-kernel learning rate alpha_K
Row 2 - does the model reproduce the raw effect?
  E  raw data: P(choose better | tau) in the L_Random phase, blocks whose better
     side is the lesioned side vs. the contra side, pre vs. post (mean +- SEM)
  F  posterior predictive: post - pre change in late P(better) (tau >= 10) in
     lesion-better blocks, real vs. simulated from each fitted model
  G  same for contra-better blocks
  H  held-out LL of each model relative to belief-CK (5-fold CV by session),
     unilateral mice, pre and post

Stats: exact sign-flip tests across animals (n = 9).
Output: paper_figures/explore_lesion_vhr.svg

Usage (from reversalExpectation_py/):
    python paper/make_explore_lesion_vhr.py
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

LES = fs.PY_ROOT / "analysis" / "lesion"
VHR8 = "belief_CK_vhr_bilateral"
C_CONTRA, C_LESION = fs.INK, fs.CORAL
C_PRE, C_POST = "#4A4A4A", fs.GREEN
TAU_LABELS = ["1-4", "5-9", "10-14", "15+"]
LATE = ["10-14", "15+"]
MODEL_ORDER = ["belief_exact", "belief_vhr", "belief_vhr_bilateral", "belief_CK_exact",
               "belief_CK_vhr", "belief_CK_bilateral", "belief_CK_vhr_bilateral"]
MODEL_LAB = {"belief_exact": "belief", "belief_vhr": "belief-VHR",
             "belief_vhr_bilateral": "belief-VHR (side)", "belief_CK_exact": "belief-CK",
             "belief_CK_vhr": "belief-CK-VHR", "belief_CK_bilateral": "belief-CK (side)",
             "belief_CK_vhr_bilateral": "belief-CK-VHR (side)"}


def fmt_p(p):
    return "" if not np.isfinite(p) else (f"p = {p:.2g}" if p >= 0.001 else "p < 0.001")


def letter(ax, l, x=-0.28):
    ax.text(x, 1.05, l, transform=ax.transAxes, fontsize=fs.BASE_FONT_PT + 3,
            fontweight="bold", va="bottom")


def scatter_sides(ax, w, q, title, lims, ptab, symlog=False, legend=False):
    """Per-animal post vs. pre for the contra (+) and lesion (square) side."""
    if symlog:
        for f in (ax.set_xscale, ax.set_yscale):
            f("symlog", linthresh=0.01, linscale=0.5)
        ticks = [0, 0.01, 0.1, 1]
        ax.set_xticks(ticks, ["0", ".01", ".1", "1"])
        ax.set_yticks(ticks, ["0", ".01", ".1", "1"])
    ax.plot(lims, lims, color=fs.MUTED, lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax.scatter(w[(f"{q}_contra", "pre")], w[(f"{q}_contra", "post")], marker="+", s=24,
               color=C_CONTRA, lw=0.9, label="Contra side", zorder=2)
    ax.scatter(w[(f"{q}_lesion", "pre")], w[(f"{q}_lesion", "post")], marker="s", s=18,
               facecolor="none", edgecolor=C_LESION, lw=0.9, label="Lesion side", zorder=2)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect("equal")
    ax.set_xlabel("Pre-lesion")
    ax.set_ylabel("Post-lesion")
    ax.set_title(f"{title}\ncontra {fmt_p(ptab.get(f'{q}_contra', np.nan))}, "
                 f"lesion {fmt_p(ptab.get(f'{q}_lesion', np.nan))}",
                 loc="center", fontweight="normal", fontsize=fs.BASE_FONT_PT)
    if legend:
        ax.legend(loc="lower right", frameon=False, fontsize=fs.BASE_FONT_PT - 1.5,
                  handletextpad=0.1, borderaxespad=0.1)


def late_change(df, by=()):
    s = df[df["tbin"].isin(LATE)]
    g = s.groupby(list(by) + ["animal", "phase", "btype"])[["size", "sum"]].sum()
    g["p"] = g["sum"] / g["size"]
    w = g["p"].unstack("phase")
    return (w["post"] - w["pre"]).rename("chg").reset_index()


def main() -> None:
    fs.apply_style()
    par = pd.read_csv(LES / "step3_params.csv", dtype={"animal": str})
    tst = pd.read_csv(LES / "step3_tests.csv")
    raw = pd.read_csv(LES / "step3_raw_signature.csv", dtype={"animal": str})
    ppc = pd.read_csv(LES / "step3_ppc_signature.csv", dtype={"animal": str})
    cv = pd.read_csv(LES / "step3_cv.csv", dtype={"animal": str})
    raw, ppc, cv = [d[d["group"] == "unilateral"] for d in (raw, ppc, cv)]

    p8 = par[(par["model"] == VHR8) & (par["group"] == "unilateral")]
    w = p8.pivot_table(index="animal", columns="phase",
                       values=["H0_contra", "H0_lesion", "b_contra", "b_lesion",
                               "H10_contra", "H10_lesion", "alpha_ck_contra", "alpha_ck_lesion"])
    t8 = tst[(tst["model"] == VHR8) & (tst["group"] == "unilateral")]
    ptab = dict(zip(t8["param"], t8["p_within"]))

    fig = plt.figure(figsize=(fs.mm(fs.DOUBLE_COL_MM), fs.mm(125)), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.05], hspace=0.04)
    ax_top = top.subplots(1, 4)
    ax_bot = bottom.subplots(1, 4, gridspec_kw={"width_ratios": [1.0, 1.25, 0.8, 1.15]})
    axes = np.array([ax_top, ax_bot])

    # ---- Row 1: parameters of the side-specific belief-CK-VHR ---------------------------
    scatter_sides(axes[0, 0], w, "H0", "Hazard at τ = 0", (0, 1), ptab, legend=True)
    letter(axes[0, 0], "A")
    scatter_sides(axes[0, 1], w, "b", "Hazard growth b", (0, 6), ptab, symlog=True)
    letter(axes[0, 1], "B")
    scatter_sides(axes[0, 2], w, "H10", "Hazard at τ = 10", (0, 1), ptab)
    letter(axes[0, 2], "C")
    scatter_sides(axes[0, 3], w, "alpha_ck", "$α_K$", (0.3, 0.8), ptab)
    letter(axes[0, 3], "D")

    # ---- E: raw signature -----------------------------------------------------------------
    ax = axes[1, 0]
    r = raw.copy()
    r["p"] = r["sum"] / r["size"]
    x = np.arange(len(TAU_LABELS))
    for bt, ls in [("lesion-better", "-"), ("contra-better", (0, (2, 1.5)))]:
        for ph, col in [("pre", C_PRE), ("post", C_POST)]:
            v = (r[(r["btype"] == bt) & (r["phase"] == ph)]
                 .pivot(index="animal", columns="tbin", values="p")[TAU_LABELS])
            ax.errorbar(x, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), color=col, ls=ls,
                        marker="o", ms=2.5, lw=1, capsize=0,
                        label=f"{ph}, {bt.replace('-better', '')}-better")
    ax.set_xticks(x, TAU_LABELS)
    ax.set_xlabel("τ (trials since criterion)")
    ax.set_ylabel("P(choose better)")
    ax.legend(frameon=False, fontsize=fs.BASE_FONT_PT - 2, loc="lower left",
              handlelength=1.8, borderaxespad=0.1)
    ax.set_ylim(0.62, 0.95)
    ax.set_title("Raw data", loc="center", fontweight="normal")
    letter(ax, "E")

    # ---- F / G: posterior predictive late change -------------------------------------------
    real = late_change(raw)
    sim = late_change(ppc, by=["model"])
    rng = np.random.default_rng(0)
    for ax, bt, l in [(axes[1, 1], "lesion-better", "F"), (axes[1, 2], "contra-better", "G")]:
        rv = real[real["btype"] == bt]["chg"].to_numpy()
        ax.axvspan(rv.mean() - rv.std(ddof=1) / np.sqrt(len(rv)),
                   rv.mean() + rv.std(ddof=1) / np.sqrt(len(rv)), color=fs.CORAL, alpha=0.15, lw=0)
        ax.axvline(rv.mean(), color=fs.CORAL, lw=1)
        ax.axvline(0, color=fs.MUTED, lw=0.5)
        for i, m in enumerate(MODEL_ORDER):
            v = sim[(sim["model"] == m) & (sim["btype"] == bt)]["chg"].to_numpy()
            ax.scatter(v, i + rng.uniform(-0.15, 0.15, len(v)), s=5, color=fs.LIGHT, lw=0)
            ax.errorbar(v.mean(), i, xerr=v.std(ddof=1) / np.sqrt(len(v)), color=fs.INK,
                        marker="o", ms=2.5, lw=1, capsize=0)
        ax.set_yticks(range(len(MODEL_ORDER)),
                      [MODEL_LAB[m] for m in MODEL_ORDER] if l == "F" else [""] * len(MODEL_ORDER))
        ax.set_ylim(-0.6, len(MODEL_ORDER) - 0.4)
        ax.set_xlabel("Δ late P(better), post − pre")
        ax.set_title(f"{bt.replace('-better', '').capitalize()}-better", loc="center",
                     fontweight="normal")
        ax.text(0.98, 0.99, f"real {rv.mean():+.3f}\n{fmt_p(lmf.signflip_p(rv))}",
                transform=ax.transAxes, ha="right", va="top", fontsize=fs.BASE_FONT_PT - 1.5,
                color=fs.CORAL)
        letter(ax, l, x=-0.08 if l == "G" else -0.62)

    # ---- H: CV relative to belief-CK -------------------------------------------------------
    ax = axes[1, 3]
    tot = cv.groupby(["animal", "phase"])[[f"ll_{m}" for m in MODEL_ORDER] + ["n_trials"]].sum()
    ck = [m for m in MODEL_ORDER if "CK" in m]
    for i, m in enumerate(ck):
        for j, (ph, col) in enumerate([("pre", C_PRE), ("post", C_POST)]):
            v = ((tot[f"ll_{m}"] - tot["ll_belief_CK_exact"]) / tot["n_trials"] * 1e3).xs(ph, level="phase")
            y = i + (j - 0.5) * 0.3
            ax.scatter(v, y + rng.uniform(-0.06, 0.06, len(v)), s=5, color=col, alpha=0.6, lw=0)
            ax.errorbar(v.mean(), y, xerr=v.std(ddof=1) / np.sqrt(len(v)), color=col,
                        marker="o", ms=2.5, lw=1, capsize=0)
    ax.axvline(0, color=fs.MUTED, lw=0.5)
    ax.set_xlim(-3, 1.5)
    ax.set_yticks(range(len(ck)), [MODEL_LAB[m] for m in ck])
    ax.set_xlabel("Held-out LL − belief-CK\n(10⁻³ nats / trial)")
    ax.set_title("Cross-validation", loc="center", fontweight="normal")
    ax.text(0.98, 0.02, "grey: pre\ngreen: post", transform=ax.transAxes, ha="right",
            va="bottom", fontsize=fs.BASE_FONT_PT - 1.5, color=fs.MUTED)
    letter(ax, "H", x=-0.62)

    fig.text(0.0, -0.045,
             "Unilateral lesion, n = 9 mice. A–D: side-specific belief-CK-VHR, one fit per animal "
             "and phase; p: exact sign-flip test of post − pre. E: L_Random phase, complete blocks. "
             "F, G: late = τ ≥ 10;\nred line/band: real mean ± SEM; black: model simulations on the "
             "exact task (5 per animal and phase), mean ± SEM over mice. Models without a choice "
             "kernel are ~0.3 nats/trial worse than belief-CK (not shown in H).",
             fontsize=fs.BASE_FONT_PT - 1, color=fs.MUTED, va="top")
    fs.save(fig, "explore_lesion_vhr")


if __name__ == "__main__":
    main()
