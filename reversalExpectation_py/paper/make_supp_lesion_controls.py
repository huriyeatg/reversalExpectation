"""
make_supp_lesion_controls.py
============================
Supplementary figure to Figure 4: controls for the model-based lesion effects
(belief-CK model with side-specific H and alpha_K; per-animal fits,
behavior/lesion/lesion_model_fits.py). Change post - pre per animal.

  A  change in alpha_K (mean of both sides): unilateral / bilateral / saline
  B  change in the inverse temperature ratio beta / (beta + beta_K)
  C  change in H by side: unilateral contra and lesion side vs. both saline
     sides (the injected side of saline mice was not recorded)
  D  is lateralisation needed? held-out gain of the 6-parameter side-specific
     model over the symmetric 4-parameter belief-CK, per animal and phase

Stats: exact sign-flip test of the change (animal = unit); in parentheses,
exact permutation test of the change against the saline change.

Inputs: analysis/lesion/step2_params.csv, analysis/lesion/step2_tests.csv
Output: paper_figures/supp_lesion_controls.svg

Usage (from reversalExpectation_py/):
    python paper/make_supp_lesion_controls.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

LES_DIR = fs.PY_ROOT / "analysis" / "lesion"
GROUPS = ["unilateral", "bilateral", "saline"]
GROUP_COL = {"unilateral": fs.CORAL, "bilateral": fs.GOLD, "saline": fs.GREY}
GROUP_LAB = {"unilateral": "Unilat.", "bilateral": "Bilat.", "saline": "Saline"}


def fmt_p(p):
    if not np.isfinite(p):
        return ""
    return f"p = {p:.2g}" if p >= 0.001 else "p < 0.001"


def panel(ax, letter, title):
    ax.set_title(title)
    ax.text(-0.30, 1.10, letter, transform=ax.transAxes, fontsize=fs.BASE_FONT_PT + 3,
            fontweight="bold", va="bottom")


def delta_strip(ax, deltas, labels, colors, rng):
    """Post - pre change per animal for several groups / sides."""
    for i, (d, c) in enumerate(zip(deltas, colors)):
        d = np.asarray(d, float)
        ax.scatter(i + rng.uniform(-0.13, 0.13, len(d)), d, s=9, color=c, alpha=0.85, lw=0,
                   zorder=2)
        ax.errorbar(i, np.nanmean(d), yerr=np.nanstd(d, ddof=1) / np.sqrt(len(d)),
                    color=fs.INK, marker="_", ms=10, mew=1.3, lw=1, zorder=3)
    ax.axhline(0, color=fs.MUTED, lw=0.5, zorder=0)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlim(-0.6, len(labels) - 0.4)


def main() -> None:
    fs.apply_style()
    rng = np.random.default_rng(0)
    par = pd.read_csv(LES_DIR / "step2_params.csv", dtype={"animal": str})
    T = pd.read_csv(LES_DIR / "step2_tests.csv").set_index(["metric", "group"])

    def p_of(metric, group, col="p_within"):
        try:
            return T.loc[(metric, group), col]
        except KeyError:
            return np.nan

    vals = ["H_contra", "H_lesion", "aK_mean", "beta_ratio", "H_left", "H_right"]
    wide = par.pivot_table(index=["animal", "group"], columns="phase", values=vals)
    delta = (wide.xs("post", axis=1, level=1) - wide.xs("pre", axis=1, level=1)).reset_index()

    def by_group(col):
        return [delta.loc[delta["group"] == g, col].to_numpy() for g in GROUPS]

    def group_ann(ax, metric):
        for x, g in enumerate(GROUPS):
            t = fmt_p(p_of(metric, g))
            if g != "saline":
                t += f"\n({p_of(metric, g, 'p_vs_saline'):.2g})"
            ax.text(x, -0.13, t, transform=ax.get_xaxis_transform(), ha="center", va="top",
                    fontsize=fs.BASE_FONT_PT - 1.5, color=fs.MUTED)

    fig, axes = plt.subplots(1, 4, figsize=(fs.mm(fs.DOUBLE_COL_MM), fs.mm(58)))

    ax = axes[0]
    delta_strip(ax, by_group("aK_mean"), [GROUP_LAB[g] for g in GROUPS],
                [GROUP_COL[g] for g in GROUPS], rng)
    group_ann(ax, "aK_mean")
    ax.set_ylabel("Δ $α_K$ (post − pre)")
    panel(ax, "A", "Δ choice kernel")

    ax = axes[1]
    delta_strip(ax, by_group("beta_ratio"), [GROUP_LAB[g] for g in GROUPS],
                [GROUP_COL[g] for g in GROUPS], rng)
    group_ann(ax, "beta_ratio")
    ax.set_ylabel("Δ β / (β + $β_K$)")
    panel(ax, "B", "Δ inverse temp. ratio")

    ax = axes[2]
    u = delta[delta["group"] == "unilateral"]
    s = delta[delta["group"] == "saline"]
    delta_strip(ax, [u["H_contra"], u["H_lesion"], s["H_left"], s["H_right"]],
                ["Uni.\ncontra", "Uni.\nlesion", "Sal.\nleft", "Sal.\nright"],
                [fs.CORAL, fs.CORAL, fs.GREY, fs.GREY], rng)
    ax.set_ylabel("Δ H (post − pre)")
    panel(ax, "C", "Δ hazard, by side")

    ax = axes[3]
    for gi, g in enumerate(GROUPS):
        for pi, ph in enumerate(["pre", "post"]):
            v = par[(par["group"] == g) & (par["phase"] == ph)]["cv_gain_6p"].to_numpy() * 1e3
            x = gi * 3.2 + pi * 1.4
            ax.scatter(x + rng.uniform(-0.12, 0.12, len(v)), v, s=8, lw=0.6,
                       facecolor=GROUP_COL[g] if ph == "post" else "white",
                       edgecolor=GROUP_COL[g], zorder=2)
            ax.errorbar(x, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), color=fs.INK,
                        marker="_", ms=8, mew=1.2, lw=1, zorder=3)
    ax.axhline(0, color=fs.MUTED, lw=0.5, zorder=0)
    ax.set_xticks([0, 1.4, 3.2, 4.6, 6.4, 7.8], ["pre", "post"] * 3)
    for gi, g in enumerate(GROUPS):
        ax.text(gi * 3.2 + 0.7, -0.20, GROUP_LAB[g], transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=fs.BASE_FONT_PT - 0.5)
    ax.set_ylabel("Held-out LL, side-specific −\nsymmetric (10⁻³ nats / trial)")
    panel(ax, "D", "Lateralised model?")

    fig.text(0.0, -0.10,
             "Post − pre change per mouse (unilateral n = 9, bilateral n = 4, saline n = 4); "
             "black: mean ± SEM. p: exact sign-flip test of the change (animal = unit);\n"
             "in parentheses: exact permutation test against the saline change. "
             "Saline injection side was not recorded. D: 5-fold CV by session; open: pre, filled: post.",
             fontsize=fs.BASE_FONT_PT - 1, color=fs.MUTED, va="top")
    fig.tight_layout(w_pad=1.6)
    fs.save(fig, "supp_lesion_controls")


if __name__ == "__main__":
    main()
