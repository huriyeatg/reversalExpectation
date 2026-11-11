"""
make_fig4_lesion.py
===================
Figure 4 (Murphy et al., eLife) redone with the same layout and our fits, but
with every test using the ANIMAL as the unit. Unilateral ACAd/MOs lesion,
n = 9 mice. Model: belief-CK with side-specific hazard and choice-kernel
learning rate (funbelief_CK_bilateral.m: H, alpha_K for each side, beta, beta_K);
sides oriented to the lesion (contra / lesion side).

  A  H, per-animal fits (sessions concatenated): post vs. pre; inset: violins
  B  H, per-session fits: mean over animals of each animal's session median
  C, D  same for the choice-kernel learning rate alpha_K
  E  beta + beta_K, per-animal fits;  F  per-session distribution
  G  beta / (beta + beta_K), per-animal fits;  H  per-session distribution

Differences from the original figure (on purpose):
  - per-session panels: the original compared sessions as independent
    replicates (rank-sum over ~140-190 sessions). Here the sessions are still
    fitted one by one and shown, but bars / tests use one value per animal
    (median of its sessions); exact sign-flip tests, n = 9.
  - stars in the per-animal insets come from exact sign-flip tests on the
    per-animal fits (the original used Wilcoxon signed-rank on the same design).
Stars: * p < 0.05, ** p < 0.01, n.s. otherwise.

Inputs (behavior/lesion/lesion_model_fits.py and lesion_session_fits.py):
  analysis/lesion/step2_params.csv, step2_tests.csv,
  analysis/lesion/step2_session_fits.csv, step2_session_tests.csv
Output: paper_figures/fig4_lesion_model.svg

Usage (from reversalExpectation_py/):
    python paper/make_fig4_lesion.py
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
C_CONTRA, C_LESION = fs.INK, fs.CORAL          # sides (as in the original: black / red)
C_PRE, C_POST = "#4A4A4A", fs.GREEN             # phases (original: grey / green)


def stars(p):
    if not np.isfinite(p):
        return ""
    return "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def bracket(ax, x1, x2, y, p, h=0.02, fontsize=None):
    """Significance bracket in data x / axes-fraction-free data y coordinates."""
    ax.plot([x1, x1, x2, x2], [y - h, y, y, y - h], color=fs.INK, lw=0.6, clip_on=False)
    ax.text((x1 + x2) / 2, y + h * 0.3, stars(p), ha="center", va="bottom",
            fontsize=fontsize or fs.BASE_FONT_PT - 0.5)


def panel_letter(ax, letter):
    ax.text(-0.28, 1.04, letter, transform=ax.transAxes, fontsize=fs.BASE_FONT_PT + 3,
            fontweight="bold", va="bottom")


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def scatter_pre_post(ax, pre_post, lims, title, sided=True):
    """Per-animal post vs. pre. pre_post: list of (pre, post, marker, color, label)."""
    ax.plot(lims, lims, color=fs.MUTED, lw=0.6, ls=(0, (3, 2)), zorder=0)
    for pre, post, marker, color, label in pre_post:
        kw = dict(s=22, marker=marker, lw=0.9, zorder=2, label=label)
        if marker == "s":
            ax.scatter(pre, post, facecolor="none", edgecolor=color, **kw)
        else:
            ax.scatter(pre, post, color=color, **kw)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect("equal")
    ax.set_xlabel("Pre-lesion")
    ax.set_ylabel("Post-lesion")
    ax.set_title(title, loc="center", fontweight="normal")
    if sided:
        ax.legend(loc="lower right", frameon=False, handletextpad=0.1, borderaxespad=0.1,
                  fontsize=fs.BASE_FONT_PT - 1)


def violin_inset(ax, groups, colors, positions, brackets, rect=(0.64, 0.52, 0.38, 0.48),
                 xticks=None):
    """Small violins (one value per animal) with significance brackets.
    brackets: list of (i, j, p, level) with i, j indices into groups."""
    ins = ax.inset_axes(rect)
    parts = ins.violinplot(groups, positions=positions, widths=0.8, showextrema=False)
    for body, c in zip(parts["bodies"], colors):
        body.set_facecolor(c)
        body.set_edgecolor("none")
        body.set_alpha(0.75)
    for g, x in zip(groups, positions):
        ins.plot(x, np.median(g), "o", color="white", ms=1.8, zorder=3)
    top = max(np.max(g) for g in groups)
    span = top - min(np.min(g) for g in groups)
    for i, j, p, level in brackets:
        bracket(ins, positions[i], positions[j], top + span * (0.12 + 0.22 * level), p,
                h=span * 0.05, fontsize=fs.BASE_FONT_PT - 1.5)
    ins.set_ylim(top - span * 1.05, top + span * 0.80)
    if xticks:
        ins.set_xticks(*xticks)
    ins.yaxis.set_major_locator(plt.MaxNLocator(3))
    ins.tick_params(labelsize=fs.BASE_FONT_PT - 1.5, length=1.5, pad=1)
    for s in ins.spines.values():
        s.set_linewidth(0.4)
    return ins


def bars_by_side(ax, med, param, title, p_tests, ylim):
    """Per-session fits: mean +- SEM over animals of each animal's session median,
    for contra / lesion x pre / post, with animal dots and brackets."""
    pos = {("pre", "contra"): 0, ("pre", "lesion"): 1, ("post", "contra"): 2.4,
           ("post", "lesion"): 3.4}
    rng = np.random.default_rng(1)
    for (ph, side), x in pos.items():
        v = med[(f"{param}_{side}", ph)].to_numpy()
        ax.bar(x, v.mean(), width=0.8, color=C_PRE if ph == "pre" else C_POST,
               edgecolor=fs.INK, lw=0.6, zorder=1)
        ax.errorbar(x, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), color=fs.INK,
                    lw=0.9, capsize=0, zorder=3)
        ax.scatter(x + rng.uniform(-0.18, 0.18, len(v)), v, s=4, color="white",
                   edgecolor=fs.INK, lw=0.3, zorder=2)
    ax.set_xticks(list(pos.values()), ["Contra", "Lesion"] * 2, rotation=40, ha="right",
                  rotation_mode="anchor")
    for x, lab in [(0.5, "Pre"), (2.9, "Post")]:
        ax.text(x, -0.33, lab, transform=ax.get_xaxis_transform(), ha="center", va="top")
    ax.set_ylim(*ylim)
    ax.set_ylabel(f"{title} (fitted per session)")
    span = ylim[1] - ylim[0]
    top = max(med[(f"{param}_{s}", p)].mean() + med[(f"{param}_{s}", p)].std(ddof=1) / 3
              for s in ["contra", "lesion"] for p in ["pre", "post"])
    y0 = top + 0.06 * span
    bracket(ax, 0, 1, y0, p_tests[f"{param}_cl_pre"], h=0.015 * span)
    bracket(ax, 2.4, 3.4, y0, p_tests[f"{param}_cl_post"], h=0.015 * span)
    bracket(ax, 0, 2.4, y0 + 0.14 * span, p_tests[f"{param}_contra_pp"], h=0.015 * span)
    bracket(ax, 1, 3.4, y0 + 0.26 * span, p_tests[f"{param}_lesion_pp"], h=0.015 * span)


def session_hist(ax, pre, post, bins, xlabel, p):
    for v, c, lab in [(pre, C_PRE, "Pre-lesion"), (post, C_POST, "Post-lesion")]:
        ax.hist(np.clip(v, bins[0], bins[-1]), bins=bins, color=c, alpha=0.65,
                edgecolor=c, lw=0.3, label=lab)
    for v, c, ls in [(pre, fs.INK, (0, (3, 2))), (post, C_POST, "-")]:
        ax.axvline(np.median(v), color=c, lw=1.0, ls=ls)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Number of sessions")
    ax.legend(loc="upper left", frameon=False, fontsize=fs.BASE_FONT_PT - 1,
              handlelength=1.0, borderaxespad=0.1)
    ax.text(0.03, 0.74, f"{stars(p)} (animal level)", transform=ax.transAxes, ha="left",
            va="top", fontsize=fs.BASE_FONT_PT - 1)


# ---------------------------------------------------------------------------
def main() -> None:
    fs.apply_style()
    par = pd.read_csv(LES_DIR / "step2_params.csv", dtype={"animal": str})
    tst = pd.read_csv(LES_DIR / "step2_tests.csv").set_index(["metric", "group"])
    ses = pd.read_csv(LES_DIR / "step2_session_fits.csv", dtype={"animal": str})
    sts = pd.read_csv(LES_DIR / "step2_session_tests.csv").set_index("test")["p_animal"]

    def pa(metric):                       # per-animal fit tests (unilateral)
        return tst.loc[(metric, "unilateral"), "p_within"]

    uni = par[par["group"] == "unilateral"].pivot_table(
        index="animal", columns="phase",
        values=["H_contra", "H_lesion", "aK_contra", "aK_lesion", "beta_sum", "beta_ratio"])
    su = ses[ses["group"] == "unilateral"]
    med = su.groupby(["animal", "phase"])[["H_contra", "H_lesion", "aK_contra", "aK_lesion",
                                           "beta_sum", "beta_ratio"]].median().unstack("phase")
    ptests = {}
    for p in ["H", "aK"]:
        ptests[f"{p}_cl_pre"] = sts[f"{p}: contra - lesion [pre]"]
        ptests[f"{p}_cl_post"] = sts[f"{p}: contra - lesion [post]"]
        ptests[f"{p}_contra_pp"] = sts[f"{p}_contra: post - pre"]
        ptests[f"{p}_lesion_pp"] = sts[f"{p}_lesion: post - pre"]

    fig, axes = plt.subplots(2, 4, figsize=(fs.mm(fs.DOUBLE_COL_MM), fs.mm(112)),
                             gridspec_kw={"width_ratios": [1.15, 0.85, 1.15, 0.85]})

    # ---- A / C: H and alpha_K, per-animal fits -----------------------------------------
    for ax, p, title, lims, letter in [(axes[0, 0], "H", "H (fitted per animal)", (0, 1.0), "A"),
                                       (axes[0, 2], "aK", "$α_K$ (fitted per animal)",
                                        (0.35, 1.0), "C")]:
        scatter_pre_post(ax, [
            (uni[(f"{p}_contra", "pre")], uni[(f"{p}_contra", "post")], "+", C_CONTRA, "Contra side"),
            (uni[(f"{p}_lesion", "pre")], uni[(f"{p}_lesion", "post")], "s", C_LESION, "Lesion side"),
        ], lims, title)
        groups = [uni[(f"{p}_contra", "pre")], uni[(f"{p}_lesion", "pre")],
                  uni[(f"{p}_contra", "post")], uni[(f"{p}_lesion", "post")]]
        violin_inset(ax, [g.to_numpy() for g in groups],
                     [C_CONTRA, C_LESION, C_CONTRA, C_LESION], [0, 1, 2.4, 3.4],
                     [(0, 1, tst.loc[(f"{p}_contra_minus_lesion [pre]", "unilateral"), "p_within"], 0),
                      (2, 3, tst.loc[(f"{p}_contra_minus_lesion [post]", "unilateral"), "p_within"], 0),
                      (0, 2, pa(f"{p}_contra"), 1),
                      (1, 3, pa(f"{p}_lesion"), 2)],
                     xticks=([0.5, 2.9], ["pre", "post"]))
        panel_letter(ax, letter)

    # ---- B / D: per-session fits, animal-level ------------------------------------------
    bars_by_side(axes[0, 1], med, "H", "H", ptests, (0, 0.62))
    panel_letter(axes[0, 1], "B")
    bars_by_side(axes[0, 3], med, "aK", "$α_K$", ptests, (0.3, 0.85))
    panel_letter(axes[0, 3], "D")

    # ---- E / G: beta sum and ratio, per-animal fits ------------------------------------
    for ax, p, title, lims, letter in [(axes[1, 0], "beta_sum", "β + $β_K$", (3, 6.5), "E"),
                                       (axes[1, 2], "beta_ratio", "β / (β + $β_K$)", (0.1, 0.6), "G")]:
        scatter_pre_post(ax, [(uni[(p, "pre")], uni[(p, "post")], "+", C_CONTRA, None)],
                         lims, title, sided=False)
        violin_inset(ax, [uni[(p, "pre")].to_numpy(), uni[(p, "post")].to_numpy()],
                     [C_PRE, C_POST], [0, 1], [(0, 1, pa(p), 0)],
                     rect=(0.62, 0.06, 0.36, 0.46), xticks=([0, 1], ["pre", "post"]))
        panel_letter(ax, letter)

    # ---- F / H: per-session distributions ------------------------------------------------
    pre_s, post_s = su[su["phase"] == "pre"], su[su["phase"] == "post"]
    session_hist(axes[1, 1], pre_s["beta_sum"], post_s["beta_sum"], np.arange(0, 20.5, 1),
                 "β + $β_K$", sts["beta_sum: post - pre"])
    panel_letter(axes[1, 1], "F")
    session_hist(axes[1, 3], pre_s["beta_ratio"], post_s["beta_ratio"],
                 np.arange(0, 0.625, 0.025), "β / (β + $β_K$)", sts["beta_ratio: post - pre"])
    panel_letter(axes[1, 3], "H")

    n_pre, n_post = len(pre_s), len(post_s)
    fig.text(0.0, -0.03,
             f"Unilateral lesion, n = 9 mice ({n_pre} pre-lesion and {n_post} post-lesion sessions). "
             "A, C, E, G: one fit per animal and phase (sessions concatenated). B, D: per-session fits, "
             "mean ± SEM over animals of each animal's\nsession median (dots: animals). F, H: all "
             "sessions; lines: medians. All tests use one value per animal (exact sign-flip test, "
             "n = 9). * p < 0.05, ** p < 0.01, n.s. not significant.",
             fontsize=fs.BASE_FONT_PT - 1, color=fs.MUTED, va="top")
    fig.tight_layout(h_pad=2.5, w_pad=1.2)
    fs.save(fig, "fig4_lesion_model")


if __name__ == "__main__":
    main()
