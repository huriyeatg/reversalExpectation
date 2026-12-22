"""
make_explore_lesion_three_timescales.py
=======================================
Exploratory figure: unilateral frontal lesions and the three timescales of
choice persistence, lesion vs. non-lesion side (n = 9 unilateral mice).
Input: analysis/lesion/three_timescale/ (behavior/lesion/lesion_three_timescale.py).

  A, B  Observed P(switch on next choice | run length so far), pre vs. post,
        for runs on the side contralateral (A) and ipsilateral (B) to the
        lesion, pooled over mice.
  C     Change (post - pre) in early switching (runs 1-3) per mouse, contra
        vs. ipsi, with paired lines.
  D     Side index per mouse, (post - pre) contra - (post - pre) ipsi, for
        run 1, runs 1-3 and the curve shape (run 1 - runs 6-9): raw (left)
        and normalised by |Δcontra| + |Δipsi| (right); mean and 95 %
        bootstrap CI over mice, paired sign-flip p.
  E     Time control: change in early switching (runs 1-3, both sides) in
        unilateral mice vs. naive mice split early / late (60 : 40).
  F     Slow-mode occupancy change (three-timescale model, slow component
        fixed at the naive reference), unilateral vs. naive.

Output: paper_figures/explore_lesion_three_timescales.svg
Usage (from reversalExpectation_py/): python paper/make_explore_lesion_three_timescales.py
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

D = fs.PY_ROOT / "analysis" / "lesion" / "three_timescale"
PRE, POST = fs.GREY, fs.CORAL
RUNS = np.arange(1, 11)


def fmt_p(p):
    return f"p = {p:.2g}" if p >= 0.001 else "p < 0.001"


def boot_ci(x, n=20000, seed=0):
    x = np.asarray(x, float); i = np.random.default_rng(seed).integers(0, len(x), (n, len(x)))
    return np.percentile(x[i].mean(1), [2.5, 97.5])


def strip(ax, vals, labels, colors, rng):
    for i, (v, c) in enumerate(zip(vals, colors)):
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=9, color=c, alpha=0.8, lw=0)
        ax.plot([i - 0.25, i + 0.25], [np.median(v)] * 2, color=c, lw=1.6)
    ax.axhline(0, color=fs.LIGHT, lw=0.6, zorder=0)
    ax.set_xticks(range(len(vals))); ax.set_xticklabels(labels)
    ax.margins(x=0.15)


def main() -> None:
    fs.apply_style()
    rng = np.random.default_rng(0)
    cnt = pd.read_csv(D / "run_counts.csv", dtype={"animal": str})
    cur = pd.read_csv(D / "side_curves.csv", dtype={"animal": str})
    si = pd.read_csv(D / "side_index.csv")
    fits = pd.read_csv(D / "fits.csv", dtype={"animal": str})

    fig = plt.figure(figsize=(fs.mm(fs.DOUBLE_COL_MM), fs.mm(118)), layout="constrained")
    top, bot = fig.subfigures(2, 1, hspace=0.06)
    a_top = top.subplots(1, 3, gridspec_kw={"width_ratios": [1, 1, 0.9]})
    a_bot = bot.subplots(1, 3, gridspec_kw={"width_ratios": [1.5, 0.75, 0.75]})

    # ---- A, B: observed curves by side, pre vs post
    u = cnt[(cnt.cohort == "unilateral") & (cnt.run <= RUNS[-1])]
    for ax, side, title in [(a_top[0], "contra", "A  Contralateral runs"), (a_top[1], "ipsi", "B  Ipsilateral runs")]:
        for ph, col, ls in [("pre", PRE, "--"), ("post", POST, "-")]:
            t = u[(u.side == side) & (u.phase == ph)].groupby("run")[["n_switch", "n"]].sum()
            ax.plot(t.index, t.n_switch / t.n, ls, marker="o", ms=2.5, color=col, label=ph.capitalize())
        ax.set_xscale("log"); ax.set_xticks([1, 2, 5, 10]); ax.set_xticklabels(["1", "2", "5", "10"])
        ax.set_ylim(0, 0.45)
        ax.set_xlabel("Run length (same-side choices)")
        ax.set_title(title)
    a_top[0].set_ylabel("P(switch on next choice)")
    a_top[0].legend(loc="upper right", frameon=False)
    a_top[1].set_yticklabels([])

    # ---- C: per-mouse change in early switching, contra vs ipsi
    ax = a_top[2]
    w = cur[(cur.cohort == "unilateral")].pivot_table(index="animal", columns=["side", "phase"], values="p_run1_3")
    dc = (w[("contra", "post")] - w[("contra", "pre")]).to_numpy()
    di = (w[("ipsi", "post")] - w[("ipsi", "pre")]).to_numpy()
    for a, b in zip(dc, di):
        ax.plot([0, 1], [a, b], "-", color=fs.LIGHT, lw=0.6, zorder=1)
    strip(ax, [dc, di], ["Contra", "Ipsi"], [POST, fs.GREY], rng)
    ax.text(0.02, 0.99, f"Contra {fmt_p(lmf.signflip_p(dc))}\nIpsi {fmt_p(lmf.signflip_p(di))}\n"
            f"Contra − ipsi {fmt_p(lmf.signflip_p(dc - di))}", transform=ax.transAxes, ha="left", va="top",
            fontsize=fs.BASE_FONT_PT - 1.5, color=fs.MUTED)
    lo, hi = min(dc.min(), di.min()), max(dc.max(), di.max())
    ax.set_ylim(lo - 0.1 * (hi - lo), hi + 0.6 * (hi - lo))
    ax.set_ylabel("Δ P(switch), runs 1–3\n(post − pre)")
    ax.set_title("C  Early switching")

    # ---- D: side index, raw and normalised
    ax = a_bot[0]
    meas = [("p_run1", "Run 1"), ("p_run1_3", "Runs 1–3"), ("shape", "Shape")]
    obs = si[si.source == "observed"].set_index("measure")
    ax2 = ax.twinx()
    for i, (m, lab) in enumerate(meas):
        wv = cur[(cur.cohort == "unilateral")].pivot_table(index="animal", columns=["side", "phase"], values=m)
        dcm = (wv[("contra", "post")] - wv[("contra", "pre")]).to_numpy()
        dim = (wv[("ipsi", "post")] - wv[("ipsi", "pre")]).to_numpy()
        raw = dcm - dim; norm = raw / (np.abs(dcm) + np.abs(dim))
        for x, v, a_, col in [(i - 0.17, raw, ax, fs.INK), (i + 0.17, norm, ax2, fs.MUTED)]:
            lo_, hi_ = boot_ci(v)
            a_.scatter(x + rng.uniform(-0.05, 0.05, len(v)), v, s=6, color=col, alpha=0.5, lw=0)
            a_.errorbar(x, v.mean(), yerr=[[v.mean() - lo_], [hi_ - v.mean()]], fmt="o", ms=3.5, color=col, capsize=2, lw=1)
        ax.text(i, 1.0, f"raw {fmt_p(obs.loc[m, 'p_raw'])}\nnorm {fmt_p(obs.loc[m, 'p_norm'])}",
                transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=fs.BASE_FONT_PT - 2, color=fs.MUTED)
    ax.axhline(0, color=fs.LIGHT, lw=0.6, zorder=0)
    ax.set_xticks(range(len(meas))); ax.set_xticklabels([lab for _, lab in meas])
    ax.set_xlim(-0.5, len(meas) - 0.5)
    ax.set_ylabel("Raw index\nΔcontra − Δipsi", color=fs.INK)
    ax2.set_ylabel("Normalised index", color=fs.MUTED)
    ax2.set_ylim(-1.15, 1.15)
    ax2.spines["right"].set_visible(True)
    ax.set_title("D  Side index (mean, 95% CI)", pad=16)

    # ---- E: time control, early switching both sides
    ax = a_bot[1]
    vals = []
    for co in ["unilateral", "naive"]:
        wv = cur[(cur.cohort == co) & (cur.side == "all")].pivot(index="animal", columns="phase", values="p_run1_3")
        vals.append((wv.post - wv.pre).to_numpy())
    strip(ax, vals, ["Uni", "Naive"], [POST, fs.GREY], rng)
    ax.text(0.02, 0.99, f"vs naive {fmt_p(lmf.twogroup_p(vals[0], vals[1]))}", transform=ax.transAxes,
            ha="left", va="top", fontsize=fs.BASE_FONT_PT - 1.5, color=fs.MUTED)
    ax.set_ylabel("Δ P(switch), runs 1–3\n(both sides)")
    ax.set_title("E  Time control")

    # ---- F: slow-mode occupancy
    ax = a_bot[2]
    vals = []
    for co in ["unilateral", "naive"]:
        f = fits[(fits.cohort == co) & (fits.fit == "ref_fixed")].pivot(index="animal", columns="phase", values="occ_slow1")
        vals.append((f.post - f.pre).to_numpy())
    strip(ax, vals, ["Uni", "Naive"], [POST, fs.GREY], rng)
    ax.text(0.02, 0.99, f"vs naive {fmt_p(lmf.twogroup_p(vals[0], vals[1]))}", transform=ax.transAxes,
            ha="left", va="top", fontsize=fs.BASE_FONT_PT - 1.5, color=fs.MUTED)
    ax.set_ylabel("Δ slow-mode occupancy")
    ax.set_title("F  Slow modes")

    fs.save(fig, "explore_lesion_three_timescales")


if __name__ == "__main__":
    main()
