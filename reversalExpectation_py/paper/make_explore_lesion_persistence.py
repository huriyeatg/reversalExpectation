"""
make_explore_lesion_persistence.py
==================================
Exploratory figure: do frontal lesions change the fast states or the
run-length dependence of persistence? Lesion cohort, animal = unit
(unilateral n = 9, bilateral n = 4, saline n = 4). Input:
analysis/lesion/glmhmm_run/ (behavior/lesion/lesion_glmhmm_run.py; GLM-HMM
with fast states, transitions fixed at the naive K = 2 fit, and one weight
per run-length bin).

  A  Model-free: change (post - pre) in P(switch on next choice | run
     length), mean ± SEM over mice, per group.
  B  Engaged state: change in the stay log-odds at each run length
     (previous-choice weight + run-bin weight; run 1 = previous choice alone),
     per mouse (thin) and group median (thick).
  C  Per mouse change in the run-length slope (stay log-odds at runs 6-9
     minus run 1) and in the posterior occupancy of the engaged state, with
     the within-group sign-flip p and the permutation p against saline.

Output: paper_figures/explore_lesion_persistence.svg
Usage (from reversalExpectation_py/): python paper/make_explore_lesion_persistence.py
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

D = fs.PY_ROOT / "analysis" / "lesion" / "glmhmm_run"
GROUPS = [("unilateral", "Unilateral", fs.CORAL, "o"),
          ("bilateral", "Bilateral", fs.GOLD, "s"),
          ("saline", "Saline", fs.GREY, "^")]
BINS = ["r2", "r3", "r4_5", "r6_9", "r10p"]
BIN_LAB = ["1", "2", "3", "4–5", "6–9", "10+"]
RUNS = np.arange(1, 11)


def fmt_p(p):
    return f"{p:.2g}" if p >= 0.001 else "<0.001"


def delta(df, value):
    wide = df.pivot(index=["animal", "group"], columns="phase", values=value)
    return (wide["post"] - wide["pre"]).rename(value).reset_index()


def main() -> None:
    fs.apply_style()
    rng = np.random.default_rng(0)
    fits = pd.read_csv(D / "fits.csv", dtype={"animal": str})
    ppc = pd.read_csv(D / "ppc.csv", dtype={"animal": str})
    k = fits[fits.model == "K2fast_bins"].copy()
    k["net_r1"] = k.w_prev_eng
    for b in BINS:
        k[f"net_{b}"] = k.w_prev_eng + k[f"w_{b}_eng"]
    k["slope"] = k.net_r6_9 - k.net_r1

    fig, axs = plt.subplots(1, 4, figsize=(fs.mm(fs.DOUBLE_COL_MM), fs.mm(62)), layout="constrained",
                            gridspec_kw={"width_ratios": [1.15, 1.15, 0.8, 0.8]})

    # ---- A: model-free change in P(switch | run)
    ax = axs[0]
    ppc = ppc[ppc.run <= RUNS[-1]].copy()
    ppc["p"] = ppc.n_switch_obs / ppc.n_obs
    dp = ppc.pivot_table(index=["animal", "group", "run"], columns="phase", values="p")
    dp = (dp["post"] - dp["pre"]).rename("d").reset_index()
    for g, lab, col, mk in GROUPS:
        m = dp[dp.group == g].groupby("run").d
        mu, se = m.mean(), m.std(ddof=1) / np.sqrt(m.count())
        ax.fill_between(mu.index, mu - se, mu + se, color=col, alpha=0.15, lw=0)
        ax.plot(mu.index, mu, "-", marker=mk, ms=2.5, color=col, label=f"{lab} (n = {m.count().iloc[0]})")
    ax.axhline(0, color=fs.LIGHT, lw=0.6, zorder=0)
    ax.set_xscale("log"); ax.set_xticks([1, 2, 5, 10]); ax.set_xticklabels(["1", "2", "5", "10"])
    ax.set_xlabel("Run length (same-side choices)")
    ax.set_ylabel("Δ P(switch), post − pre")
    ax.set_title("A  Fewer early switches")
    ax.legend(loc="lower right", frameon=False)

    # ---- B: change in engaged stay log-odds by run length
    ax = axs[1]
    cols = ["net_r1"] + [f"net_{b}" for b in BINS]
    dn = pd.concat([delta(k, c).set_index(["animal", "group"]) for c in cols], axis=1).reset_index()
    x = np.arange(len(cols))
    for g, lab, col, mk in GROUPS:
        sub = dn[dn.group == g]
        for _, r in sub.iterrows():
            ax.plot(x, r[cols].to_numpy(float), "-", color=col, lw=0.4, alpha=0.4)
        ax.plot(x, sub[cols].median().to_numpy(), "-", marker=mk, ms=3, color=col, lw=1.6, label=lab)
    ax.axhline(0, color=fs.LIGHT, lw=0.6, zorder=0)
    ax.set_xticks(x); ax.set_xticklabels(BIN_LAB)
    ax.set_xlabel("Run length")
    ax.set_ylabel("Δ stay log-odds, engaged\n(post − pre)")
    ax.set_title("B  Run dependence flattens")

    # ---- C, D: per-mouse change in slope and in engaged occupancy
    for ax, comp, ylab, title in [(axs[2], "slope", "Δ run slope\n(runs 6–9 − run 1)", "C  Slope"),
                                  (axs[3], "occ_eng", "Δ occupancy,\nengaged state", "D  States")]:
        d = delta(k, comp)
        sal = d.loc[d.group == "saline", comp].to_numpy()
        vals = [d.loc[d.group == g, comp].to_numpy() for g, *_ in GROUPS]
        for i, ((g, lab, col, mk), v) in enumerate(zip(GROUPS, vals)):
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=9, marker=mk, color=col, alpha=0.8, lw=0)
            ax.plot([i - 0.25, i + 0.25], [np.median(v)] * 2, color=col, lw=1.6)
        ax.axhline(0, color=fs.LIGHT, lw=0.6, zorder=0)
        lo, hi = min(v.min() for v in vals), max(v.max() for v in vals)
        span = hi - lo
        lines = []
        for (g, lab, *_), v in zip(GROUPS, vals):
            txt = f"{lab[:3]}: p = {fmt_p(lmf.signflip_p(v))}"
            if g != "saline":
                txt += f", vs sal {fmt_p(lmf.twogroup_p(v, sal))}"
            lines.append(txt)
        ax.text(0.02, 0.99, "\n".join(lines), transform=ax.transAxes, ha="left", va="top",
                fontsize=fs.BASE_FONT_PT - 2, color=fs.MUTED, linespacing=1.3)
        ax.set_ylim(lo - 0.1 * span, hi + 0.6 * span)
        ax.set_xticks(range(len(GROUPS))); ax.set_xticklabels(["Uni", "Bi", "Sal"])
        ax.set_ylabel(ylab)
        ax.set_title(title)

    fs.save(fig, "explore_lesion_persistence")


if __name__ == "__main__":
    main()
