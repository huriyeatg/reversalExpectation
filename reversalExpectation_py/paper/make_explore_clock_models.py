"""
make_explore_clock_models.py
============================
Exploratory figure: separating choice history from anticipation with clocks the
animal can keep. Naive mice (n = 31). Inputs: analysis/belief_clock/ and
analysis/belief_clock2/ (behavior/beh_models/belief_clock*_analysis.py).

Row 1 - one clock added to belief-CK (push away from the last choice,
         V_last -= kappa * clock):
  A  held-out LL gain over belief-CK per mouse, for each clock
  B  fitted kappa per mouse (kappa < 0 = less switching as the clock grows)
  C  P(switch | trials in the current run): mice vs. belief-CK vs. the
     run-clock model (simulated)
Row 2 - history model (belief-CK + run clock) plus an anticipation clock:
  D  kappa2 per mouse (belief flip clock, criterion clock) vs. history-only
     agents refitted (null)
  E  held-out LL gain over the history model
  F  P(choose worse | tau since criterion): mice vs. simulated models

Output: paper_figures/explore_clock_models.svg
Usage (from reversalExpectation_py/): python paper/make_explore_clock_models.py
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
import ck_anticipation_mechanism as ckm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

D1 = fs.PY_ROOT / "analysis" / "belief_clock"
D2 = fs.PY_ROOT / "analysis" / "belief_clock2"
CLOCKS = [(1, "run"), (2, "sustained"), (3, "belief"), (0, "criterion")]
LAB = {"run": "Own\nswitch", "sustained": "Own\nsustained\nswitch",
       "belief": "Belief\nflip", "criterion": "Criterion*"}


def fmt_p(p):
    return f"p = {p:.2g}" if p >= 0.001 else "p < 0.001"


def letter(ax, l, x=-0.3):
    ax.text(x, 1.05, l, transform=ax.transAxes, fontsize=fs.BASE_FONT_PT + 3,
            fontweight="bold", va="bottom")


def strip(ax, values, labels, colors, rng, clip=None):
    for i, (v, col) in enumerate(zip(values, colors)):
        v = np.asarray(v, float)
        if clip is not None:
            out = v < clip
            ax.scatter(i + rng.uniform(-0.15, 0.15, (~out).sum()), v[~out], s=7, color=col,
                       alpha=0.8, lw=0)
            if out.any():
                ax.scatter(i + rng.uniform(-0.15, 0.15, out.sum()), np.full(out.sum(), clip),
                           s=9, marker="v", color=col, lw=0)
        else:
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=7, color=col, alpha=0.8, lw=0)
        ax.errorbar(i, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), color=fs.INK,
                    marker="_", ms=10, mew=1.3, lw=1)
    ax.axhline(0, color=fs.MUTED, lw=0.5)
    ax.set_xticks(range(len(labels)), labels, fontsize=fs.BASE_FONT_PT - 1)
    ax.set_xlim(-0.6, len(labels) - 0.4)


def curve(ax, w, col, ls, mk, lab):
    m, s = w.mean(), w.std(ddof=1) / np.sqrt(w.notna().sum())
    ax.fill_between(m.index, m - s, m + s, color=col, alpha=0.12, lw=0)
    ax.plot(m.index, m, color=col, ls=ls, marker=mk, ms=2, lw=1.1, label=lab)


def main() -> None:
    fs.apply_style()
    rng = np.random.default_rng(0)
    f1 = pd.read_csv(D1 / "fits.csv", dtype={"animal": str})
    cv1 = pd.read_csv(D1 / "cv.csv", dtype={"animal": str})
    p1 = pd.read_csv(D1 / "ppc.csv", dtype={"animal": str})
    f2 = pd.read_csv(D2 / "fits.csv", dtype={"animal": str})
    cv2 = pd.read_csv(D2 / "cv.csv", dtype={"animal": str})
    nr2 = pd.read_csv(D2 / "null_recovery.csv", dtype={"animal": str}, keep_default_na=False,
                      na_values=[""])
    p2 = pd.read_csv(D2 / "ppc.csv", dtype={"animal": str})

    fig = plt.figure(figsize=(fs.mm(fs.DOUBLE_COL_MM), fs.mm(120)), layout="constrained")
    top, bot = fig.subfigures(2, 1, hspace=0.05)
    a_top = top.subplots(1, 3, gridspec_kw={"width_ratios": [1.1, 1.1, 1]})
    a_bot = bot.subplots(1, 3, gridspec_kw={"width_ratios": [0.9, 0.9, 1.2]})
    top.suptitle("One clock added to belief-CK", fontsize=fs.BASE_FONT_PT + 1, x=0.02, ha="left")
    bot.suptitle("History model (belief-CK + own-switch clock) + an anticipation clock",
                 fontsize=fs.BASE_FONT_PT + 1, x=0.02, ha="left")

    # ---- A: CV gain over belief-CK
    t = cv1.groupby("animal").sum()
    gains = [((t[f"ll_{k}"] - t["ll_ck"]) / t["n"] * 1e3).to_numpy() for k, _ in CLOCKS]
    cols = [fs.GREEN, fs.GREEN, fs.GREY, fs.GREY]
    strip(a_top[0], gains, [LAB[n] for _, n in CLOCKS], cols, rng, clip=-6)
    for i, g in enumerate(gains):
        a_top[0].text(i, 1.0, f"{(g > 0).sum()}/{len(g)}", transform=a_top[0].get_xaxis_transform(),
                      ha="center", va="bottom", fontsize=fs.BASE_FONT_PT - 1.5, color=fs.MUTED)
    a_top[0].set_ylim(-6.5, 12)
    a_top[0].set_ylabel("Held-out LL − belief-CK\n(10⁻³ nats / trial)")
    letter(a_top[0], "A")

    # ---- B: kappa per clock
    ks = [f1[f1.clock == n]["par_kappa"].to_numpy() for _, n in CLOCKS]
    strip(a_top[1], ks, [LAB[n] for _, n in CLOCKS], cols, rng)
    for i, k in enumerate(ks):
        a_top[1].text(i, 1.0, f"{(k > 0).sum()}/31 > 0", transform=a_top[1].get_xaxis_transform(),
                      ha="center", va="bottom", fontsize=fs.BASE_FONT_PT - 1.5, color=fs.MUTED)
    a_top[1].set_ylabel("κ (push to switch per trial)")
    letter(a_top[1], "B")

    # ---- C: P(switch | run length)
    ax = a_top[2]
    q = p1[p1.measure == "p_switch_run"]
    for model, col, ls, mk, lab in [("mice", fs.INK, "-", "o", "Mice"),
                                    ("belief-CK", fs.GOLD, (0, (3, 2)), None, "belief-CK"),
                                    ("run", fs.GREEN, "-", None, "+ own-switch clock")]:
        w = q[q.model == model].pivot(index="animal", columns="x", values="p")
        curve(ax, w, col, ls, mk, lab)
    ax.set_yscale("log")
    ax.set_yticks([0.05, 0.1, 0.2, 0.4], ["0.05", "0.1", "0.2", "0.4"])
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("Trials in the current run")
    ax.set_ylabel("P(switch)")
    ax.legend(frameon=False, fontsize=fs.BASE_FONT_PT - 1.5, loc="upper right")
    letter(ax, "C")

    # ---- D: kappa2 vs history-only null
    ax = a_bot[0]
    vals, labs, cl = [], [], []
    for name, lab in [("belief", "Belief\nflip"), ("criterion", "Criterion*")]:
        k2 = f2[f2.model == f"history + {name}"].set_index("animal")["par_kappa2"]
        nul = nr2[(nr2.clock2 == name) & (nr2.kind == "history_only")].groupby("animal")["k2_fit"].mean()
        vals += [k2.to_numpy(), nul.to_numpy()]
        labs += [f"{lab}\nmice", "null"]
        cl += [fs.GREEN, fs.GREY]
        ax.text(len(vals) - 2, 1.0, f"{(k2 > 0).sum()}/31 > 0\n{fmt_p(lmf.signflip_p(k2.to_numpy()))}",
                transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=fs.BASE_FONT_PT - 2, color=fs.MUTED)
    strip(ax, vals, labs, cl, rng)
    ax.set_ylabel("κ₂ (anticipation term)")
    letter(ax, "D")

    # ---- E: CV gain vs history model
    ax = a_bot[1]
    t2 = cv2.groupby("animal").sum()
    g2 = [((t2[f"ll_{k}"] - t2["ll_H"]) / t2["n"] * 1e3).to_numpy() for k in (3, 0)]
    strip(ax, g2, ["Belief\nflip", "Criterion*"], [fs.GREEN, fs.GREEN], rng, clip=-10)
    for i, g in enumerate(g2):
        ax.text(i, 1.0, f"{(g > 0).sum()}/{len(g)} better", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=fs.BASE_FONT_PT - 1.5, color=fs.MUTED)
    ax.set_ylim(-11, 4)
    ax.set_ylabel("Held-out LL − history model\n(10⁻³ nats / trial)")
    letter(ax, "E")

    # ---- F: P(worse | tau)
    ax = a_bot[2]
    real = ckm.real_curves()
    real = real[real.tau <= 15].pivot(index="animal", columns="tau", values="p_worse")
    curve(ax, real, fs.INK, "-", "o", "Mice")
    for model, col, ls, lab in [("history (run)", fs.GOLD, (0, (3, 2)), "History model"),
                                ("history + belief", fs.GREEN, "-", "+ belief-flip clock"),
                                ("history + criterion", fs.CORAL, (0, (1, 1)), "+ criterion clock*")]:
        w = p2[p2.model == model].pivot(index="animal", columns="tau", values="p_worse")
        curve(ax, w, col, ls, None, lab)
    ax.set_xlabel("τ (trials since criterion)")
    ax.set_ylabel("P(choose worse)")
    ax.legend(frameon=False, fontsize=fs.BASE_FONT_PT - 1.5, loc="upper left")
    letter(ax, "F")

    fig.text(0.0, -0.035,
             "Clocks count trials up to the previous trial: since the mouse's own last switch, since "
             "its last switch followed by ≥ 3 choices on the new side, since the model's belief last "
             "flipped, or *since the task criterion\n(not known to the mouse; reference). Fits to "
             "the real data (A, B, D, E); simulations of the fitted models on the exact task (C, F; "
             "D null: history-only agents refitted, 2 per mouse). 5-fold CV by session. p: exact "
             "sign-flip test across mice.",
             fontsize=fs.BASE_FONT_PT - 1, color=fs.MUTED, va="top")
    fs.save(fig, "explore_clock_models")


if __name__ == "__main__":
    main()
