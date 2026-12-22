"""
make_explore_persistence_components.py
======================================
Exploratory figure: components of choice persistence. Naive mice (n = 31).
Input: analysis/glmhmm_vs_run/ (behavior/beh_models/glmhmm_run_persistence.py,
parts cv, simcv and shape).

  A  P(switch on next choice | run length so far): mice vs. agents simulated
     from K2, K2 + log run and fast K2 + run bins (3 replicates, exact task).
  B  Held-out log-likelihood gain over K2 per mouse (5-fold session CV):
     K3, K4, K2 + log run, the same comparison on mice simulated from K2
     (control), fast K2 + run bins and free K2 + run bins.
     "Fast" = transitions fixed at the primary K2 fit; "free" = estimated.
  C  Run-bin weights (log-odds of repeating, vs. run 1) of the full-data
     fast K2 + run bins model, per state.

Output: paper_figures/explore_persistence_components.svg
Usage (from reversalExpectation_py/): python paper/make_explore_persistence_components.py
"""

from __future__ import annotations

import json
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
CURVES = [("mice", "Mice", fs.INK, "o", "-"),
          ("K2", "K2", fs.GREY, "s", "--"),
          ("K2_run", "K2 + log run", fs.CORAL, "^", ":"),
          ("K2fast_bins", "Fast K2 + run bins", fs.GREEN, "D", "-")]
GAINS = [("K3", "K3"), ("K4", "K4"), ("K2_run", "K2 + log run"), ("sim", "Sim. K2 mice: log run"),
         ("K2fast_bins", "Fast K2 + bins"), ("K2_bins", "Free K2 + bins")]
BINS = ["2", "3", "4–5", "6–9", "10+"]


def fmt_p(p):
    return f"p = {p:.2g}" if p >= 0.001 else "p < 0.001"


def held_out(path: Path) -> pd.DataFrame:
    cv = pd.read_csv(path, dtype={"animal": str})
    pa = cv.groupby(["animal", "model"])[["ll", "n_obs"]].sum().reset_index()
    pa["lpt"] = pa.ll / pa.n_obs
    return pa.pivot(index="animal", columns="model", values="lpt")


def main() -> None:
    fs.apply_style()
    rng = np.random.default_rng(0)
    ppc = pd.read_csv(D / "ppc_models.csv")
    ppc["p"] = ppc.n_switch / ppc.n_trials
    cv = pd.read_csv(D / "persistence_models_cv_by_animal.csv", dtype={"animal": str}).set_index("animal")
    cv.columns = [c.replace("heldout_ll_per_trial_", "") for c in cv.columns]
    sim = held_out(D / "simcv_rep0_checkpoint.csv")
    w_fast = np.array(json.loads((D / "full_K2fast_bins.json").read_text())["W"])

    fig, axs = plt.subplots(1, 3, figsize=(fs.mm(fs.DOUBLE_COL_MM), fs.mm(70)), layout="constrained",
                            gridspec_kw={"width_ratios": [1.1, 1.35, 0.9]})

    # ---- A: P(switch | run length), mice vs. simulated models
    ax = axs[0]
    for key, lab, col, mk, ls in CURVES:
        t = ppc[ppc.source == key].sort_values("run")
        ax.plot(t.run, t.p, ls, marker=mk, ms=2.5, color=col, label=lab, zorder=3 if key == "mice" else 2)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20]); ax.set_xticklabels(["1", "2", "5", "10", "20"])
    ax.set_ylim(0, 0.8); ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    ax.set_xlabel("Run length (same-side choices)")
    ax.set_ylabel("P(switch on next choice)")
    ax.set_title("A  Binned run fits the curve")
    ax.legend(loc="upper right", frameon=False, handlelength=2.2)

    # ---- B: held-out gain over K2 per mouse
    ax = axs[1]
    vals = []
    for key, _ in GAINS:
        v = (sim["K2_run"] - sim["K2"]) if key == "sim" else (cv[key] - cv["K2"])
        vals.append(v.to_numpy() * 1e3)
    for i, ((key, _), v) in enumerate(zip(GAINS, vals)):
        col = fs.LIGHT if key == "sim" else fs.INK
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=6, color=col, alpha=0.7, lw=0)
        ax.plot([i - 0.28, i + 0.28], [np.median(v)] * 2, color=fs.MUTED if key == "sim" else fs.INK, lw=1.6)
    ax.axhline(0, color=fs.LIGHT, lw=0.6, zorder=0)
    top = max(v.max() for v in vals)
    for i, v in enumerate(vals):
        ax.text(i, top * 1.06, f"{(v > 0).sum()}/{len(v)}", ha="center", va="bottom",
                fontsize=fs.BASE_FONT_PT - 1.5, color=fs.MUTED)
    ax.set_ylim(min(v.min() for v in vals) - 1.5, top * 1.25)
    ax.set_xticks(range(len(GAINS)))
    ax.set_xticklabels([lab for _, lab in GAINS], rotation=40, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Held-out LL gain over K2\n(10⁻³ nats / trial)")
    ax.set_title("B  Run adds to fast states")

    # ---- C: run-bin weights by state (fast K2 + bins)
    ax = axs[2]
    xb = np.arange(len(BINS))
    ax.plot(xb, w_fast[0, 3:], "-o", ms=3, color=fs.GREEN, label="Engaged")
    ax.plot(xb, w_fast[1, 3:], "--s", ms=3, color=fs.GREY, label="Disengaged")
    ax.axhline(0, color=fs.LIGHT, lw=0.6, zorder=0)
    ax.set_xticks(xb); ax.set_xticklabels(BINS)
    ax.set_ylim(-0.5, 4.6)
    ax.set_xlabel("Run length (vs. run 1)")
    ax.set_ylabel("Stay weight (log-odds)")
    ax.set_title("C  Run effect by state")
    ax.legend(loc="upper left", frameon=False)

    # Key statistics printed for the caption / text
    for key, _ in GAINS:
        v = vals[[k for k, _ in GAINS].index(key)] / 1e3
        print(f"    {key:12s} gain over K2: {v.mean()*1e3:+.2f} ± {v.std(ddof=1)/np.sqrt(len(v))*1e3:.2f}"
              f" ×10⁻³ nats/trial, {(v > 0).sum()}/{len(v)}, {fmt_p(lmf.signflip_p(v))}")
    fs.save(fig, "explore_persistence_components")


if __name__ == "__main__":
    main()
