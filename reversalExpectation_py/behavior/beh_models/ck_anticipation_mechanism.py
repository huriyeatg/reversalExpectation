"""
ck_anticipation_mechanism.py
============================
Why does a choice kernel (CK) mimic anticipation? Simulation tests of the
explanation given to Huriye, using fitted parameters and the exact task
(elife_simulate: 10-hit criterion, then L_Random extra trials).

Part 1 - naive cohort (31 mice, belief_CK_exact fits, eLife "concat" scheme):
  P(choose worse | tau) in the L_Random phase for
    real mice;
    belief-CK agents with the fitted parameters (no clock, constant hazard);
    the same agents with the choice kernel switched off (beta_K = 0);
    belief agents fitted without a CK (belief_exact);
  each also with every L_Random fixed at 40 trials, to see whether the rise
  saturates (relaxation from the criterion) or keeps growing (a clock).
  Also the choice-kernel difference CK(better) - CK(worse) before each choice,
  recomputed from the simulated choices, as a function of tau.

Part 2 - unilateral lesion (9 mice, belief_CK_bilateral fits from step 3):
  agents with pre-lesion parameters, then with one group of parameters
  replaced by its post-lesion value (H, alpha_K, or beta / beta_K), and with
  all post-lesion parameters. All simulated on each mouse's pre-lesion
  sessions (same lengths and misses), so only the parameters differ.
  Measured: change in late P(better) (tau >= 10) in lesion-better and
  contra-better blocks, vs. the real change.

Outputs: analysis/ck_mechanism/{naive_curves.csv, lesion_decomposition.csv}
Log:     analysis/ck_mechanism.log
Run from reversalExpectation_py (numba required):
    python -X utf8 behavior/beh_models/ck_anticipation_mechanism.py > analysis/ck_mechanism.log 2>&1
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PY_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PY_ROOT / "behavior" / "lesion"))

import elife_models as em                     # noqa: E402
import elife_simulate as es                   # noqa: E402
import elife_model_comparison as emc          # noqa: E402  (load_cohort, session_tau)

CSV = PY_ROOT / "analysis" / "bandit_R71_lesion.csv"
FITS = PY_ROOT / "analysis" / "elife_model_comparison" / "full_fits.csv"
STEP3 = PY_ROOT / "analysis" / "lesion" / "step3_fits.csv"
OUT = PY_ROOT / "analysis" / "ck_mechanism"
TAU_MAX = 39
N_REP_NAIVE, N_REP_LESION = 3, 10


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def ck_difference(c, better, a_ck):
    """CK(better) - CK(worse) before each choice, recomputed from the choices
    (same update as the model: chosen side -> (1-a)CK + a, other -> (1-a)CK;
    no update on a miss). Starts at 0 in each session."""
    ckr = ckl = 0.0
    out = np.full(len(c), np.nan)
    for t in range(len(c)):
        out[t] = (ckr - ckl) if better[t] == 1 else (ckl - ckr)
        if c[t] == 1:
            ckr, ckl = (1 - a_ck) * ckr + a_ck, (1 - a_ck) * ckl
        elif c[t] == -1:
            ckr, ckl = (1 - a_ck) * ckr, (1 - a_ck) * ckl + a_ck
    return out


def sim_curve(sims, a_ck=None):
    """Per-tau counts of worse choices (and mean CK difference) for simulated
    sessions: tau >= 1, complete blocks only."""
    rows = []
    for s in sims:
        better = np.where(s["rule"] == 1, -1.0, 1.0)
        ok = (s["tau"] >= 1) & (s["tau"] <= TAU_MAX) & (s["block_idx"] < s["block_idx"].max()) \
            & ~np.isnan(s["c"])
        d = pd.DataFrame({"tau": s["tau"][ok].astype(int), "worse": (s["c"][ok] != better[ok])})
        if a_ck is not None:
            d["ckdiff"] = ck_difference(s["c"], better, a_ck)[ok]
        rows.append(d)
    d = pd.concat(rows)
    agg = {"worse": ["sum", "size"]}
    if a_ck is not None:
        agg["ckdiff"] = ["sum"]
    g = d.groupby("tau").agg(agg)
    g.columns = ["_".join(c) for c in g.columns]
    return g.reset_index()


def real_curves() -> pd.DataFrame:
    """P(worse | tau) of the naive cohort in the L_Random phase, per animal."""
    cols = ["animal", "session_file", "trial_idx", "choice", "hr_side", "block_idx",
            "block_trial_to_crit", "block_trial_random_added", "lesioned", "meets_criteria"]
    df = pd.read_csv(CSV, usecols=cols)
    df = df[df["lesioned"].isna() & (df["meets_criteria"] == True)]   # noqa: E712
    df = df.sort_values(["session_file", "trial_idx"])
    pos = df.groupby(["session_file", "block_idx"]).cumcount()
    tau = pos - df["block_trial_to_crit"]
    last = df.groupby("session_file")["block_idx"].transform("max")
    ok = (tau >= 1) & (tau < df["block_trial_random_added"]) & (df["block_idx"] < last) \
        & df["choice"].notna() & (tau <= 15)
    d = df[ok].assign(tau=tau[ok].astype(int), worse=(df["choice"] != df["hr_side"])[ok])
    g = d.groupby(["animal", "tau"])["worse"].mean().reset_index()
    return g.rename(columns={"worse": "p_worse"}).assign(condition="real mice")


# ---------------------------------------------------------------------------
# Part 1: naive cohort
# ---------------------------------------------------------------------------
def part1() -> pd.DataFrame:
    sessions = emc.load_cohort(CSV)
    by_animal = {}
    for s in sessions:
        by_animal.setdefault(s["animal"], []).append(s)
    lr_df = pd.read_csv(CSV, usecols=["session_file", "trial_idx", "block_idx",
                                      "block_trial_random_added", "lesioned", "meets_criteria"])
    lr_df = lr_df[lr_df["lesioned"].isna() & (lr_df["meets_criteria"] == True)]  # noqa: E712
    lrand = es.empirical_lrandom(lr_df.sort_values(["session_file", "trial_idx"]))
    fits = pd.read_csv(FITS, dtype={"animal": str})
    fits = fits[fits["scheme"] == "concat"].set_index(["model", "animal"])

    rows = []
    for animal, sess in by_animal.items():
        pc = fits.loc[("belief_CK_exact", animal)]
        p_ck = [pc["par_H"], pc["par_beta"], pc["par_alpha_ck"], pc["par_beta_ck"]]
        pb = fits.loc[("belief_exact", animal)]
        p_b = [pb["par_H"], pb["par_beta"]]
        conds = [("belief-CK (fitted)", "belief_CK_exact", p_ck, p_ck[2]),
                 ("belief-CK, CK off", "belief_CK_exact", [p_ck[0], p_ck[1], p_ck[2], 0.0], p_ck[2]),
                 ("belief (fitted, no CK)", "belief_exact", p_b, None)]
        for blocks, lr in [("empirical L_Random", lrand), ("L_Random = 40", np.array([40]))]:
            for name, model, par, a_ck in conds:
                cur = []
                for rep in range(N_REP_NAIVE):
                    sims = es.simulate_like(model, par, sess, lr, seed=101 * rep + 7)
                    cur.append(sim_curve(sims, a_ck))
                g = pd.concat(cur).groupby("tau").sum().reset_index()
                g["p_worse"] = g["worse_sum"] / g["worse_size"]
                if a_ck is not None:
                    g["ck_diff"] = g["ckdiff_sum"] / g["worse_size"]
                rows.append(g.assign(animal=animal, condition=name, blocks=blocks))
        print(f"  naive {animal} done", flush=True)
    sim = pd.concat(rows)
    real = real_curves().assign(blocks="empirical L_Random")
    return pd.concat([sim, real], ignore_index=True)


# ---------------------------------------------------------------------------
# Part 2: lesion decomposition
# ---------------------------------------------------------------------------
def part2() -> pd.DataFrame:
    import lesion_modelfree as lmf
    import lesion_vhr_fits as V
    jobs, lrand = V.load_jobs()
    f = pd.read_csv(STEP3, dtype={"animal": str})
    f = f[(f["model"] == "belief_CK_bilateral") & (f["group"] == "unilateral")]
    lab = em.MODELS["belief_CK_bilateral"].labels           # H_L, H_R, aK_L, aK_R, beta, beta_ck
    groups = {"H": [0, 1], "alpha_K": [2, 3], "beta, beta_K": [4, 5]}
    rows = []
    for animal, d in f.groupby("animal"):
        pre = d[d["phase"] == "pre"][[f"par_{l}" for l in lab]].to_numpy(float)[0]
        post = d[d["phase"] == "post"][[f"par_{l}" for l in lab]].to_numpy(float)[0]
        info, sess = jobs[(animal, "pre")]
        conds = {"pre": pre, "all post": post}
        for g, idx in groups.items():
            x = pre.copy()
            x[idx] = post[idx]
            conds[f"post {g}"] = x
        # real late change (from the raw data, both phases)
        for cname, par in conds.items():
            sig = []
            for rep in range(N_REP_LESION):
                sims = es.simulate_like("belief_CK_bilateral", par, sess, lrand,
                                        seed=7919 * rep + 3)
                sig.append(pd.concat([V.sim_signature(s, info["lesion_side"]) for s in sims]))
            s = pd.concat(sig)
            s = s[s["tbin"].isin(V.LATE)].groupby("btype")[["size", "sum"]].sum()
            for bt, r in s.iterrows():
                rows.append({"animal": animal, "condition": cname, "btype": bt,
                             "late_p_better": r["sum"] / r["size"]})
        print(f"  lesion {animal} done", flush=True)
    out = pd.DataFrame(rows)
    base = out[out["condition"] == "pre"].set_index(["animal", "btype"])["late_p_better"]
    out["change_vs_pre"] = out["late_p_better"] - out.set_index(["animal", "btype"]).index.map(base)
    # real change, same definition
    raw = pd.read_csv(PY_ROOT / "analysis" / "lesion" / "step3_raw_signature.csv", dtype={"animal": str})
    raw = raw[(raw["group"] == "unilateral") & raw["tbin"].isin(V.LATE)]
    g = raw.groupby(["animal", "phase", "btype"])[["size", "sum"]].sum()
    g = (g["sum"] / g["size"]).unstack("phase")
    real = (g["post"] - g["pre"]).rename("change_vs_pre").reset_index().assign(condition="real")
    out = pd.concat([out, real], ignore_index=True)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "naive_curves.csv").exists():                 # part 1 already computed
        p1 = pd.read_csv(OUT / "naive_curves.csv", dtype={"animal": str})
    else:
        print("Part 1: naive cohort", flush=True)
        p1 = part1()
        p1.to_csv(OUT / "naive_curves.csv", index=False)
    print("Part 2: lesion decomposition", flush=True)
    p2 = part2()
    p2.to_csv(OUT / "lesion_decomposition.csv", index=False)

    import lesion_modelfree as lmf
    pd.set_option("display.width", 200)
    print("\n=== Part 1: P(worse | tau), mean over 31 mice ===")
    show = [1, 2, 4, 6, 8, 10, 12, 15, 20, 25, 30, 39]
    t = p1[p1["tau"].isin(show)].groupby(["blocks", "condition", "tau"])["p_worse"].mean()
    print(t.unstack("tau").round(3).to_string())
    print("\n  CK(better) - CK(worse) before the choice, belief-CK agents:")
    ck = p1[p1["condition"] == "belief-CK (fitted)"]
    print(ck[ck["tau"].isin(show)].groupby(["blocks", "tau"])["ck_diff"].mean().unstack("tau")
          .round(3).to_string())

    print("\n=== Part 2: change in late P(better) (tau >= 10), unilateral mice (n = 9) ===")
    rows = []
    for (cond, bt), d in p2[p2["condition"] != "pre"].groupby(["condition", "btype"]):
        x = d["change_vs_pre"].to_numpy()
        rows.append({"condition": cond, "btype": bt, "mean": x.mean(),
                     "n_neg": int((x < 0).sum()), "p": lmf.signflip_p(x)})
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print(f"\nResults in {OUT}")


if __name__ == "__main__":
    main()
