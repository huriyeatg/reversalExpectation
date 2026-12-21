"""
belief_clock_analysis.py
========================
Which clock, if any, carries an anticipatory push to switch beyond belief and
choice history? Naive cohort (31 mice, 594 sessions, Phase 2 selection).

For each clock in belief_clock (criterion = reference, run, sustained, belief):
  - full fit per mouse (concat scheme), started also from the belief-CK optimum
    with kappa = 0;
  - 5-fold CV by session (Phase 2 folds), held-out LL vs. belief-CK on common
    scored trials;
  - no-clock null: belief-CK agents (fitted parameters, no clock) simulated on
    the exact task and refitted with the clock model -> the kappa that choice
    history plus the task produce without any clock;
  - recovery: the clock model simulated with its fitted parameters, refitted;
  - posterior predictive signatures: P(choose worse | tau since criterion) and
    P(switch | trials in the current run), mice vs. simulated models.

Outputs: analysis/belief_clock/{fits, cv, null_recovery, ppc}.csv
Log: analysis/belief_clock.log
Run from reversalExpectation_py (numba required); resumable (cache/ per mouse):
    python -X utf8 behavior/beh_models/belief_clock_analysis.py > analysis/belief_clock.log 2>&1
"""

from __future__ import annotations

import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PY_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PY_ROOT / "behavior" / "lesion"))

import belief_clock as bc                     # noqa: E402
import elife_models as em                     # noqa: E402
import elife_simulate as es                   # noqa: E402
import elife_model_comparison as emc          # noqa: E402

OUT = PY_ROOT / "analysis" / "belief_clock"
CACHE = OUT / "cache"
CK = "belief_CK_exact"
CLOCKS = [bc.CRITERION, bc.RUN, bc.SUSTAINED, bc.BELIEF]
N_FOLDS, N_STARTS, N_SIM = 5, 6, 2
TAU_MAX, RUN_MAX = 15, 20


def layout(sess, reset):
    parts = [(s["c"], s["r"]) for s in sess]
    c, r, st = em.build_reset(parts) if reset else em.build_concat(parts)
    tau = np.zeros(len(c))
    for s, a in zip(sess, st):
        tau[a:a + len(s["c"])] = s["tau"]
    return c, r, tau, st


def common_mask(c, starts):
    m = ~np.isnan(c)
    m &= np.r_[False, ~np.isnan(c[:-1])]
    m[np.asarray(starts)] = False
    return m


def signatures(sessions, sim=True):
    """Counts for P(worse | tau) and P(switch | run length so far)."""
    w = np.zeros((TAU_MAX + 1, 2))
    s_ = np.zeros((RUN_MAX + 1, 2))
    for s in sessions:
        c = s["c"]
        if sim:
            better = np.where(s["rule"] == 1, -1.0, 1.0)
            ok = (s["tau"] >= 1) & (s["tau"] <= TAU_MAX) & (s["block_idx"] < s["block_idx"].max()) \
                & ~np.isnan(c)
            t = s["tau"][ok].astype(int)
            np.add.at(w[:, 0], t, (c[ok] != better[ok]).astype(float))
            np.add.at(w[:, 1], t, 1.0)
        # run length before each responded choice (responded trials only)
        cc = c[~np.isnan(c)]
        run = 0
        for i in range(1, len(cc)):
            run = run + 1 if (i == 1 or cc[i - 1] == cc[i - 2]) else 1
            if run <= RUN_MAX:
                s_[run, 0] += cc[i] != cc[i - 1]
                s_[run, 1] += 1
    return w, s_


def job(args):
    animal, sess, folds, lrand = args
    path = CACHE / f"{animal}.pkl"
    if path.exists():
        return pickle.load(open(path, "rb"))
    c, r, tau, st = layout(sess, False)
    ck = em.fit(CK, c, r, st, False, True, n_starts=N_STARTS, seed=0)
    out = {"animal": animal, "ck": ck, "fit": {}, "cv": [], "nr": [], "ppc": {}}
    x_ck0 = list(ck["params"]) + [0.0]
    for clk in CLOCKS:
        out["fit"][clk] = bc.fit(False, clk, c, r, st, False, tau, N_STARTS, 0, [x_ck0])
    # ---- CV
    for k in range(N_FOLDS):
        tr = [s for s, f in zip(sess, folds) if f != k]
        te = [s for s, f in zip(sess, folds) if f == k]
        if not tr or not te:
            continue
        ctr, rtr, ttr, sttr = layout(tr, True)
        cte, rte, tte, stte = layout(te, True)
        msk = common_mask(cte, stte)
        o = em.fit(CK, ctr, rtr, sttr, True, True, n_starts=N_STARTS, seed=1 + k)
        row = {"fold": k, "n": int(msk.sum()),
               "ll_ck": float(np.nansum(em.trial_loglik(CK, o["params"], cte, rte, stte, True, True)[msk]))}
        x0 = list(o["params"]) + [0.0]
        for clk in CLOCKS:
            oc = bc.fit(False, clk, ctr, rtr, sttr, True, ttr, N_STARTS, 1 + k, [x0])
            row[f"ll_{clk}"] = float(np.nansum(bc.trial_loglik(oc["params"], False, clk, cte, rte,
                                                                stte, True, tte)[msk]))
        out["cv"].append(row)
    # ---- no-clock null and recovery
    for rep in range(N_SIM):
        sims = es.simulate_like(CK, ck["params"], sess, lrand, seed=3001 * rep + 5)
        cs, rs, ts, sts = layout(sims, True)
        for clk in CLOCKS:
            o = bc.fit(False, clk, cs, rs, sts, True, ts, 4, rep, [x_ck0])
            out["nr"].append({"kind": "no_clock", "clock": clk, "rep": rep, "kappa_true": 0.0,
                              "kappa_fit": o["params"][4]})
    for clk in CLOCKS:
        xp = out["fit"][clk]["params"]
        for rep in range(N_SIM):
            sims = bc.simulate_like(xp, False, clk, sess, lrand, seed=7001 * rep + clk)
            cs, rs, ts, sts = layout(sims, True)
            o = bc.fit(False, clk, cs, rs, sts, True, ts, 4, rep, [xp])
            out["nr"].append({"kind": "recovery", "clock": clk, "rep": rep, "kappa_true": xp[4],
                              "kappa_fit": o["params"][4]})
    # ---- posterior predictive signatures
    w, s_ = np.zeros((TAU_MAX + 1, 2)), np.zeros((RUN_MAX + 1, 2))
    for rep in range(3):
        a, b = signatures(es.simulate_like(CK, ck["params"], sess, lrand, seed=911 * rep + 3))
        w, s_ = w + a, s_ + b
    out["ppc"]["ck"] = (w, s_)
    for clk in CLOCKS:
        w, s_ = np.zeros((TAU_MAX + 1, 2)), np.zeros((RUN_MAX + 1, 2))
        for rep in range(3):
            a, b = signatures(bc.simulate_like(out["fit"][clk]["params"], False, clk, sess, lrand,
                                               seed=911 * rep + 3))
            w, s_ = w + a, s_ + b
        out["ppc"][clk] = (w, s_)
    out["ppc"]["mice_run"] = signatures(sess, sim=False)[1]
    pickle.dump(out, open(path, "wb"))
    print(f"  {animal} done", flush=True)
    return out


def main():
    import lesion_modelfree as lmf
    from scipy.stats import wilcoxon
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    sessions = emc.load_cohort(emc.CSV_PATH)
    folds_all = emc.session_folds([s["animal"] for s in sessions], N_FOLDS, emc.FOLD_SEED)
    by = {}
    for s, f in zip(sessions, folds_all):
        by.setdefault(s["animal"], []).append((s, f))
    d = pd.read_csv(emc.CSV_PATH, usecols=["session_file", "trial_idx", "block_idx",
                                           "block_trial_random_added", "lesioned", "meets_criteria"])
    d = d[d["lesioned"].isna() & (d["meets_criteria"] == True)]  # noqa: E712
    lrand = es.empirical_lrandom(d.sort_values(["session_file", "trial_idx"]))
    args = []
    for a, lst in sorted(by.items()):
        lst.sort(key=lambda sf: sf[0]["date"])
        args.append((a, [s for s, _ in lst], [f for _, f in lst], lrand))
    c0, r0, t0, s0 = layout(args[0][1][:1], False)
    bc.fit(False, 1, c0, r0, s0, False, t0, 1)            # warm numba cache
    with Pool(2) as pool:
        res = pool.map(job, args, chunksize=1)

    fits, cvs, nrs, ppc = [], [], [], []
    for o in res:
        a = o["animal"]
        fits.append({"animal": a, "clock": "none (belief-CK)", "negloglike": o["ck"]["negloglike"]})
        for clk, f in o["fit"].items():
            fits.append({"animal": a, "clock": bc.CLOCK_NAMES[clk], "negloglike": f["negloglike"],
                         "starts_agree": f["starts_agree"],
                         **{f"par_{l}": v for l, v in zip(bc.SYM_LABELS, f["params"])}})
        cvs += [{"animal": a, **r} for r in o["cv"]]
        nrs += [{"animal": a, **r, "clock": bc.CLOCK_NAMES[r["clock"]]} for r in o["nr"]]
        for key, val in o["ppc"].items():
            if key == "mice_run":
                continue
            w, s_ = val
            name = "belief-CK" if key == "ck" else bc.CLOCK_NAMES[key]
            for t in range(1, TAU_MAX + 1):
                ppc.append({"animal": a, "model": name, "measure": "p_worse_tau", "x": t,
                            "p": w[t, 0] / w[t, 1] if w[t, 1] else np.nan})
            for k in range(1, RUN_MAX + 1):
                ppc.append({"animal": a, "model": name, "measure": "p_switch_run", "x": k,
                            "p": s_[k, 0] / s_[k, 1] if s_[k, 1] >= 5 else np.nan})
        m = o["ppc"]["mice_run"]
        for k in range(1, RUN_MAX + 1):
            ppc.append({"animal": a, "model": "mice", "measure": "p_switch_run", "x": k,
                        "p": m[k, 0] / m[k, 1] if m[k, 1] >= 5 else np.nan})
    fits, cvs, nrs, ppc = map(pd.DataFrame, (fits, cvs, nrs, ppc))
    import ck_anticipation_mechanism as ckm
    real = ckm.real_curves()
    real = real[real["tau"] <= TAU_MAX]
    ppc = pd.concat([ppc, pd.DataFrame({"animal": real["animal"].astype(str), "model": "mice",
                                        "measure": "p_worse_tau", "x": real["tau"],
                                        "p": real["p_worse"]})], ignore_index=True)
    for nm, df in [("fits", fits), ("cv", cvs), ("null_recovery", nrs), ("ppc", ppc)]:
        df.to_csv(OUT / f"{nm}.csv", index=False)

    pd.set_option("display.width", 220)
    print("\n=== Clock models vs belief-CK, naive cohort (31 mice) ===")
    t = cvs.groupby("animal").sum()
    nll = fits.pivot(index="animal", columns="clock", values="negloglike")
    rows = []
    for clk in CLOCKS:
        name = bc.CLOCK_NAMES[clk]
        kap = fits[fits.clock == name].set_index("animal")["par_kappa"]
        g = (t[f"ll_{clk}"] - t["ll_ck"]) / t["n"] * 1e3
        nul = nrs[(nrs.clock == name) & (nrs.kind == "no_clock")].groupby("animal")["kappa_fit"].mean()
        rec = nrs[(nrs.clock == name) & (nrs.kind == "recovery")]
        both = pd.concat([kap.rename("k"), nul.rename("n")], axis=1).dropna()
        rows.append({
            "clock": name, "kappa_median": kap.median(), "kappa_pos": f"{(kap > 0).sum()}/31",
            "p_kappa": lmf.signflip_p(kap.to_numpy()),
            "null_median": nul.median(), "p_real_vs_null": lmf.signflip_p((both.k - both.n).to_numpy()),
            "recovery_rho": rec["kappa_true"].corr(rec["kappa_fit"], method="spearman"),
            "LR>3.84": int((2 * (nll["none (belief-CK)"] - nll[name]) > 3.84).sum()),
            "cv_gain_mean": g.mean(), "cv_better": f"{(g > 0).sum()}/{len(g)}",
            "cv_p": wilcoxon(g).pvalue,
            "corr_kappa_alphaK": fits[fits.clock == name]["par_kappa"].corr(
                fits[fits.clock == name]["par_alpha_ck"], method="spearman")})
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    for meas, xs in [("p_worse_tau", [1, 3, 5, 8, 10, 12, 15]), ("p_switch_run", [1, 2, 3, 5, 8, 12, 16, 20])]:
        print(f"\n  {meas} (mean over mice):")
        q = ppc[(ppc.measure == meas) & ppc.x.isin(xs)].groupby(["model", "x"])["p"].mean().unstack("x")
        print(q.round(3).to_string())
    print(f"\nResults in {OUT}")


if __name__ == "__main__":
    main()
