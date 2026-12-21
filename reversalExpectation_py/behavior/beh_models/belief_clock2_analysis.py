"""
belief_clock2_analysis.py
=========================
Separating choice history from anticipation (Huriye, Dec 2026). The one-clock
analysis (belief_clock_analysis.py) showed that a run-length term improves
belief-CK a lot, with kappa < 0 in every mouse: the longer the current run,
the LESS the mouse switches (growing persistence, i.e. a better choice-history
model), the opposite of anticipation. Here the run term models choice history,
and a second clock tests for anticipation on top of it:

  history model  H:  belief-CK + kappa_run * run length            (5 params)
  H + belief:        + kappa2 * trials since the belief last flipped
  H + criterion:     + kappa2 * trials since the task criterion (reference;
                       not known to the animal)

kappa2 > 0 = a push to switch that grows with time, beyond belief and choice
history. For each mouse: full fits, 5-fold CV against H (Phase 2 folds); null:
history-only agents (H fitted, kappa2 = 0) simulated on the exact task and
refitted with H + clock2; recovery of kappa2; posterior predictive
P(choose worse | tau).

Outputs: analysis/belief_clock2/{fits, cv, null_recovery, ppc}.csv
Log: analysis/belief_clock2.log
Run from reversalExpectation_py; resumable (cache/ per mouse):
    python -X utf8 behavior/beh_models/belief_clock2_analysis.py > analysis/belief_clock2.log 2>&1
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
import belief_clock_analysis as A1            # noqa: E402  (layout, common_mask, signatures)
import elife_model_comparison as emc          # noqa: E402
import elife_simulate as es                   # noqa: E402

OUT = PY_ROOT / "analysis" / "belief_clock2"
CACHE = OUT / "cache"
SECOND = [bc.BELIEF, bc.CRITERION]
N_FOLDS, N_STARTS, N_SIM = 5, 6, 2


def job(args):
    animal, sess, folds, lrand = args
    path = CACHE / f"{animal}.pkl"
    if path.exists():
        return pickle.load(open(path, "rb"))
    c, r, tau, st = A1.layout(sess, False)
    h = bc.fit(False, bc.RUN, c, r, st, False, tau, N_STARTS, 0)
    out = {"animal": animal, "H": h, "fit": {}, "cv": [], "nr": [], "ppc": {}}
    for c2 in SECOND:
        out["fit"][c2] = bc.fit(False, bc.RUN, c, r, st, False, tau, N_STARTS, 0,
                                [np.r_[h["params"], 0.0]], clock2=c2)
    for k in range(N_FOLDS):
        tr = [s for s, f in zip(sess, folds) if f != k]
        te = [s for s, f in zip(sess, folds) if f == k]
        if not tr or not te:
            continue
        ctr, rtr, ttr, sttr = A1.layout(tr, True)
        cte, rte, tte, stte = A1.layout(te, True)
        msk = A1.common_mask(cte, stte)
        oh = bc.fit(False, bc.RUN, ctr, rtr, sttr, True, ttr, N_STARTS, 1 + k)
        row = {"fold": k, "n": int(msk.sum()),
               "ll_H": float(np.nansum(bc.trial_loglik(oh["params"], False, bc.RUN, cte, rte, stte,
                                                        True, tte)[msk]))}
        for c2 in SECOND:
            o = bc.fit(False, bc.RUN, ctr, rtr, sttr, True, ttr, N_STARTS, 1 + k,
                       [np.r_[oh["params"], 0.0]], clock2=c2)
            row[f"ll_{c2}"] = float(np.nansum(bc.trial_loglik(o["params"], False, bc.RUN, cte, rte,
                                                               stte, True, tte, c2)[msk]))
        out["cv"].append(row)
    # null: history-only agents refitted with the second clock; recovery of kappa2
    for rep in range(N_SIM):
        sims = bc.simulate_like(h["params"], False, bc.RUN, sess, lrand, seed=5003 * rep + 11)
        cs, rs, ts, sts = A1.layout(sims, True)
        for c2 in SECOND:
            o = bc.fit(False, bc.RUN, cs, rs, sts, True, ts, 4, rep, [np.r_[h["params"], 0.0]], clock2=c2)
            out["nr"].append({"kind": "history_only", "clock2": c2, "rep": rep, "k2_true": 0.0,
                              "k2_fit": o["params"][5]})
    for c2 in SECOND:
        xp = out["fit"][c2]["params"]
        for rep in range(N_SIM):
            sims = bc.simulate_like(xp, False, bc.RUN, sess, lrand, seed=6007 * rep + c2, clock2=c2)
            cs, rs, ts, sts = A1.layout(sims, True)
            o = bc.fit(False, bc.RUN, cs, rs, sts, True, ts, 4, rep, [xp], clock2=c2)
            out["nr"].append({"kind": "recovery", "clock2": c2, "rep": rep, "k2_true": xp[5],
                              "k2_fit": o["params"][5]})
    for key, xp, c2 in [("H", h["params"], -1)] + [(c2, out["fit"][c2]["params"], c2) for c2 in SECOND]:
        w = np.zeros((A1.TAU_MAX + 1, 2))
        for rep in range(3):
            w += A1.signatures(bc.simulate_like(xp, False, bc.RUN, sess, lrand, seed=911 * rep + 3,
                                                clock2=c2))[0]
        out["ppc"][key] = w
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
    c0, r0, t0, s0 = A1.layout(args[0][1][:1], False)
    bc.fit(False, bc.RUN, c0, r0, s0, False, t0, 1, clock2=bc.BELIEF)      # warm numba cache
    with Pool(2) as pool:
        res = pool.map(job, args, chunksize=1)

    fits, cvs, nrs, ppc = [], [], [], []
    for o in res:
        a = o["animal"]
        fits.append({"animal": a, "model": "history (run)", "negloglike": o["H"]["negloglike"],
                     **{f"par_{l}": v for l, v in zip(bc.SYM_LABELS, o["H"]["params"])}})
        for c2, f in o["fit"].items():
            fits.append({"animal": a, "model": f"history + {bc.CLOCK_NAMES[c2]}",
                         "negloglike": f["negloglike"],
                         **{f"par_{l}": v for l, v in zip(bc.SYM2_LABELS, f["params"])}})
        cvs += [{"animal": a, **r} for r in o["cv"]]
        nrs += [{"animal": a, **r, "clock2": bc.CLOCK_NAMES[r["clock2"]]} for r in o["nr"]]
        for key, w in o["ppc"].items():
            name = "history (run)" if key == "H" else f"history + {bc.CLOCK_NAMES[key]}"
            for t in range(1, A1.TAU_MAX + 1):
                ppc.append({"animal": a, "model": name, "tau": t,
                            "p_worse": w[t, 0] / w[t, 1] if w[t, 1] else np.nan})
    fits, cvs, nrs, ppc = map(pd.DataFrame, (fits, cvs, nrs, ppc))
    for nm, df in [("fits", fits), ("cv", cvs), ("null_recovery", nrs), ("ppc", ppc)]:
        df.to_csv(OUT / f"{nm}.csv", index=False)

    pd.set_option("display.width", 220)
    print("\n=== History (run-length) model + anticipation clock, naive cohort (31 mice) ===")
    h = fits[fits.model == "history (run)"].set_index("animal")
    print(f"  history model kappa_run: median {h['par_kappa'].median():+.4f}, < 0 in {(h['par_kappa'] < 0).sum()}/31")
    t = cvs.groupby("animal").sum()
    rows = []
    for c2 in SECOND:
        name = bc.CLOCK_NAMES[c2]
        f = fits[fits.model == f"history + {name}"].set_index("animal")
        k2 = f["par_kappa2"]
        nul = nrs[(nrs.clock2 == name) & (nrs.kind == "history_only")].groupby("animal")["k2_fit"].mean()
        rec = nrs[(nrs.clock2 == name) & (nrs.kind == "recovery")]
        both = pd.concat([k2.rename("k"), nul.rename("n")], axis=1).dropna()
        g = (t[f"ll_{c2}"] - t["ll_H"]) / t["n"] * 1e3
        lr = 2 * (h["negloglike"] - f["negloglike"])
        rows.append({"second clock": name, "kappa2_median": k2.median(), "kappa2_pos": f"{(k2 > 0).sum()}/31",
                     "p_kappa2": lmf.signflip_p(k2.to_numpy()), "null_median": nul.median(),
                     "p_real_vs_null": lmf.signflip_p((both.k - both.n).to_numpy()),
                     "recovery_rho": rec["k2_true"].corr(rec["k2_fit"], method="spearman"),
                     "LR>3.84": int((lr > 3.84).sum()), "cv_gain_vs_H": g.mean(),
                     "cv_better": f"{(g > 0).sum()}/{len(g)}", "cv_p": wilcoxon(g).pvalue,
                     "kappa_run_median": f["par_kappa"].median()})
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    import ck_anticipation_mechanism as ckm
    real = ckm.real_curves()
    real = real[real.tau <= A1.TAU_MAX].groupby("tau")["p_worse"].mean().rename("mice")
    q = ppc.groupby(["model", "tau"])["p_worse"].mean().unstack("tau")
    print("\n  P(worse | tau since criterion), mean over mice:")
    print(pd.concat([real.to_frame().T, q]).loc[:, [1, 3, 5, 8, 10, 12, 15]].round(3).to_string())
    print(f"\nResults in {OUT}")


if __name__ == "__main__":
    main()
