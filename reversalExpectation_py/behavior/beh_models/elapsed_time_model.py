"""
elapsed_time_model.py
=====================
Does elapsed time since criterion influence choices beyond belief and choice
history? Test of an explicit elapsed-time term (Huriye, Dec 2026).

Model (elife_models: belief_CK_tau, belief_CK_tau_bilateral): belief-CK (exact
Bayes, constant hazard, choice kernel) plus a drive away from the last choice
that grows with time since criterion: before trial t, the value of the side
chosen last is lowered by kappa * tau[t]. kappa > 0: the longer since criterion,
the more likely a switch (anticipation not explained by choice / reward
history); kappa = 0: belief-CK exactly; kappa < 0 is allowed (two-sided).
The side-specific version has kappa_left / kappa_right (the side chosen last).

Part A - naive cohort (31 mice, 594 sessions), per animal:
  full fits (concat, as bandit_fittingPerAnimal.m) of belief_CK_exact and
  belief_CK_tau (also started from the belief-CK optimum with kappa = 0);
  5-fold CV by session (folds stratified by animal, as in Phase 2), held-out
  LL per trial on common scored trials, also on L_Random trials only (tau >= 1);
  recovery: simulations of belief_CK_tau with the fitted parameters, refitted;
  null: simulations of belief_CK_exact (no clock) refitted with belief_CK_tau,
  i.e. the kappa that the task criterion alone produces;
  posterior predictive P(choose worse | tau) of both models vs. the mice.
Part B - lesion cohort (17 mice, pre / post): belief_CK_bilateral vs.
  belief_CK_tau_bilateral, full fits, CV, kappa oriented to the lesion
  (contra / lesion side), and the posterior predictive late P(better) change
  in lesion-better and contra-better blocks.

Outputs: analysis/elapsed_time/{naive_fits, naive_cv, naive_recovery,
  naive_ppc, lesion_fits, lesion_cv, lesion_ppc}.csv
Log: analysis/elapsed_time.log
Run from reversalExpectation_py (numba required); resumable (cache/ per job):
    python -X utf8 behavior/beh_models/elapsed_time_model.py > analysis/elapsed_time.log 2>&1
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

import elife_models as em                     # noqa: E402
import elife_simulate as es                   # noqa: E402
import elife_model_comparison as emc          # noqa: E402

OUT = PY_ROOT / "analysis" / "elapsed_time"
CACHE = OUT / "cache"
CK, CKT = "belief_CK_exact", "belief_CK_tau"
CKB, CKTB = "belief_CK_bilateral", "belief_CK_tau_bilateral"
N_FOLDS, N_STARTS, N_REC, N_PPC = 5, 8, 2, 3
TAU_MAX = 15


def common_mask(c, starts):
    m = ~np.isnan(c)
    m &= np.r_[False, ~np.isnan(c[:-1])]
    m[np.asarray(starts)] = False
    return m


def layout(sess, reset):
    parts = [(s["c"], s["r"]) for s in sess]
    c, r, st = em.build_reset(parts) if reset else em.build_concat(parts)
    tau = np.zeros(len(c))
    for s, a in zip(sess, st):
        tau[a:a + len(s["c"])] = s["tau"]
    return c, r, tau, st


def fit_pair(base, rich, c, r, tau, st, reset, seed, base_x=None):
    """Fit the base model and the richer one (also started from the base optimum
    with the new parameters at 0)."""
    ob = em.fit(base, c, r, st, reset, True, n_starts=N_STARTS, seed=seed, tau=tau,
                extra_x0=[base_x] if base_x is not None else None)
    x0 = list(ob["params"]) + [0.0] * (em.MODELS[rich].n_params - em.MODELS[base].n_params)
    orr = em.fit(rich, c, r, st, reset, True, n_starts=N_STARTS, seed=seed, tau=tau, extra_x0=[x0])
    return ob, orr


def cv(base, rich, sess, folds):
    rows = []
    for k in range(N_FOLDS):
        tr = [s for s, f in zip(sess, folds) if f != k]
        te = [s for s, f in zip(sess, folds) if f == k]
        if not tr or not te:
            continue
        ctr, rtr, ttr, sttr = layout(tr, True)
        cte, rte, tte, stte = layout(te, True)
        ob, orr = fit_pair(base, rich, ctr, rtr, ttr, sttr, True, 1 + k)
        msk = common_mask(cte, stte)
        row = {"fold": k, "n": int(msk.sum()), "n_lr": int((msk & (tte >= 1)).sum())}
        for name, o in [(base, ob), (rich, orr)]:
            ll = em.trial_loglik(name, o["params"], cte, rte, stte, True, True, tte)
            row[f"ll_{name}"] = float(np.nansum(ll[msk]))
            row[f"lr_{name}"] = float(np.nansum(ll[msk & (tte >= 1)]))
        rows.append(row)
    return rows


def worse_curve(sims):
    """Counts of worse choices per tau (1..TAU_MAX), complete blocks only."""
    out = np.zeros((TAU_MAX + 1, 2))
    for s in sims:
        better = np.where(s["rule"] == 1, -1.0, 1.0)
        ok = (s["tau"] >= 1) & (s["tau"] <= TAU_MAX) & (s["block_idx"] < s["block_idx"].max()) \
            & ~np.isnan(s["c"])
        t = s["tau"][ok].astype(int)
        np.add.at(out[:, 0], t, (s["c"][ok] != better[ok]).astype(float))
        np.add.at(out[:, 1], t, 1.0)
    return out


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------
def naive_job(args):
    animal, sess, folds, lrand = args
    path = CACHE / f"naive_{animal}.pkl"
    if path.exists():
        return pickle.load(open(path, "rb"))
    c, r, tau, st = layout(sess, False)
    ob, ot = fit_pair(CK, CKT, c, r, tau, st, False, 0)
    out = {"animal": animal,
           "fit": {CK: ob, CKT: ot},
           "cv": cv(CK, CKT, sess, folds), "rec": [], "ppc": {}}
    # recovery (generator: fitted CK_tau) and null (generator: fitted CK, no clock)
    for kind, gen, par in [("recovery", CKT, ot["params"]), ("no_clock", CK, ob["params"])]:
        for rep in range(N_REC):
            sims = es.simulate_like(gen, par, sess, lrand, seed=4241 * rep + (0 if kind == "recovery" else 17))
            cs, rs, ts, sts = layout([{"c": s["c"], "r": s["r"], "tau": s["tau"]} for s in sims], True)
            x0 = list(par) if gen == CKT else list(par) + [0.0]
            o = em.fit(CKT, cs, rs, sts, True, True, n_starts=4, seed=rep, tau=ts, extra_x0=[x0])
            out["rec"].append({"kind": kind, "rep": rep, "kappa_true": par[4] if gen == CKT else 0.0,
                               "kappa_fit": o["params"][4]})
    # posterior predictive curves
    for name, o in [(CK, ob), (CKT, ot)]:
        tot = np.zeros((TAU_MAX + 1, 2))
        for rep in range(N_PPC):
            tot += worse_curve(es.simulate_like(name, o["params"], sess, lrand, seed=911 * rep + 3))
        out["ppc"][name] = tot
    pickle.dump(out, open(path, "wb"))
    print(f"  naive {animal} done", flush=True)
    return out


def lesion_job(args):
    key, info, sess, lrand = args
    path = CACHE / f"lesion_{key[0]}_{key[1]}.pkl"
    if path.exists():
        return pickle.load(open(path, "rb"))
    import lesion_vhr_fits as V
    c, r, tau, st = layout(sess, False)
    ob, ot = fit_pair(CKB, CKTB, c, r, tau, st, False, 0)
    folds = np.empty(len(sess), int)
    idx = np.random.default_rng(0).permutation(len(sess))
    for k, ch in enumerate(np.array_split(idx, N_FOLDS)):
        folds[ch] = k
    out = {"info": info, "fit": {CKB: ob, CKTB: ot}, "cv": cv(CKB, CKTB, sess, folds), "ppc": []}
    for name, o in [(CKB, ob), (CKTB, ot)]:
        for rep in range(N_PPC + 2):
            sims = es.simulate_like(name, o["params"], sess, lrand, seed=7919 * rep + 1)
            sg = pd.concat([V.sim_signature(s, info["lesion_side"]) for s in sims])
            sg = sg.groupby(["btype", "tbin"], observed=True)[["size", "sum"]].sum().reset_index()
            out["ppc"].append(sg.assign(model=name, rep=rep))
    pickle.dump(out, open(path, "wb"))
    print(f"  lesion {key} done", flush=True)
    return out


# ---------------------------------------------------------------------------
def main():
    import lesion_modelfree as lmf
    import lesion_vhr_fits as V
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)

    # ---- naive cohort, Phase 2 selection and folds
    sessions = emc.load_cohort(emc.CSV_PATH)
    folds_all = emc.session_folds([s["animal"] for s in sessions], N_FOLDS, emc.FOLD_SEED)
    by = {}
    for s, f in zip(sessions, folds_all):
        by.setdefault(s["animal"], []).append((s, f))
    lr_df = pd.read_csv(emc.CSV_PATH, usecols=["session_file", "trial_idx", "block_idx",
                                                "block_trial_random_added", "lesioned", "meets_criteria"])
    lr_df = lr_df[lr_df["lesioned"].isna() & (lr_df["meets_criteria"] == True)]  # noqa: E712
    lrand_naive = es.empirical_lrandom(lr_df.sort_values(["session_file", "trial_idx"]))
    naive_args = []
    for a, lst in sorted(by.items()):
        lst.sort(key=lambda sf: sf[0]["date"])
        naive_args.append((a, [s for s, _ in lst], [f for _, f in lst], lrand_naive))
    jobs, lrand_les = V.load_jobs()
    les_args = [(k, info, sess, lrand_les) for k, (info, sess) in sorted(jobs.items())]

    c0, r0, t0, s0 = layout(naive_args[0][1][:1], False)          # warm numba cache
    em.fit(CKTB, c0, r0, s0, False, n_starts=1, tau=t0)
    with Pool(2) as pool:
        naive = pool.map(naive_job, naive_args, chunksize=1)
        lesion = pool.map(lesion_job, les_args, chunksize=1)

    pd.set_option("display.width", 200)
    # ================= naive =================
    fit_rows, cv_rows, rec_rows, ppc_rows = [], [], [], []
    for res in naive:
        a = res["animal"]
        for name, o in res["fit"].items():
            fit_rows.append({"animal": a, "model": name, "negloglike": o["negloglike"],
                             "starts_agree": o["starts_agree"],
                             **{f"par_{l}": v for l, v in zip(em.MODELS[name].labels, o["params"])}})
        cv_rows += [{"animal": a, **r} for r in res["cv"]]
        rec_rows += [{"animal": a, **r, "kind": "no_clock" if r["kind"] == "null" else r["kind"]}
                     for r in res["rec"]]
        for name, tot in res["ppc"].items():
            for t in range(1, TAU_MAX + 1):
                ppc_rows.append({"animal": a, "model": name, "tau": t,
                                 "p_worse": tot[t, 0] / tot[t, 1] if tot[t, 1] else np.nan})
    nf, ncv, nrec, nppc = map(pd.DataFrame, (fit_rows, cv_rows, rec_rows, ppc_rows))
    for nm, df in [("naive_fits", nf), ("naive_cv", ncv), ("naive_recovery", nrec), ("naive_ppc", nppc)]:
        df.to_csv(OUT / f"{nm}.csv", index=False)

    print("\n=== A. Naive cohort (31 mice): belief-CK + elapsed-time drive ===")
    kap = nf[nf["model"] == CKT].set_index("animal")["par_kappa"]
    print(f"  kappa: median {kap.median():+.4f}, mean {kap.mean():+.4f}, >0 in {(kap > 0).sum()}/31, "
          f"at bound {np.isclose(np.abs(kap), 0.5).sum()}, exact sign-flip p = {lmf.signflip_p(kap.to_numpy()):.4f}")
    t = ncv.groupby("animal").sum()
    g = (t[f"ll_{CKT}"] - t[f"ll_{CK}"]) / t["n"] * 1e3
    gl = (t[f"lr_{CKT}"] - t[f"lr_{CK}"]) / t["n_lr"] * 1e3
    from scipy.stats import wilcoxon
    print(f"  held-out LL, CK_tau - CK (1e-3 nats/trial): mean {g.mean():+.3f}, median {g.median():+.3f}, "
          f"better in {(g > 0).sum()}/{len(g)}, Wilcoxon p = {wilcoxon(g).pvalue:.3g}")
    print(f"  same, L_Random trials only: mean {gl.mean():+.3f}, better in {(gl > 0).sum()}/{len(gl)}, "
          f"Wilcoxon p = {wilcoxon(gl).pvalue:.3g}")
    nll = nf.pivot(index="animal", columns="model", values="negloglike")
    lr2 = 2 * (nll[CK] - nll[CKT])
    print(f"  in-sample LR statistic 2*dNLL: median {lr2.median():.2f}, > 3.84 in {(lr2 > 3.84).sum()}/31")
    rc = nrec[nrec["kind"] == "recovery"]
    print(f"  recovery: Spearman(true, fit) = {rc['kappa_true'].corr(rc['kappa_fit'], method='spearman'):.3f}, "
          f"median |error| = {(rc['kappa_fit'] - rc['kappa_true']).abs().median():.4f}")
    nu = nrec[nrec["kind"] == "no_clock"].groupby("animal")["kappa_fit"].mean()
    print(f"  null (no-clock agents refitted): kappa median {nu.median():+.4f}, mean {nu.mean():+.4f}, "
          f"95% range [{nu.quantile(.025):+.4f}, {nu.quantile(.975):+.4f}]")
    both = pd.concat([kap.rename("real"), nu.rename("null")], axis=1).dropna()
    print(f"  real - null kappa per mouse: mean {(both.real - both.null).mean():+.4f}, "
          f"sign-flip p = {lmf.signflip_p((both.real - both.null).to_numpy()):.4f}")
    real = __import__("ck_anticipation_mechanism").real_curves()
    real = real[real["tau"] <= TAU_MAX]
    print("  P(worse | tau), mean over mice:")
    tab = pd.concat([real.groupby("tau")["p_worse"].mean().rename("mice"),
                     nppc[nppc.model == CK].groupby("tau")["p_worse"].mean().rename("belief-CK"),
                     nppc[nppc.model == CKT].groupby("tau")["p_worse"].mean().rename("belief-CK + time")],
                    axis=1)
    print(tab.T.round(3).to_string())

    # ================= lesion =================
    lf, lcv, lppc = [], [], []
    for res in lesion:
        info = res["info"]
        base = {k: info[k] for k in ["animal", "phase", "group", "lesion_side"]}
        for name, o in res["fit"].items():
            lf.append({**base, "model": name, "negloglike": o["negloglike"],
                       **{f"par_{l}": v for l, v in zip(em.MODELS[name].labels, o["params"])}})
        lcv += [{**base, **r} for r in res["cv"]]
        lppc += [d.assign(**base) for d in res["ppc"]]
    lf, lcv, lppc = pd.DataFrame(lf), pd.DataFrame(lcv), pd.concat(lppc)
    for nm, df in [("lesion_fits", lf), ("lesion_cv", lcv), ("lesion_ppc", lppc)]:
        df.to_csv(OUT / f"{nm}.csv", index=False)

    print("\n=== B. Lesion: side-specific belief-CK + elapsed-time drive ===")
    k8 = lf[lf["model"] == CKTB].copy()
    sgn = k8["lesion_side"].map(lmf.SIDE_SIGN)
    k8["kappa_lesion"] = np.where(sgn < 0, k8["par_kappa_left"], k8["par_kappa_right"])
    k8["kappa_contra"] = np.where(sgn < 0, k8["par_kappa_right"], k8["par_kappa_left"])
    k8["kappa_mean"] = 0.5 * (k8["par_kappa_left"] + k8["par_kappa_right"])
    u = k8[k8["group"] == "unilateral"].pivot(index="animal", columns="phase",
                                             values=["kappa_contra", "kappa_lesion", "kappa_mean"])
    for q in ["kappa_contra", "kappa_lesion", "kappa_mean"]:
        d = (u[(q, "post")] - u[(q, "pre")]).to_numpy()
        print(f"  unilateral {q}: pre {u[(q, 'pre')].mean():+.4f}, post {u[(q, 'post')].mean():+.4f}, "
              f"change p = {lmf.signflip_p(d):.4f} ({(d > 0).sum()}/9 up)")
    d = ((u[("kappa_contra", "post")] - u[("kappa_lesion", "post")]) -
         (u[("kappa_contra", "pre")] - u[("kappa_lesion", "pre")])).to_numpy()
    print(f"  change in (contra - lesion): {d.mean():+.4f}, p = {lmf.signflip_p(d):.4f}")
    w = k8.pivot_table(index=["animal", "group"], columns="phase", values="kappa_mean")
    dm = (w["post"] - w["pre"]).reset_index(name="d")
    sal = dm[dm.group == "saline"]["d"].to_numpy()
    for gname in ["unilateral", "bilateral", "saline"]:
        x = dm[dm.group == gname]["d"].to_numpy()
        extra = "" if gname == "saline" else f", vs saline p = {lmf.twogroup_p(x, sal):.3f}"
        print(f"  {gname} mean kappa change {x.mean():+.4f}, p = {lmf.signflip_p(x):.3f}{extra}")
    t = lcv.groupby(["animal", "group", "phase"]).sum()
    g = (t[f"ll_{CKTB}"] - t[f"ll_{CKB}"]) / t["n"] * 1e3
    print(f"  CV gain over side-specific belief-CK (1e-3 nats/trial): mean {g.mean():+.3f}, "
          f"better in {(g > 0).sum()}/{len(g)} animal x phase")
    lc = V.late_change(lppc.rename(columns={}), by=["model"])
    lc = lc[lc["group"] == "unilateral"]
    print("  posterior predictive late P(better) change (real: lesion-better -0.060, contra-better -0.004):")
    print(lc.groupby(["model", "btype"])["late_change"].mean().round(4).to_string())
    print(f"\nResults in {OUT}")


if __name__ == "__main__":
    main()
