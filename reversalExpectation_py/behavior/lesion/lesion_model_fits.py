"""
lesion_model_fits.py
====================
Step 2 of the lesion re-analysis: model-based comparison of pre- vs.
post-lesion behaviour (Figure 4 of Murphy et al. 2024, redone), with the
ANIMAL as the statistical unit.

The eLife Figure 4 fitted a 6-parameter belief-with-choice-kernel model with
side-specific hazard and choice-kernel learning rate (funbelief_CK_bilateral.m:
H_left, H_right, alpha_ck_left, alpha_ck_right, beta, beta_ck) to the 9
unilateral mice, pre and post lesion, and reported (i) a higher hazard for the
side contralateral to the lesion, (ii) higher choice-kernel learning rates on
both sides, (iii) a higher inverse-temperature ratio beta / (beta + beta_ck).
Problems addressed here:
  - the per-session panels treated sessions as independent replicates
    (rank-sum tests over ~140 sessions): here every test uses one value per
    animal (exact permutation tests, as in step 1);
  - no comparison with the saline (sham) group: here every side-agnostic
    change is also tested against the saline change;
  - lateralisation was assumed, never tested: here the 6-parameter model is
    compared with the symmetric 4-parameter belief_CK on held-out sessions;
  - identifiability of side-specific H vs. alpha_ck was never checked: here
    the fitted parameters are re-simulated on the exact task and refitted
    (recovery), and symmetric agents are refitted with the 6-parameter model
    to measure how much H / alpha_ck asymmetry appears from noise alone.

Parts
  A  Full fits, per animal x phase (pre / post), sessions concatenated as in
     bandit_fittingPerAnimal.m ("concat" scheme): belief_CK_exact (4 p) and
     belief_CK_bilateral (6 p; also started from the 4 p optimum, which it
     nests with H_left = H_right, alpha_left = alpha_right).
  B  5-fold CV by session ("reset" scheme), 6 p vs. 4 p, common scored trials.
  C  Recovery: N_REP simulations per animal x phase with the fitted 6 p
     parameters (same session lengths and miss pattern, empirical L_Random of
     the lesion cohort), refitted with the 6 p model; plus a symmetric null:
     simulations from the fitted 4 p parameters, refitted with the 6 p model.
  D  Tests (animal = unit). Unilateral sides are oriented to the lesion
     (lesion side = ipsilateral; contra = the other side), exactly like
     flipLesionSideFittingParameters.m. Saline animals have no recorded side,
     so only side-agnostic quantities are compared with saline.
  E  Comparison with the original MATLAB fits (sim/mat_models*/belief_CK_bilateral.mat;
     those used a different session set, so only agreement is reported).

Sessions: meets_criteria (>= 4 switches) and >= MIN_TRIALS responded trials,
in date order.

Outputs (analysis/lesion/):
  step2_fits.csv, step2_params.csv, step2_cv.csv, step2_recovery.csv,
  step2_tests.csv, step2_matlab_comparison.csv
Log: analysis/lesion_step02.log

Run from reversalExpectation_py (revExp env, numba required):
    python -X utf8 behavior/lesion/lesion_model_fits.py > analysis/lesion_step02.log 2>&1
Options: --n-jobs 2 --n-rep 3 --n-starts 10 --skip-recovery
Resumable: finished animal x phase jobs are cached in analysis/lesion/step2_cache/.
"""

from __future__ import annotations

import argparse
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PY_ROOT = HERE.parents[1]
sys.path.insert(0, str(PY_ROOT / "behavior" / "beh_models"))
sys.path.insert(0, str(HERE))

import elife_models as em                     # noqa: E402
import elife_simulate as es                   # noqa: E402
import lesion_modelfree as lmf                # noqa: E402  (load, signflip_p, twogroup_p)

CSV_PATH = PY_ROOT / "analysis" / "bandit_R71_lesion.csv"
OUT_DIR = PY_ROOT / "analysis" / "lesion"
CACHE_DIR = OUT_DIR / "step2_cache"
MAT_PRE = PY_ROOT.parent / "sim" / "mat_models" / "belief_CK_bilateral.mat"
MAT_POST = PY_ROOT.parent / "sim" / "mat_models_lesion" / "belief_CK_bilateral.mat"

M4, M6 = "belief_CK_exact", "belief_CK_bilateral"
N_FOLDS, FOLD_SEED, MIN_TRIALS = 5, 0, 20
SIDE_SIGN = lmf.SIDE_SIGN                      # 1 (left lesion) -> -1, 2 (right) -> +1


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_sessions() -> tuple[dict, np.ndarray]:
    """Sessions per (animal, phase) in date order, plus the empirical L_Random
    distribution of the lesion cohort (complete blocks of kept sessions)."""
    df = lmf.load(all_sessions=False)                  # adds group, phase_ls, keep
    dates = pd.read_csv(CSV_PATH, usecols=["session_file", "date_number"]).drop_duplicates()
    df = df.merge(dates, on="session_file", how="left")
    df = df[df["keep"]]
    lrand = es.empirical_lrandom(df.sort_values(["session_file", "trial_idx"]))
    jobs = {}
    for (animal, phase), d_ap in df.groupby(["animal", "phase_ls"]):
        sess = []
        for ses, d in d_ap.groupby("session_file"):
            d = d.sort_values("trial_idx")
            if d["choice"].notna().sum() < MIN_TRIALS:
                continue
            sess.append({"session": ses, "date": float(d["date_number"].iloc[0]),
                         "c": d["choice"].to_numpy(float), "r": d["rewarded"].to_numpy(float)})
        sess.sort(key=lambda s: s["date"])
        info = {"animal": str(animal), "phase": phase, "group": d_ap["group"].iloc[0],
                "lesion_side": float(d_ap["lesion_side"].iloc[0])}
        jobs[(str(animal), phase)] = (info, sess)
    return jobs, lrand


def layout(sess, reset):
    parts = [(s["c"], s["r"]) for s in sess]
    return em.build_reset(parts) if reset else em.build_concat(parts)


def common_mask(c, starts):
    """Responded, not first of session, previous trial responded (as in Phase 2)."""
    m = ~np.isnan(c)
    m &= np.r_[False, ~np.isnan(c[:-1])]
    m[np.asarray(starts)] = False
    return m


def nest_6_from_4(p4):
    """6 p parameter vector equivalent to a 4 p belief_CK fit."""
    H, beta, a_ck, b_ck = p4
    return [H, H, a_ck, a_ck, beta, b_ck]


def session_folds(n, seed):
    idx = np.random.default_rng(seed).permutation(n)
    f = np.empty(n, int)
    for k, chunk in enumerate(np.array_split(idx, N_FOLDS)):
        f[chunk] = k
    return f


# ---------------------------------------------------------------------------
# One animal x phase: parts A, B, C
# ---------------------------------------------------------------------------
def run_job(args):
    key, info, sess, lrand, n_starts, n_rep, do_recovery = args
    cache = CACHE_DIR / f"{key[0]}_{key[1]}.pkl"
    if cache.exists():
        with open(cache, "rb") as fh:
            return pickle.load(fh)
    out = {"info": {**info, "n_sessions": len(sess),
                    "n_responded": int(sum(np.sum(~np.isnan(s["c"])) for s in sess))}}

    # ---- A: full fits (concat, as bandit_fittingPerAnimal.m)
    c, r, st = layout(sess, reset=False)
    f4 = em.fit(M4, c, r, st, False, literal=True, n_starts=n_starts, seed=0)
    f6 = em.fit(M6, c, r, st, False, literal=True, n_starts=n_starts, seed=0,
                extra_x0=[nest_6_from_4(f4["params"])])
    out["fit"] = {M4: f4, M6: f6}

    # ---- B: CV by session (reset), 6 p vs 4 p on common trials
    folds = session_folds(len(sess), FOLD_SEED)
    cv = []
    for k in range(N_FOLDS):
        tr = [s for s, f in zip(sess, folds) if f != k]
        te = [s for s, f in zip(sess, folds) if f == k]
        if not tr or not te:
            continue
        c_tr, r_tr, st_tr = layout(tr, reset=True)
        c_te, r_te, st_te = layout(te, reset=True)
        msk = common_mask(c_te, st_te)
        o4 = em.fit(M4, c_tr, r_tr, st_tr, True, literal=True, n_starts=n_starts, seed=1 + k)
        o6 = em.fit(M6, c_tr, r_tr, st_tr, True, literal=True, n_starts=n_starts, seed=1 + k,
                    extra_x0=[nest_6_from_4(o4["params"])])
        row = {"fold": k, "n_trials": int(msk.sum())}
        for name, o in [(M4, o4), (M6, o6)]:
            ll = em.trial_loglik(name, o["params"], c_te, r_te, st_te, True, True)
            row[f"ll_{name}"] = float(np.nansum(np.where(msk, ll, np.nan)))
        cv.append(row)
    out["cv"] = cv

    # ---- C: recovery (6 p generator) and symmetric null (4 p generator), both refitted with 6 p
    rec = []
    if do_recovery:
        gens = [("recovery", M6, f6["params"]), ("symmetric_null", M4, f4["params"])]
        for kind, gen_model, gen_par in gens:
            for rep in range(n_rep):
                seed = 1000 * rep + (0 if kind == "recovery" else 500)
                sim = es.simulate_like(gen_model, gen_par, sess, lrand, seed=seed)
                cs, rs, sts = em.build_reset([(s["c"], s["r"]) for s in sim])
                x0 = [gen_par] if gen_model == M6 else [nest_6_from_4(gen_par)]
                o = em.fit(M6, cs, rs, sts, True, literal=True, n_starts=max(3, n_starts // 2),
                           seed=rep, extra_x0=x0)
                rec.append({"kind": kind, "rep": rep,
                            "true": np.asarray(gen_par if gen_model == M6
                                               else nest_6_from_4(gen_par), float),
                            "recovered": o["params"]})
    out["recovery"] = rec

    with open(cache, "wb") as fh:
        pickle.dump(out, fh)
    print(f"  done {key}  ({len(sess)} sessions)", flush=True)
    return out


# ---------------------------------------------------------------------------
# Orientation and derived quantities
# ---------------------------------------------------------------------------
def orient(p6, lesion_side):
    """Return derived parameters from a 6 p vector [H_L, H_R, aL, aR, beta, beta_ck].
    Unilateral: H / alpha_ck for the lesion (ipsilateral) and contra side."""
    HL, HR, aL, aR, beta, bck = p6
    d = {"H_left": HL, "H_right": HR, "aK_left": aL, "aK_right": aR,
         "beta": beta, "beta_ck": bck, "beta_sum": beta + bck,
         "beta_ratio": beta / (beta + bck) if beta + bck > 0 else np.nan,
         "H_mean": 0.5 * (HL + HR), "aK_mean": 0.5 * (aL + aR),
         "H_abs_asym": abs(HL - HR), "aK_abs_asym": abs(aL - aR)}
    sgn = SIDE_SIGN.get(lesion_side)
    if sgn is not None:                     # -1: left lesion, +1: right lesion
        les_left = sgn < 0
        d["H_lesion"], d["H_contra"] = (HL, HR) if les_left else (HR, HL)
        d["aK_lesion"], d["aK_contra"] = (aL, aR) if les_left else (aR, aL)
        d["H_contra_minus_lesion"] = d["H_contra"] - d["H_lesion"]
        d["aK_contra_minus_lesion"] = d["aK_contra"] - d["aK_lesion"]
    return d


# ---------------------------------------------------------------------------
# Part D: tests
# ---------------------------------------------------------------------------
SIDE_AGNOSTIC = ["H_mean", "aK_mean", "beta", "beta_ck", "beta_sum", "beta_ratio",
                 "H_abs_asym", "aK_abs_asym", "cv_gain_6p"]
ORIENTED = ["H_contra", "H_lesion", "aK_contra", "aK_lesion",
            "H_contra_minus_lesion", "aK_contra_minus_lesion"]


def tests(params: pd.DataFrame) -> pd.DataFrame:
    wide = params.pivot_table(index=["animal", "group"], columns="phase",
                              values=SIDE_AGNOSTIC + ORIENTED, aggfunc="first")
    rows = []
    sal = None
    for metric in SIDE_AGNOSTIC + ORIENTED:
        delta = (wide[(metric, "post")] - wide[(metric, "pre")]).rename("delta")
        delta = delta.reset_index()
        if metric in SIDE_AGNOSTIC:
            sal = delta.loc[delta["group"] == "saline", "delta"].to_numpy()
        groups = ["unilateral", "bilateral", "saline"] if metric in SIDE_AGNOSTIC else ["unilateral"]
        for g in groups:
            x = delta.loc[delta["group"] == g, "delta"].to_numpy()
            pre = wide.xs(g, level="group")[(metric, "pre")].to_numpy()
            post = wide.xs(g, level="group")[(metric, "post")].to_numpy()
            row = {"metric": metric, "group": g, "n_animals": int(np.isfinite(x).sum()),
                   "pre_mean": np.nanmean(pre), "post_mean": np.nanmean(post),
                   "delta_mean": np.nanmean(x), "n_delta_pos": int(np.sum(x > 0)),
                   "p_within": lmf.signflip_p(x)}
            if metric in SIDE_AGNOSTIC and g != "saline":
                row["delta_minus_saline"] = np.nanmean(x) - np.nanmean(sal)
                row["p_vs_saline"] = lmf.twogroup_p(x, sal)
            rows.append(row)
    # Post-lesion contra vs lesion side (the paper's second hazard test), per animal
    for metric in ["H_contra_minus_lesion", "aK_contra_minus_lesion"]:
        for phase in ["pre", "post"]:
            x = wide.xs("unilateral", level="group")[(metric, phase)].to_numpy()
            rows.append({"metric": f"{metric} [{phase}]", "group": "unilateral",
                         "n_animals": int(np.isfinite(x).sum()), "delta_mean": np.nanmean(x),
                         "n_delta_pos": int(np.sum(x > 0)), "p_within": lmf.signflip_p(x)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Part E: MATLAB comparison
# ---------------------------------------------------------------------------
def matlab_comparison(fits6: pd.DataFrame) -> pd.DataFrame:
    import scipy.io as sio
    rows = []
    for phase, path in [("pre", MAT_PRE), ("post", MAT_POST)]:
        if not path.exists():
            continue
        m = sio.loadmat(path)
        animals = [str(a.ravel()[0]) for a in m["animal"].ravel()]
        pars = [np.asarray(p, float).ravel() for p in m["fitpar"].ravel()]
        for a, p in zip(animals, pars):
            sel = fits6[(fits6["animal"] == a) & (fits6["phase"] == phase)]
            if sel.empty:
                continue
            ours = sel.iloc[0][[f"par_{l}" for l in em.MODELS[M6].labels]].to_numpy(float)
            for lab, vm, vp in zip(em.MODELS[M6].labels, p, ours):
                rows.append({"phase": phase, "animal": a, "param": lab,
                             "matlab": vm, "python": vp})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--n-starts", type=int, default=10)
    ap.add_argument("--n-rep", type=int, default=3)
    ap.add_argument("--skip-recovery", action="store_true")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    jobs, lrand = load_sessions()
    print(f"{len(jobs)} animal x phase jobs, {len(lrand)} empirical L_Random values", flush=True)
    todo = [(k, info, sess, lrand, args.n_starts, args.n_rep, not args.skip_recovery)
            for k, (info, sess) in sorted(jobs.items())]
    # Warm up the numba cache in the parent before forking
    em.fit(M6, *layout(todo[0][2][:1], False), False, n_starts=1)
    with Pool(args.n_jobs) as pool:
        results = pool.map(run_job, todo, chunksize=1)

    # ---- collect
    fit_rows, par_rows, cv_rows, rec_rows = [], [], [], []
    for res in results:
        info = res["info"]
        base = {k: info[k] for k in ["animal", "phase", "group", "lesion_side"]}
        for name, o in res["fit"].items():
            m = em.MODELS[name]
            fit_rows.append({**base, "model": name, "n_sessions": info["n_sessions"],
                             "n_responded": info["n_responded"], "negloglike": o["negloglike"],
                             "bic": o["bic"], "starts_agree": o["starts_agree"],
                             "n_starts": o["n_starts"],
                             **{f"par_{l}": v for l, v in zip(m.labels, o["params"])}})
        cv = pd.DataFrame(res["cv"])
        for _, rw in cv.iterrows():
            cv_rows.append({**base, **rw.to_dict()})
        n_cv = cv["n_trials"].sum()
        gain = (cv[f"ll_{M6}"].sum() - cv[f"ll_{M4}"].sum()) / n_cv if n_cv else np.nan
        par_rows.append({**base, "n_sessions": info["n_sessions"],
                         **orient(res["fit"][M6]["params"], info["lesion_side"]),
                         "cv_gain_6p": gain,
                         "bic_6p_minus_4p": res["fit"][M6]["bic"] - res["fit"][M4]["bic"]})
        for rr in res["recovery"]:
            t = orient(rr["true"], info["lesion_side"])
            rcv = orient(rr["recovered"], info["lesion_side"])
            for k in t:
                rec_rows.append({**base, "kind": rr["kind"], "rep": rr["rep"], "quantity": k,
                                 "true": t[k], "recovered": rcv[k]})

    fits = pd.DataFrame(fit_rows)
    params = pd.DataFrame(par_rows)
    cvdf = pd.DataFrame(cv_rows)
    rec = pd.DataFrame(rec_rows)
    tst = tests(params)
    fits.to_csv(OUT_DIR / "step2_fits.csv", index=False)
    params.to_csv(OUT_DIR / "step2_params.csv", index=False)
    cvdf.to_csv(OUT_DIR / "step2_cv.csv", index=False)
    rec.to_csv(OUT_DIR / "step2_recovery.csv", index=False)
    tst.to_csv(OUT_DIR / "step2_tests.csv", index=False)
    mc = matlab_comparison(fits[fits["model"] == M6])
    mc.to_csv(OUT_DIR / "step2_matlab_comparison.csv", index=False)

    # ---- report
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print("\n=== Sessions per animal x phase ===")
    print(params.pivot_table(index=["group", "animal"], columns="phase", values="n_sessions").to_string())
    print("\n=== Fit quality: restarts reaching the best optimum (6 p) ===")
    f6 = fits[fits["model"] == M6]
    print(f"  median {f6['starts_agree'].median():.0f}/{f6['n_starts'].iloc[0]}, "
          f"min {f6['starts_agree'].min()}")
    print("\n=== Lateralisation: CV gain of 6 p over 4 p (nats / trial) and BIC(6p) - BIC(4p) ===")
    print(params.groupby(["group", "phase"])[["cv_gain_6p", "bic_6p_minus_4p"]]
          .agg(["mean", "median", lambda s: int((s > 0).sum())]).round(5).to_string())
    print("\n=== Step 2 tests (animal = unit; exact permutation) ===")
    print(tst.round(4).to_string(index=False))
    if not rec.empty:
        print("\n=== Recovery (6 p generator -> 6 p fit): Spearman true vs recovered ===")
        r6 = rec[rec["kind"] == "recovery"]
        sp = r6.groupby("quantity").apply(
            lambda d: pd.Series({"spearman": d["true"].corr(d["recovered"], method="spearman"),
                                 "median_abs_err": (d["recovered"] - d["true"]).abs().median()}))
        print(sp.round(3).to_string())
        print("\n=== Symmetric null (4 p generator -> 6 p fit): spurious asymmetry ===")
        nul = rec[(rec["kind"] == "symmetric_null") &
                  rec["quantity"].isin(["H_abs_asym", "aK_abs_asym",
                                        "H_contra_minus_lesion", "aK_contra_minus_lesion"])]
        print(nul.groupby(["quantity", "phase"])["recovered"]
              .describe(percentiles=[0.5, 0.95]).round(3).to_string())
        real = params[["animal", "phase", "H_abs_asym", "aK_abs_asym"]]
        print("  real |H_L - H_R| median by phase:",
              real.groupby("phase")["H_abs_asym"].median().round(3).to_dict())
    if not mc.empty:
        print("\n=== Agreement with the original MATLAB fits (different session sets) ===")
        print(mc.groupby(["phase", "param"]).apply(
            lambda d: pd.Series({"n": len(d), "spearman": d["matlab"].corr(d["python"], method="spearman"),
                                 "median_matlab": d["matlab"].median(),
                                 "median_python": d["python"].median()})).round(3).to_string())
    print(f"\nResults in {OUT_DIR}")


if __name__ == "__main__":
    main()
