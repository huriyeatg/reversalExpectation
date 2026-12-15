"""
lesion_vhr_fits.py
==================
Step 3 of the lesion re-analysis: can a model with a time-varying (anticipatory)
hazard capture the lesion effect seen in the raw choice data?

Target effect (model-free, unilateral mice, animal = unit): in blocks whose
better side is the LESIONED side, P(choose better) late in the L_Random phase
drops after the lesion (tau 10-14: -0.04, p = 0.04; tau >= 15: -0.08, p = 0.05),
while blocks whose better side is contralateral do not change.

Models (exact Bayes update; per animal x phase, sessions concatenated as in
bandit_fittingPerAnimal.m; tau = trials since criterion):
  belief_exact            H, beta                                    (2)
  belief_CK_exact         H, beta, alpha_K, beta_K                   (4)
  belief_CK_bilateral     H_L, H_R, alpha_K L/R, beta, beta_K        (6)  eLife Fig 4
  belief_vhr              a, b, beta                                 (3)
  belief_vhr_bilateral    a_L, a_R, b_L, b_R, beta                   (5)
  belief_CK_vhr           a, b, beta, alpha_K, beta_K                (5)
  belief_CK_vhr_bilateral a_L, a_R, b_L, b_R, alpha_K L/R, beta, beta_K (8)
H(tau) = sigmoid(a + b * tau); the hazard applied after a left / right choice
uses that side's a and b. b is bounded at >= 0 (b = 0: constant hazard), as in
the Phase 2 comparison. Richer models are also started from the optimum of the
model they nest, so the optimiser can never make them fit worse.

Parts
  A  raw signature: P(better | tau bin, block type) per animal x phase
     (tau >= 1 and < L_Random, complete blocks; block type = better side is the
     lesioned / contra side for unilateral mice; pooled for the others).
  B  full fits + 5-fold CV by session (reset scheme, common scored trials).
  C  posterior predictive: N_SIM simulated datasets per animal x phase x model
     (exact task, same session lengths and misses, empirical L_Random), same
     signature as A -> does the model reproduce the post - pre change?
  D  tests (animal = unit, exact sign-flip / permutation): oriented parameters
     for unilateral mice (lesion / contra side), side-agnostic ones vs saline.

Outputs (analysis/lesion/): step3_raw_signature.csv, step3_fits.csv,
  step3_params.csv, step3_cv.csv, step3_ppc_signature.csv, step3_tests.csv
Log: analysis/lesion_step03.log

Run from reversalExpectation_py (numba required). Resumable: one cache file per
animal x phase in analysis/lesion/step3_cache/.
    python -X utf8 behavior/lesion/lesion_vhr_fits.py > analysis/lesion_step03.log 2>&1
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
import lesion_modelfree as lmf                # noqa: E402

OUT_DIR = PY_ROOT / "analysis" / "lesion"
CACHE_DIR = OUT_DIR / "step3_cache"
CSV_PATH = PY_ROOT / "analysis" / "bandit_R71_lesion.csv"

MODELS = ["belief_exact", "belief_CK_exact", "belief_CK_bilateral", "belief_vhr",
          "belief_vhr_bilateral", "belief_CK_vhr", "belief_CK_vhr_bilateral"]
N_FOLDS, MIN_TRIALS = 5, 20
TAU_BINS = [0, 4, 9, 14, 1000]                 # (0,4] (4,9] (9,14] (14,inf)
TAU_LABELS = ["1-4", "5-9", "10-14", "15+"]
LATE = ["10-14", "15+"]


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def session_tau(d: pd.DataFrame) -> np.ndarray:
    """Trials since criterion (as belief_vhr.prepare_vhr): 0 in the criterion
    phase and on the first L_Random trial, 1, 2, ... afterwards."""
    t_block = d.groupby("block_idx", sort=False).cumcount().to_numpy(float)
    ttc = d["block_trial_to_crit"].to_numpy(float)
    return np.clip(np.where(np.isnan(ttc), 0.0, t_block - ttc), 0.0, None)


def load_jobs():
    df = lmf.load(all_sessions=False)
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
            # L_Random window for the raw signature: tau >= 1, tau < L_Random, complete block
            pos = d.groupby("block_idx").cumcount().to_numpy(float)
            tau_lr = pos - d["block_trial_to_crit"].to_numpy(float)
            lr_ok = ((tau_lr >= 1) & (tau_lr < d["block_trial_random_added"].to_numpy(float))
                     & (d["block_idx"].to_numpy() < d["block_idx"].max()))
            sess.append({"session": ses, "date": float(d["date_number"].iloc[0]),
                         "c": d["choice"].to_numpy(float), "r": d["rewarded"].to_numpy(float),
                         "tau": session_tau(d), "better": d["hr_side"].to_numpy(float),
                         "tau_lr": tau_lr, "lr_ok": lr_ok})
        sess.sort(key=lambda s: s["date"])
        info = {"animal": str(animal), "phase": phase, "group": d_ap["group"].iloc[0],
                "lesion_side": float(d_ap["lesion_side"].iloc[0])}
        jobs[(str(animal), phase)] = (info, sess)
    return jobs, lrand


def layout(sess, reset):
    parts = [(s["c"], s["r"]) for s in sess]
    c, r, starts = em.build_reset(parts) if reset else em.build_concat(parts)
    tau = np.zeros(len(c))
    for s, st in zip(sess, starts):
        tau[st:st + len(s["c"])] = s["tau"]
    return c, r, tau, starts


def common_mask(c, starts):
    m = ~np.isnan(c)
    m &= np.r_[False, ~np.isnan(c[:-1])]
    m[np.asarray(starts)] = False
    return m


# ---------------------------------------------------------------------------
# Signature: P(better | tau bin, block type)
# ---------------------------------------------------------------------------
def signature(c, better, tau_lr, lr_ok, lesion_side):
    """Rows of (btype, tbin, n, n_better) for one session."""
    ok = lr_ok & ~np.isnan(c)
    sgn = lmf.SIDE_SIGN.get(lesion_side)
    if sgn is None:
        btype = np.full(len(c), "pooled", dtype=object)
    else:
        btype = np.where(better == sgn, "lesion-better", "contra-better")
    tb = pd.cut(tau_lr, TAU_BINS, labels=TAU_LABELS)
    d = pd.DataFrame({"btype": btype[ok], "tbin": tb[ok], "b": (c[ok] == better[ok])})
    return d.groupby(["btype", "tbin"], observed=True)["b"].agg(["size", "sum"]).reset_index()


def sim_signature(sim, lesion_side):
    """Same signature for a simulated session (rule 1: left better, 2: right better)."""
    better = np.where(sim["rule"] == 1, -1.0, 1.0)
    blk = sim["block_idx"]
    lr_ok = (sim["tau"] >= 1) & (blk < blk.max())
    return signature(sim["c"], better, sim["tau"], lr_ok, lesion_side)


# ---------------------------------------------------------------------------
# Nested starting points
# ---------------------------------------------------------------------------
def nested_starts(name, best):
    """Starting points built from the optima of the models `name` nests."""
    x = []
    g = best.get
    if name == "belief_CK_bilateral" and g("belief_CK_exact") is not None:
        H, beta, ak, bk = g("belief_CK_exact")
        x.append([H, H, ak, ak, beta, bk])
    if name == "belief_vhr" and g("belief_exact") is not None:
        H, beta = g("belief_exact")
        x.append([logit(H), 0.0, beta])
    if name == "belief_CK_vhr" and g("belief_CK_exact") is not None:
        H, beta, ak, bk = g("belief_CK_exact")
        x.append([logit(H), 0.0, beta, ak, bk])
    if name == "belief_vhr_bilateral" and g("belief_vhr") is not None:
        a, b, beta = g("belief_vhr")
        x.append([a, a, b, b, beta])
    if name == "belief_CK_vhr_bilateral":
        if g("belief_CK_vhr") is not None:
            a, b, beta, ak, bk = g("belief_CK_vhr")
            x.append([a, a, b, b, ak, ak, beta, bk])
        if g("belief_CK_bilateral") is not None:
            HL, HR, akL, akR, beta, bk = g("belief_CK_bilateral")
            x.append([logit(HL), logit(HR), 0.0, 0.0, akL, akR, beta, bk])
    return x or None


# ---------------------------------------------------------------------------
# One animal x phase
# ---------------------------------------------------------------------------
def run_job(args):
    key, info, sess, lrand, n_starts, n_sim = args
    cache = CACHE_DIR / f"{key[0]}_{key[1]}.pkl"
    if cache.exists():
        with open(cache, "rb") as fh:
            return pickle.load(fh)
    out = {"info": {**info, "n_sessions": len(sess)}}

    # ---- raw signature
    raw = pd.concat([signature(s["c"], s["better"], s["tau_lr"], s["lr_ok"],
                               info["lesion_side"]) for s in sess])
    out["raw"] = raw.groupby(["btype", "tbin"], observed=True)[["size", "sum"]].sum().reset_index()

    # ---- full fits (concat)
    c, r, tau, st = layout(sess, reset=False)
    best, fits = {}, {}
    for name in MODELS:
        o = em.fit(name, c, r, st, False, literal=True, n_starts=n_starts, seed=0, tau=tau,
                   extra_x0=nested_starts(name, best))
        best[name] = o["params"]
        fits[name] = {k: o[k] for k in ["params", "negloglike", "bic", "n_scored",
                                        "starts_agree", "n_starts"]}
    out["fit"] = fits

    # ---- CV by session (reset), common scored trials
    folds = np.empty(len(sess), int)
    idx = np.random.default_rng(0).permutation(len(sess))
    for k, chunk in enumerate(np.array_split(idx, N_FOLDS)):
        folds[chunk] = k
    cv = []
    for k in range(N_FOLDS):
        tr = [s for s, f in zip(sess, folds) if f != k]
        te = [s for s, f in zip(sess, folds) if f == k]
        if not tr or not te:
            continue
        c_tr, r_tr, tau_tr, st_tr = layout(tr, True)
        c_te, r_te, tau_te, st_te = layout(te, True)
        msk = common_mask(c_te, st_te)
        row = {"fold": k, "n_trials": int(msk.sum())}
        bf = {}
        for name in MODELS:
            o = em.fit(name, c_tr, r_tr, st_tr, True, literal=True,
                       n_starts=max(4, n_starts // 2), seed=1 + k, tau=tau_tr,
                       extra_x0=nested_starts(name, bf))
            bf[name] = o["params"]
            ll = em.trial_loglik(name, o["params"], c_te, r_te, st_te, True, True, tau_te)
            row[f"ll_{name}"] = float(np.nansum(np.where(msk, ll, np.nan)))
        cv.append(row)
    out["cv"] = cv

    # ---- posterior predictive signature
    ppc = []
    for name in MODELS:
        for rep in range(n_sim):
            sims = es.simulate_like(name, best[name], sess, lrand, seed=7919 * rep + 1)
            sg = pd.concat([sim_signature(s, info["lesion_side"]) for s in sims])
            sg = sg.groupby(["btype", "tbin"], observed=True)[["size", "sum"]].sum().reset_index()
            sg["model"], sg["rep"] = name, rep
            ppc.append(sg)
    out["ppc"] = pd.concat(ppc)

    with open(cache, "wb") as fh:
        pickle.dump(out, fh)
    print(f"  done {key} ({len(sess)} sessions)", flush=True)
    return out


# ---------------------------------------------------------------------------
# Derived parameters
# ---------------------------------------------------------------------------
def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def derived(name, p, lesion_side):
    """Readable / oriented quantities. H0 = hazard at tau = 0, H10 = at tau = 10."""
    lab = em.MODELS[name].labels
    d = dict(zip(lab, p))
    if "a_left" in d:                                   # side-specific VHR
        for s in ["left", "right"]:
            d[f"H0_{s}"] = sig(d[f"a_{s}"])
            d[f"H10_{s}"] = sig(d[f"a_{s}"] + 10 * d[f"b_{s}"])
        d["b_mean"] = 0.5 * (d["b_left"] + d["b_right"])
        d["a_mean"] = 0.5 * (d["a_left"] + d["a_right"])
        sgn = lmf.SIDE_SIGN.get(lesion_side)
        if sgn is not None:
            les, con = ("left", "right") if sgn < 0 else ("right", "left")
            for q in ["a", "b", "H0", "H10", "alpha_ck"]:
                if f"{q}_{les}" in d:
                    d[f"{q}_lesion"], d[f"{q}_contra"] = d[f"{q}_{les}"], d[f"{q}_{con}"]
            d["b_contra_minus_lesion"] = d["b_contra"] - d["b_lesion"]
    elif "a" in d:                                      # symmetric VHR
        d["H0"], d["H10"] = sig(d["a"]), sig(d["a"] + 10 * d["b"])
    return d


# ---------------------------------------------------------------------------
# Tests (animal = unit)
# ---------------------------------------------------------------------------
def param_tests(params: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, pm in params.groupby("model"):
        cols = [c for c in pm.columns if c not in ("model", "animal", "group", "phase",
                                                    "lesion_side", "n_sessions")
                and pm[c].notna().any()]
        wide = pm.pivot_table(index=["animal", "group"], columns="phase", values=cols)
        for q in cols:
            if (q, "post") not in wide or (q, "pre") not in wide:
                continue
            delta = (wide[(q, "post")] - wide[(q, "pre")]).reset_index(name="d")
            oriented = q.endswith(("_lesion", "_contra", "_contra_minus_lesion"))
            groups = ["unilateral"] if oriented else ["unilateral", "bilateral", "saline"]
            sal = delta.loc[delta["group"] == "saline", "d"].to_numpy()
            for g in groups:
                x = delta.loc[delta["group"] == g, "d"].to_numpy()
                row = {"model": name, "param": q, "group": g, "n": int(np.isfinite(x).sum()),
                       "pre_mean": wide.xs(g, level="group")[(q, "pre")].mean(),
                       "post_mean": wide.xs(g, level="group")[(q, "post")].mean(),
                       "delta_mean": np.nanmean(x), "n_pos": int(np.sum(x > 0)),
                       "p_within": lmf.signflip_p(x)}
                if not oriented and g != "saline":
                    row["p_vs_saline"] = lmf.twogroup_p(x, sal)
                rows.append(row)
        # post-lesion contra vs lesion side (unilateral)
        for q in ["b", "a", "H10"]:
            if (f"{q}_contra", "post") in wide:
                u = wide.xs("unilateral", level="group")
                for ph in ["pre", "post"]:
                    x = (u[(f"{q}_contra", ph)] - u[(f"{q}_lesion", ph)]).to_numpy()
                    rows.append({"model": name, "param": f"{q}: contra - lesion [{ph}]",
                                 "group": "unilateral", "n": len(x), "delta_mean": x.mean(),
                                 "n_pos": int((x > 0).sum()), "p_within": lmf.signflip_p(x)})
    return pd.DataFrame(rows)


def late_change(sig_df: pd.DataFrame, by=()):
    """Per animal: post - pre change in late P(better) (mean of the LATE bins), per block type."""
    s = sig_df[sig_df["tbin"].isin(LATE)]
    g = s.groupby(list(by) + ["animal", "group", "phase", "btype"])[["size", "sum"]].sum()
    g["p"] = g["sum"] / g["size"]
    w = g["p"].unstack("phase")
    return (w["post"] - w["pre"]).rename("late_change").reset_index()


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--n-starts", type=int, default=8)
    ap.add_argument("--n-sim", type=int, default=5)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    jobs, lrand = load_jobs()
    todo = [(k, info, sess, lrand, args.n_starts, args.n_sim)
            for k, (info, sess) in sorted(jobs.items())]
    print(f"{len(todo)} animal x phase jobs, {len(MODELS)} models", flush=True)
    c0, r0, t0, s0 = layout(todo[0][2][:1], False)      # warm the numba cache
    em.fit("belief_CK_vhr_bilateral", c0, r0, s0, False, n_starts=1, tau=t0)
    with Pool(args.n_jobs) as pool:
        results = pool.map(run_job, todo, chunksize=1)

    # ---- collect
    raw, fits, params, cvr, ppc = [], [], [], [], []
    for res in results:
        info = res["info"]
        base = {k: info[k] for k in ["animal", "phase", "group", "lesion_side"]}
        raw.append(res["raw"].assign(**base))
        for name, o in res["fit"].items():
            fits.append({**base, "model": name, "negloglike": o["negloglike"], "bic": o["bic"],
                         "starts_agree": o["starts_agree"],
                         **{f"par_{l}": v for l, v in zip(em.MODELS[name].labels, o["params"])}})
            params.append({**base, "model": name, "n_sessions": info["n_sessions"],
                           **derived(name, o["params"], info["lesion_side"])})
        for row in res["cv"]:
            cvr.append({**base, **row})
        ppc.append(res["ppc"].assign(**base))
    raw, fits, params = pd.concat(raw), pd.DataFrame(fits), pd.DataFrame(params)
    cvr, ppc = pd.DataFrame(cvr), pd.concat(ppc)
    tests = param_tests(params)
    for nm, df in [("raw_signature", raw), ("fits", fits), ("params", params), ("cv", cvr),
                   ("ppc_signature", ppc), ("tests", tests)]:
        df.to_csv(OUT_DIR / f"step3_{nm}.csv", index=False)

    # ---- report
    pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_rows", 400)
    print("\n=== A. Raw signature, unilateral: mean over mice of P(better | tau bin) ===")
    ru = raw[raw["group"] == "unilateral"].copy()
    ru["p"] = ru["sum"] / ru["size"]
    print(ru.groupby(["phase", "btype", "tbin"])["p"].mean().unstack("tbin")[TAU_LABELS].round(3))
    lc = late_change(raw.assign(phase=raw["phase"]))
    lcu = lc[lc["group"] == "unilateral"].pivot(index="animal", columns="btype", values="late_change")
    print("  late (tau >= 10) change post - pre: lesion-better "
          f"{lcu['lesion-better'].mean():+.3f} (p = {lmf.signflip_p(lcu['lesion-better'].to_numpy()):.3f}), "
          f"contra-better {lcu['contra-better'].mean():+.3f} (p = {lmf.signflip_p(lcu['contra-better'].to_numpy()):.3f}), "
          f"difference p = {lmf.signflip_p((lcu['lesion-better'] - lcu['contra-better']).to_numpy()):.3f}")

    print("\n=== B. Held-out LL per trial relative to belief_CK_exact (x 1e3), by group x phase ===")
    tot = cvr.groupby(["animal", "group", "phase"])[[f"ll_{m}" for m in MODELS] + ["n_trials"]].sum()
    rel = pd.DataFrame({m: (tot[f"ll_{m}"] - tot["ll_belief_CK_exact"]) / tot["n_trials"] * 1e3
                        for m in MODELS})
    print(rel.groupby(["group", "phase"]).mean().round(3).T.to_string())
    print("  mice where the model beats belief_CK_exact (all groups / phases pooled):")
    print((rel > 0).groupby(level=["phase"]).sum().T.to_string())

    print("\n=== C. Posterior predictive: late P(better) change post - pre, unilateral ===")
    lc_sim = late_change(ppc, by=["model"])
    lc_sim = lc_sim[lc_sim["group"] == "unilateral"]
    real = lcu.stack().rename("real").reset_index()
    rows = []
    for name, d in lc_sim.groupby("model"):
        m = d.merge(real, on=["animal", "btype"])
        for bt, dd in m.groupby("btype"):
            rows.append({"model": name, "btype": bt, "real_mean": dd["real"].mean(),
                         "sim_mean": dd["late_change"].mean(),
                         "corr_real_sim": dd["real"].corr(dd["late_change"]),
                         "p_sim_change": lmf.signflip_p(dd["late_change"].to_numpy())})
        w = m.pivot(index="animal", columns="btype", values="late_change")
        rows.append({"model": name, "btype": "lesion - contra", "sim_mean":
                     (w["lesion-better"] - w["contra-better"]).mean(),
                     "real_mean": (lcu["lesion-better"] - lcu["contra-better"]).mean(),
                     "p_sim_change": lmf.signflip_p((w["lesion-better"] - w["contra-better"]).to_numpy())})
    print(pd.DataFrame(rows).round(4).to_string(index=False))

    print("\n=== D. Parameter tests (animal = unit), variable-hazard models ===")
    show = tests[tests["model"].str.contains("vhr") &
                 tests["param"].str.match(r"^(a|b|H0|H10|b_mean|a_mean|b_|a_|H0_|H10_)")]
    print(show.round(4).to_string(index=False))
    f8 = fits[fits["model"] == "belief_CK_vhr_bilateral"]
    print(f"\n  restarts reaching best (8 p): median {f8['starts_agree'].median():.0f}, min {f8['starts_agree'].min()}")
    print(f"  fraction of fits with b at the 0 bound: " + ", ".join(
        f"{m}: {np.mean(np.isclose(fits.loc[fits['model'] == m, [c for c in fits.columns if c.startswith('par_b')]].to_numpy(), 0, atol=1e-4)):.2f}"
        for m in MODELS if "vhr" in m))
    print(f"\nResults in {OUT_DIR}")


if __name__ == "__main__":
    main()
