"""
lesion_three_timescale.py
=========================
Which timescale of choice persistence do unilateral frontal lesions change:
the run-length curve, the fast engaged / disengaged states, or the slow
(session-level) modes? Lesion vs. non-lesion side as the main comparison
(Huriye); bilateral and saline mice are left for the supplement.

Model: beh_models/three_timescale.py, slow component (slow transitions and
the bias / persistence shift of slow mode 1) taken from the naive reference
fit (analysis/glmhmm_vs_run/full_three.json) and held fixed. Per unilateral
mouse x phase (pre / post) the design splits the previous-choice weight and
the run-length bins by the side of the run (contralateral / ipsilateral to
the lesion). Fits:
  ref        fast weights, P_fast (Dirichlet prior = primary K2 P_fast x
             FAST_PRIOR pseudo-trials per row) and pi0 estimated
  ref_fixed  the same with P_fast fixed at K2 (fallback if fast states slow down)
  noslow     one slow mode (= fast K2 + side bins), P_fast fixed: validation of
             the reference on pre-lesion data (does the slow component help?)
Sensitivity: the slow component refitted on the pooled pre-lesion sessions of
the unilateral mice (pooled_pre_three.json), compared with the naive one.

Time null for side-less components (fast dwell, slow occupancy, pooled run
curve): each naive mouse's kept sessions are split into an early and a late
period in the unilateral mice's median pre : post proportion, and fitted the
same way without the side split. Session positions cannot be matched exactly
(post-lesion sessions are ~30-55 from the first session; most naive mice have
fewer sessions in total).

Observed measures (no model): P(switch) at run 1 and runs 1-3, at runs 6-9,
and the curve shape (run 1 - runs 6-9), per side. Side index per mouse:
(post - pre) contra - (post - pre) ipsi, raw and normalised by
|Δcontra| + |Δipsi|; paired sign-flip p (lesion_modelfree) and 95 % bootstrap
CI over mice.

Outputs: analysis/lesion/three_timescale/{fits.csv, side_index.csv,
time_null.csv, side_curves.csv, run_counts.csv, pooled_pre_three.json}
Run from reversalExpectation_py (after glmhmm_run_persistence.py three):
    python -X utf8 behavior/lesion/lesion_three_timescale.py > analysis/lesion/three_timescale.log 2>&1
"""

from __future__ import annotations

import json
import pickle
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PY_ROOT = HERE.parents[1]
sys.path.insert(0, str(PY_ROOT / "behavior" / "beh_models"))
sys.path.insert(0, str(HERE))

import glmhmm_regularization as gr            # noqa: E402
import glmhmm_run_persistence as grp          # noqa: E402
import three_timescale as tt                  # noqa: E402
import lesion_model_fits as lm                # noqa: E402
import lesion_modelfree as lmf                # noqa: E402

OUT = PY_ROOT / "analysis" / "lesion" / "three_timescale"
CACHE = OUT / "cache"
REF = PY_ROOT / "analysis" / "glmhmm_vs_run" / "full_three.json"
CSV = PY_ROOT / "analysis" / "bandit_R71_lesion.csv"
N_RESTARTS, FAST_PRIOR, RUN_MAX = 3, 100.0, 20
BINS = ["r2", "r3", "r4_5", "r6_9", "r10p"]


# ---------------------------------------------------------------- designs
def design_side(c, r, contra):
    """bias, prev contra, prev ipsi, WSLS, run bins contra (5), run bins ipsi (5)."""
    y, obs, X = grp.session_design(c, r)
    _, _, Xb = grp.add_run_features(y, obs, X, "bins")
    oc = (X[:, 1] == contra)[:, None]
    prev = X[:, 1:2]
    return y, obs, np.column_stack([X[:, :1], prev * oc, prev * ~oc, X[:, 2:3], Xb[:, 3:] * oc, Xb[:, 3:] * ~oc])


def design_plain(c, r):
    y, obs, X = grp.session_design(c, r)
    return grp.add_run_features(y, obs, X, "bins")


def side_init(ref: tt.Model, n_slow: int, P_fast) -> tt.Model:
    W = ref.W                                                     # bias, prev, wsls, 5 bins
    Ws = np.column_stack([W[:, 0], W[:, 1], W[:, 1], W[:, 2], W[:, 3:], W[:, 3:]])
    if n_slow == 1:
        return tt.Model(Ws, [[0, 0]], [[1.0]], P_fast, np.full(2, 0.5), prev_cols=[1, 2])
    return tt.Model(Ws, ref.shift, ref.P_slow, P_fast, np.full(4, 0.25), prev_cols=[1, 2])


def plain_init(ref: tt.Model, n_slow: int, P_fast) -> tt.Model:
    if n_slow == 1:
        return tt.Model(ref.W, [[0, 0]], [[1.0]], P_fast, np.full(2, 0.5))
    return tt.Model(ref.W, ref.shift, ref.P_slow, P_fast, np.full(4, 0.25))


def fit_three(b, init, P_fast_k2, key):
    seed = zlib.crc32(key.encode())
    out = {}
    out["ref"] = tt.fit_restarts(b, init(2, P_fast_k2), N_RESTARTS, seed, free=("W", "P_fast"),
                                 fast_prior=P_fast_k2 * FAST_PRIOR)
    out["ref_fixed"] = tt.fit_restarts(b, init(2, P_fast_k2), N_RESTARTS, seed, free=("W",))
    out["noslow"] = tt.fit_restarts(b, init(1, P_fast_k2), N_RESTARTS, seed, free=("W",))
    return {k: {"model": tt.to_json(f["model"]), "ll": f["ll"], "agree": f["agree"], "n_obs": b.n_obs,
                "occ_slow": f["occ_slow"].tolist(), "occ_fast": f["occ_fast"].tolist()} for k, f in out.items()}


def components(f, side: bool):
    m = tt.from_json(f["model"]); W = m.W
    d = {"ll": f["ll"], "n_obs": f["n_obs"], "agree": f["agree"],
         "dwell_eng": 1 / max(1 - m.P_fast[0, 0], 1e-9), "dwell_dis": 1 / max(1 - m.P_fast[1, 1], 1e-9),
         "occ_slow1": f["occ_slow"][1] if len(f["occ_slow"]) > 1 else np.nan, "occ_eng": f["occ_fast"][0]}
    if side:
        for st, k in [("eng", 0), ("dis", 1)]:
            d[f"prev_contra_{st}"], d[f"prev_ipsi_{st}"] = W[k, 1], W[k, 2]
            d[f"run_contra_{st}"], d[f"run_ipsi_{st}"] = W[k, 4:9].mean(), W[k, 9:14].mean()
            d[f"slope_contra_{st}"] = W[k, 7]                     # runs 6-9 vs run 1 (stay log-odds)
            d[f"slope_ipsi_{st}"] = W[k, 12]
    else:
        for st, k in [("eng", 0), ("dis", 1)]:
            d[f"prev_{st}"], d[f"run_{st}"], d[f"slope_{st}"] = W[k, 1], W[k, 3:].mean(), W[k, 6]
    return d


# ---------------------------------------------------------------- observed curves
def side_counts(sess, contra=None):
    """Switch counts by run length; split by the side of the run when contra is given."""
    keys = ["contra", "ipsi"] if contra is not None else ["all"]
    S = {k: np.zeros((RUN_MAX + 1, 2)) for k in keys}
    for se in sess:
        cc = se["c"][~np.isnan(se["c"])]; run = 0
        for i in range(1, len(cc)):
            run = run + 1 if (i == 1 or cc[i - 1] == cc[i - 2]) else 1
            if run <= RUN_MAX:
                k = "all" if contra is None else ("contra" if cc[i - 1] == contra else "ipsi")
                S[k][run, 0] += cc[i] != cc[i - 1]; S[k][run, 1] += 1
    return S


def curve_measures(S):
    p = lambda rr: S[rr, 0].sum() / S[rr, 1].sum()
    return {"p_run1": p([1]), "p_run1_3": p([1, 2, 3]), "p_run6_9": p([6, 7, 8, 9]),
            "shape": p([1]) - p([6, 7, 8, 9])}


def boot_ci(x, n=20000, seed=0):
    x = np.asarray(x, float); i = np.random.default_rng(seed).integers(0, len(x), (n, len(x)))
    return np.percentile(x[i].mean(1), [2.5, 97.5])


def side_index(dc, di):
    raw = dc - di; norm = raw / (np.abs(dc) + np.abs(di))
    return {"dContra_median": np.median(dc), "p_dContra": lmf.signflip_p(dc),
            "dIpsi_median": np.median(di), "p_dIpsi": lmf.signflip_p(di),
            "raw_mean": raw.mean(), "raw_ci_lo": boot_ci(raw)[0], "raw_ci_hi": boot_ci(raw)[1],
            "raw_n_neg": int((raw < 0).sum()), "p_raw": lmf.signflip_p(raw),
            "norm_mean": np.nanmean(norm), "norm_ci_lo": boot_ci(norm)[0], "norm_ci_hi": boot_ci(norm)[1],
            "p_norm": lmf.signflip_p(norm), "n": len(raw)}


# ---------------------------------------------------------------- main
def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    ref = tt.from_json(json.loads(REF.read_text()))
    P_k2 = grp.load_primary()[1]
    jobs, _ = lm.load_sessions()
    uni = {k: v for k, v in jobs.items() if v[0]["group"] == "unilateral"}
    t0 = time.time(); rows, curves, counts = [], [], []

    # unilateral mice: side design
    for (a, ph), (info, sess) in sorted(uni.items()):
        contra = -lmf.SIDE_SIGN[info["lesion_side"]]
        path = CACHE / f"uni_{a}_{ph}.pkl"
        if path.exists():
            res = pickle.loads(path.read_bytes())
        else:
            b = grp.BatchD([design_side(s["c"], s["r"], contra) for s in sess])
            res = fit_three(b, lambda n, P: side_init(ref, n, P), P_k2, f"uni_{a}_{ph}")
            path.write_bytes(pickle.dumps(res))
            print(f"uni {a} {ph}: agree {[res[k]['agree'] for k in res]}, fast dwell (ref) "
                  f"{np.round(1/(1-np.diag(np.array(res['ref']['model']['P_fast']))), 1).tolist()}  ({time.time()-t0:.0f}s)", flush=True)
        for k, f in res.items():
            rows.append({"cohort": "unilateral", "animal": a, "phase": ph, "fit": k, **components(f, True)})
        S = side_counts(sess, contra); S["all"] = S["contra"] + S["ipsi"]
        for side, M in S.items():
            curves.append({"cohort": "unilateral", "animal": a, "phase": ph, "side": side, **curve_measures(M)})
            counts += [{"cohort": "unilateral", "animal": a, "phase": ph, "side": side, "run": r,
                        "n_switch": M[r, 0], "n": M[r, 1]} for r in range(1, RUN_MAX + 1)]

    # naive time null: early / late split in the unilateral median pre : post proportion
    n_pre = np.median([len(v[1]) for k, v in uni.items() if k[1] == "pre"])
    n_post = np.median([len(v[1]) for k, v in uni.items() if k[1] == "post"])
    frac = n_pre / (n_pre + n_post)
    coh = grp.emc.load_cohort(str(CSV))
    by = {}
    for s in coh:
        by.setdefault(str(s["animal"]), []).append(s)
    for a, sess in sorted(by.items()):
        sess = sorted(sess, key=lambda s: s["date"])
        if len(sess) < 8:
            continue
        cut = int(round(frac * len(sess)))
        for ph, part in [("pre", sess[:cut]), ("post", sess[cut:])]:
            path = CACHE / f"naive_{a}_{ph}.pkl"
            if path.exists():
                res = pickle.loads(path.read_bytes())
            else:
                b = grp.BatchD([design_plain(s["c"], s["r"]) for s in part])
                res = fit_three(b, lambda n, P: plain_init(ref, n, P), P_k2, f"naive_{a}_{ph}")
                path.write_bytes(pickle.dumps(res))
                print(f"naive {a} {ph} ({len(part)} sessions): agree {[res[k]['agree'] for k in res]}  ({time.time()-t0:.0f}s)", flush=True)
            for k, f in res.items():
                rows.append({"cohort": "naive", "animal": a, "phase": ph, "fit": k, "n_sessions": len(part),
                             **components(f, False)})
            M = side_counts(part)["all"]
            curves.append({"cohort": "naive", "animal": a, "phase": ph, "side": "all", **curve_measures(M)})
            counts += [{"cohort": "naive", "animal": a, "phase": ph, "side": "all", "run": r,
                        "n_switch": M[r, 0], "n": M[r, 1]} for r in range(1, RUN_MAX + 1)]
    fits = pd.DataFrame(rows); fits.to_csv(OUT / "fits.csv", index=False)
    cur = pd.DataFrame(curves); cur.to_csv(OUT / "side_curves.csv", index=False)
    pd.DataFrame(counts).to_csv(OUT / "run_counts.csv", index=False)
    print(f"naive split fraction {frac:.2f} (pre {n_pre:.0f} : post {n_post:.0f})")

    # sensitivity: slow component refitted on the pooled pre-lesion unilateral sessions
    pp = OUT / "pooled_pre_three.json"
    if not pp.exists():
        ss = [design_plain(s["c"], s["r"]) for k, v in uni.items() if k[1] == "pre" for s in v[1]]
        f = tt.fit_restarts(grp.BatchD(ss), plain_init(ref, 2, P_k2), N_RESTARTS, 0, free=("W", "shift", "P_slow"))
        d = tt.to_json(f["model"]); d.update({"ll": f["ll"], "agree": f["agree"], "occ_slow": f["occ_slow"].tolist()})
        pp.write_text(json.dumps(d))
    summarize(fits, cur, ref, tt.from_json(json.loads(pp.read_text())))


def summarize(fits, cur, ref, pooled):
    out = []
    # 1) validation of the reference on pre-lesion data: LL per trial, ref_fixed vs noslow
    u = fits[(fits.cohort == "unilateral") & (fits.phase == "pre")].pivot(index="animal", columns="fit", values=["ll", "n_obs"])
    gain = ((u[("ll", "ref_fixed")] - u[("ll", "noslow")]) / u[("n_obs", "noslow")]).to_numpy() * 1e3
    print(f"[validation] pre-lesion, slow component (naive reference) vs none: {gain.mean():+.2f} ±"
          f" {gain.std(ddof=1)/np.sqrt(len(gain)):.2f} x10^-3 nats/trial, {(gain > 0).sum()}/{len(gain)} mice")
    print(f"[sensitivity] slow shift naive {np.round(ref.shift[1], 3).tolist()} vs pooled pre {np.round(pooled.shift[1], 3).tolist()}; "
          f"slow dwell naive {np.round(1/(1-np.diag(ref.P_slow)), 0).tolist()} vs pooled pre {np.round(1/(1-np.diag(pooled.P_slow)), 0).tolist()}")
    # 2) side index: observed measures and model components (unilateral)
    cu = cur[cur.cohort == "unilateral"]
    for meas in ["p_run1", "p_run1_3", "p_run6_9", "shape"]:
        w = cu.pivot_table(index="animal", columns=["side", "phase"], values=meas)
        dc = (w[("contra", "post")] - w[("contra", "pre")]).to_numpy(); di = (w[("ipsi", "post")] - w[("ipsi", "pre")]).to_numpy()
        out.append({"source": "observed", "measure": meas, **side_index(dc, di)})
    fu = fits[(fits.cohort == "unilateral")]
    for fit in ["ref", "ref_fixed"]:
        f = fu[fu.fit == fit]
        for st in ["eng", "dis"]:
            for comp in ["prev", "run", "slope"]:
                w = f.pivot(index="animal", columns="phase", values=[f"{comp}_contra_{st}", f"{comp}_ipsi_{st}"])
                dc = (w[(f"{comp}_contra_{st}", "post")] - w[(f"{comp}_contra_{st}", "pre")]).to_numpy()
                di = (w[(f"{comp}_ipsi_{st}", "post")] - w[(f"{comp}_ipsi_{st}", "pre")]).to_numpy()
                out.append({"source": fit, "measure": f"{comp}_{st}", **side_index(dc, di)})
    si = pd.DataFrame(out); si.to_csv(OUT / "side_index.csv", index=False)
    # 3) side-less components: unilateral change vs naive time null
    rows = []
    for fit in ["ref", "ref_fixed"]:
        for comp in ["dwell_eng", "dwell_dis", "occ_slow1", "occ_eng"]:
            ds = {}
            for co in ["unilateral", "naive"]:
                f = fits[(fits.cohort == co) & (fits.fit == fit)].pivot(index="animal", columns="phase", values=comp)
                ds[co] = (f.post - f.pre).to_numpy()
            rows.append({"fit": fit, "component": comp, "uni_median": np.median(ds["unilateral"]),
                         "uni_p_within": lmf.signflip_p(ds["unilateral"]), "naive_median": np.median(ds["naive"]),
                         "naive_p_within": lmf.signflip_p(ds["naive"]),
                         "p_uni_vs_naive": lmf.twogroup_p(ds["unilateral"], ds["naive"])})
    for meas in ["p_run1", "p_run1_3", "p_run6_9", "shape"]:
        ds = {}
        for co in ["unilateral", "naive"]:
            w = cur[(cur.cohort == co) & (cur.side == "all")].pivot(index="animal", columns="phase", values=meas)
            ds[co] = (w.post - w.pre).to_numpy()
        rows.append({"fit": "observed", "component": meas, "uni_median": np.median(ds["unilateral"]),
                     "uni_p_within": lmf.signflip_p(ds["unilateral"]), "naive_median": np.median(ds["naive"]),
                     "naive_p_within": lmf.signflip_p(ds["naive"]),
                     "p_uni_vs_naive": lmf.twogroup_p(ds["unilateral"], ds["naive"])})
    tn = pd.DataFrame(rows); tn.to_csv(OUT / "time_null.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 100):
        print(si.round(4).to_string(index=False)); print(tn.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
