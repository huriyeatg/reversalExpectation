"""
lesion_glmhmm_run.py
====================
Do frontal lesions change the discrete behavioural states, the run-length
dependence of choice persistence, or both? (Huriye's question 1.)

Model (chosen in the naive cohort, beh_models/glmhmm_run_persistence.py, part
"shape"): GLM-HMM with K = 2 FAST states (transition matrix fixed at the
primary K = 2 fit, dwell ~19 / 7 trials) and one weight per run-length bin
(previous choice x 1[run in 2, 3, 4-5, 6-9, 10+], run 1 = reference). It
beats K = 2 on held-out sessions and reproduces P(switch | run). Slow
(session-level) modes are left out on purpose.

Fits per animal x phase (pre / post lesion), animal = statistical unit, as in
lesion_model_fits.py:
  K2fast        primary design (bias, previous choice, WSLS), fast states
  K2fast_bins   + run-length bins, weights per state
  K2fast_side   unilateral mice only: run bins split by the side of the run,
                contralateral vs. ipsilateral to the lesion
EM with the transitions held fixed (glmhmm_run_persistence.fit_em_fixed_p),
sigma = 1, N_RESTARTS restarts initialised from the naive-cohort fits (the
first without noise). States sorted by previous-choice weight (0 = engaged).

Components: weights per state (run effect = mean of the run-bin weights;
also each bin), previous-choice and WSLS weights, and the posterior
occupancy of the engaged state (mean P(engaged | data) over trials; the
transitions are fixed, so occupancy is the only state quantity that can move).
Tests: post - pre per animal; sign-flip within group and two-group
permutation against saline (lesion_modelfree), BH-FDR over the components.
Checks: restarts agreement; each K2fast_bins fit simulated on the animal's own
sessions (exact task, lesion-cohort L_Random), P(switch | run) vs. observed.

Sessions: lesion_model_fits.load_sessions (keep, >= 20 responded trials).
Outputs: analysis/lesion/glmhmm_run/{fits.csv, deltas.csv, tests.csv, ppc.csv}
Run from reversalExpectation_py (numba required); resumable (cache/ per fit):
    python -X utf8 behavior/lesion/lesion_glmhmm_run.py > analysis/lesion/glmhmm_run.log 2>&1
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
import glmhmm_run_persistence as grp          # noqa: E402  (design, fixed-P EM, simulator)
import lesion_model_fits as lm                # noqa: E402  (load_sessions)
import lesion_modelfree as lmf                # noqa: E402  (signflip_p, twogroup_p, SIDE_SIGN)

OUT = PY_ROOT / "analysis" / "lesion" / "glmhmm_run"
CACHE = OUT / "cache"
NAIVE = PY_ROOT / "analysis" / "glmhmm_vs_run"
N_RESTARTS, INIT_NOISE, N_SIM, RUN_MAX = 3, 0.2, 3, 20
BIN_NAMES = ["r2", "r3", "r4_5", "r6_9", "r10p"]


# ---------------------------------------------------------------- design
def design(c, r, kind, contra=None):
    """(y, observed, X): bias, prev choice, WSLS (+ run bins). kind 'none' | 'bins' | 'side'.
    'side' splits every bin into runs on the contralateral and the ipsilateral side
    (contra = choice coding, +1 / -1, of the side contralateral to the lesion)."""
    y, obs, X = grp.session_design(c, r)
    if kind == "none":
        return y, obs, X
    y, obs, Xb = grp.add_run_features(y, obs, X, "bins")
    if kind == "bins":
        return y, obs, Xb
    on_contra = (X[:, 1] == contra)[:, None]
    bins = Xb[:, 3:]
    return y, obs, np.column_stack([X, bins * on_contra, bins * ~on_contra])


def fit_from(b, W0, P, pi00, seed):
    """Fixed-transition EM from the naive fit (restart 0 exact, the others with weight noise)."""
    rng = np.random.default_rng(seed)
    fits = [grp.fit_em_fixed_p(b, W0 + (rng.normal(0, INIT_NOISE, W0.shape) if k else 0.0), P, pi00)
            for k in range(N_RESTARTS)]
    best = max(fits, key=lambda f: f["logpost"])
    best["agree"] = int(sum(abs(f["logpost"] - best["logpost"]) / b.n_obs < 1e-4 for f in fits))
    _, gamma, _ = gr.forward_backward(b, best["W"], best["P"], best["pi0"])
    best["occ_eng"] = float(gamma[b.obs][:, 0].mean())
    return best


def components(W, occ):
    d = {"occ_eng": occ}
    for j, nm in enumerate(["bias", "prev", "wsls"]):
        d[f"w_{nm}_eng"], d[f"w_{nm}_dis"] = W[0, j], W[1, j]
    if W.shape[1] == 8:
        for j, nm in enumerate(BIN_NAMES):
            d[f"w_{nm}_eng"], d[f"w_{nm}_dis"] = W[0, 3 + j], W[1, 3 + j]
        d["w_run_eng"], d["w_run_dis"] = W[0, 3:].mean(), W[1, 3:].mean()
    elif W.shape[1] == 13:
        for s, off in [("contra", 3), ("ipsi", 8)]:
            d[f"w_run_{s}_eng"], d[f"w_run_{s}_dis"] = W[0, off:off + 5].mean(), W[1, off:off + 5].mean()
    return d


def run_switch_counts(cs):
    s_ = np.zeros((RUN_MAX + 1, 2))
    for c in cs:
        cc = c[~np.isnan(c)]
        run = 0
        for i in range(1, len(cc)):
            run = run + 1 if (i == 1 or cc[i - 1] == cc[i - 2]) else 1
            if run <= RUN_MAX:
                s_[run, 0] += cc[i] != cc[i - 1]; s_[run, 1] += 1
    return s_


# ---------------------------------------------------------------- main
def fit_all() -> pd.DataFrame:
    CACHE.mkdir(parents=True, exist_ok=True)
    W_prim, P_fast, pi_prim = grp.load_primary()
    W_bins = np.array(json.loads((NAIVE / "full_K2fast_bins.json").read_text())["W"])
    init = {"K2fast": W_prim, "K2fast_bins": W_bins,
            "K2fast_side": np.column_stack([W_bins, W_bins[:, 3:]])}
    jobs, lrand = lm.load_sessions()
    lrand = lrand.astype(np.int64)
    rows, ppc = [], []
    t0 = time.time()
    for (animal, phase), (info, sess) in sorted(jobs.items()):
        path = CACHE / f"{animal}_{phase}.pkl"
        if path.exists():
            res = pickle.loads(path.read_bytes())
        else:
            res = {}
            side = lmf.SIDE_SIGN.get(info["lesion_side"]) if info["group"] == "unilateral" else None
            contra = -side if side is not None else None
            models = ["K2fast", "K2fast_bins"] + (["K2fast_side"] if contra is not None else [])
            for model in models:
                kind = {"K2fast": "none", "K2fast_bins": "bins", "K2fast_side": "side"}[model]
                b = grp.BatchD([design(s["c"], s["r"], kind, contra) for s in sess])
                f = fit_from(b, init[model], P_fast, pi_prim, zlib.crc32(f"{animal}_{phase}_{model}".encode()))
                res[model] = {"W": f["W"], "pi0": f["pi0"], "ll": f["ll"], "n_obs": b.n_obs,
                              "agree": f["agree"], "occ_eng": f["occ_eng"]}
            f = res["K2fast_bins"]; rng = np.random.default_rng(0); sims = []
            for _ in range(N_SIM):
                for s in sess:
                    sims.append(grp._sim_feat(f["W"], P_fast, f["pi0"], 2, np.isnan(s["c"]), lrand,
                                              int(rng.integers(2**31 - 1)), int(rng.integers(1, 3))))
            res["ppc"] = {"obs": run_switch_counts([s["c"] for s in sess]), "sim": run_switch_counts(sims)}
            path.write_bytes(pickle.dumps(res))
            print(f"{animal} {phase} ({info['group']}): agree "
                  f"{[res[m]['agree'] for m in res if m != 'ppc']}  ({time.time()-t0:.0f}s)", flush=True)
        for model in [m for m in res if m != "ppc"]:
            f = res[model]
            rows.append({**{k: info[k] for k in ["animal", "phase", "group", "lesion_side"]}, "model": model,
                         "ll": f["ll"], "n_obs": f["n_obs"], "agree": f["agree"],
                         **components(f["W"], f["occ_eng"])})
        for run in range(1, RUN_MAX + 1):
            ppc.append({"animal": animal, "phase": phase, "group": info["group"], "run": run,
                        "n_switch_obs": res["ppc"]["obs"][run, 0], "n_obs": res["ppc"]["obs"][run, 1],
                        "n_switch_sim": res["ppc"]["sim"][run, 0], "n_sim": res["ppc"]["sim"][run, 1]})
    fits = pd.DataFrame(rows)
    fits.to_csv(OUT / "fits.csv", index=False)
    pd.DataFrame(ppc).to_csv(OUT / "ppc.csv", index=False)
    return fits


def bh(p):
    p = np.asarray(p, float); q = np.full(len(p), np.nan); ok = np.isfinite(p)
    if ok.any():
        pp = p[ok]; o = np.argsort(pp); m = len(pp)
        qq = np.minimum.accumulate((pp[o] * m / np.arange(1, m + 1))[::-1])[::-1]
        q[np.flatnonzero(ok)[o]] = np.minimum(qq, 1)
    return q


TESTED = {
    "K2fast_bins": ["w_run_eng", "w_run_dis", "w_prev_eng", "w_prev_dis", "w_wsls_eng", "w_wsls_dis", "occ_eng"]
                   + [f"w_{b}_eng" for b in BIN_NAMES],
    "K2fast": ["w_prev_eng", "w_prev_dis", "w_wsls_eng", "w_wsls_dis", "occ_eng"],
    "K2fast_side": ["w_run_contra_eng", "w_run_ipsi_eng", "w_run_contra_dis", "w_run_ipsi_dis"],
}


def test(fits: pd.DataFrame) -> pd.DataFrame:
    rows, deltas = [], []
    for model, comps in TESTED.items():
        f = fits[fits.model == model]
        wide = f.pivot(index=["animal", "group"], columns="phase", values=comps)
        for comp in comps:
            d = (wide[(comp, "post")] - wide[(comp, "pre")]).rename("delta").reset_index()
            d["model"], d["component"] = model, comp
            deltas.append(d)
            sal = d.loc[d.group == "saline", "delta"].to_numpy()
            for g in ["unilateral", "bilateral", "saline"]:
                x = d.loc[d.group == g, "delta"].to_numpy()
                if len(x) == 0:
                    continue
                row = {"model": model, "component": comp, "group": g, "n": len(x),
                       "pre_median": wide.xs(g, level="group")[(comp, "pre")].median(),
                       "post_median": wide.xs(g, level="group")[(comp, "post")].median(),
                       "delta_median": np.median(x), "n_up": int((x > 0).sum()),
                       "p_within": lmf.signflip_p(x)}
                if g != "saline" and len(sal):
                    row["p_vs_saline"] = lmf.twogroup_p(x, sal)
                rows.append(row)
    t = pd.DataFrame(rows)
    for col in ["p_within", "p_vs_saline"]:
        t["q_" + col[2:]] = np.nan
        for _, idx in t.groupby(["model", "group"]).groups.items():
            t.loc[idx, "q_" + col[2:]] = bh(t.loc[idx, col])
    pd.concat(deltas).to_csv(OUT / "deltas.csv", index=False)
    t.to_csv(OUT / "tests.csv", index=False)
    return t


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    tab = test(fit_all())
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(tab.round(4).to_string(index=False))
