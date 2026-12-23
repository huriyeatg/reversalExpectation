"""
lesion_bias_vs_persistence.py
=============================
Does a unilateral ACAd/MOs lesion change choice persistence, or does it only
add a directional bias toward the contralateral side? (Huriye.)

One GLM-HMM per unilateral mouse fitted to its pre- and post-lesion sessions
together: 2 fast states (transitions fixed at the primary K = 2 fit), design
split by the side of the run (bias, previous choice contra / ipsi, WSLS, run
bins 2, 3, 4-5, 6-9, 10+ contra / ipsi; run 1 = reference). What the lesion
changes enters as columns multiplied by a post-lesion indicator (weights per
state). Four nested models:
  0  time      post x previous choice and post x run bins, the same on both
               sides (training / time effect, present in naive mice too)
  A  bias      0 + post x contralateral direction (bias toward contra)
  B  persist   0 + post x previous choice on contra runs and post x contra run
               bins (summed: change in the shape of the contra run curve)
  C  both      0 + A + B
Held-out: 5-fold CV by session within each mouse (pre and post sessions split
separately, seed 0); log-likelihood per trial on held-out post sessions.
Simulation: each full fit simulated on the mouse's own sessions (exact task,
lesion-cohort L_Random, N_SIM replicates). Signatures, observed and simulated,
change post - pre: P(switch | runs 1-3) by side of the run; trials to
criterion (10th correct choice of the block, cumulative, blocks after the
first, last block dropped) in blocks whose better side is contra vs. lesion
side; fraction of choices to the lesioned side.

Outputs: analysis/lesion/bias_vs_persistence/{cv.csv, signatures.csv, fits.pkl}
Run from reversalExpectation_py:
    python -X utf8 behavior/lesion/lesion_bias_vs_persistence.py > analysis/lesion/bias_vs_persistence.log 2>&1
"""

from __future__ import annotations

import pickle
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

HERE = Path(__file__).resolve().parent
PY_ROOT = HERE.parents[1]
sys.path.insert(0, str(PY_ROOT / "behavior" / "beh_models"))
sys.path.insert(0, str(HERE))

import glmhmm_regularization as gr            # noqa: E402
import glmhmm_run_persistence as grp          # noqa: E402
import lesion_model_fits as lm                # noqa: E402
import lesion_modelfree as lmf                # noqa: E402

OUT = PY_ROOT / "analysis" / "lesion" / "bias_vs_persistence"
CSV = PY_ROOT / "analysis" / "bandit_R71_lesion.csv"
MODELS = ["0", "A", "B", "C"]
N_FOLDS, N_SIM, RUN_MAX = 5, 5, 20


# ---------------------------------------------------------------- design
def base_design(c, r, contra):
    """bias, prev contra, prev ipsi, WSLS, run bins contra (5), run bins ipsi (5)."""
    y, obs, X = grp.session_design(c, r)
    _, _, Xb = grp.add_run_features(y, obs, X, "bins")
    oc = (X[:, 1] == contra)[:, None]
    prev = X[:, 1:2]
    return y, obs, np.column_stack([X[:, :1], prev * oc, prev * ~oc, X[:, 2:3], Xb[:, 3:] * oc, Xb[:, 3:] * ~oc])


def post_columns(X, contra, model):
    """Post-lesion change columns (to be multiplied by the post indicator)."""
    cols = [X[:, 1] + X[:, 2]] + [X[:, 4 + j] + X[:, 9 + j] for j in range(5)]        # symmetric (model 0)
    if model in ("A", "C"):
        cols.append(np.full(len(X), float(contra)))                                     # bias toward contra
    if model in ("B", "C"):
        cols += [X[:, 1], X[:, 4:9].sum(1)]                                              # contra persistence
    return np.column_stack(cols)


def design(sess_list, contra, model):
    out = []
    for s in sess_list:
        y, obs, X = base_design(s["c"], s["r"], contra)
        Xp = post_columns(X, contra, model) * (1.0 if s["post"] else 0.0)
        out.append((y, obs, np.column_stack([X, Xp])))
    return out


def effective_weights(W, contra, model, post):
    """Map a fitted (2, D) weight matrix to the 14 base columns for pre or post."""
    We = W[:, :14].copy()
    if not post:
        return We
    k = 14
    We[:, 1] += W[:, k]; We[:, 2] += W[:, k]; k += 1
    for j in range(5):
        We[:, 4 + j] += W[:, k]; We[:, 9 + j] += W[:, k]; k += 1
    if model in ("A", "C"):
        We[:, 0] += W[:, k] * contra; k += 1
    if model in ("B", "C"):
        We[:, 1] += W[:, k]; k += 1
        We[:, 4:9] += W[:, k][:, None]; k += 1
    return We


# ---------------------------------------------------------------- simulation
@njit(cache=True)
def _bin(run):
    if run == 2: return 0
    if run == 3: return 1
    if run >= 4 and run <= 5: return 2
    if run >= 6 and run <= 9: return 3
    if run >= 10: return 4
    return -1


@njit(cache=True)
def sim_side(W, P, pi0, contra, miss, lrand, seed, first_rule):
    """Fast K2 agent with the side design on the exact task. Returns choices,
    better side per trial (+1 right) and trials to criterion per block (-1 if
    the block ended without criterion)."""
    np.random.seed(seed)
    n = len(miss); c = np.full(n, np.nan); hr = np.zeros(n); blk = np.zeros(n, np.int64)
    ttc = np.full(n, -1.0)
    cur_rule = first_rule; hits = 0; crit_met = False; since_crit = 0; L = 0; b = 0; t_in = 0
    last_c = 0.0; last_r = 0.0; run = 0
    s = 0 if np.random.random() < pi0[0] else 1
    for t in range(n):
        if t > 0:
            s = 0 if np.random.random() < P[s, 0] else 1
        hr[t] = 1.0 if cur_rule == 2 else -1.0; blk[t] = b; t_in += 1
        logit = W[s, 0] + W[s, 3] * (last_c * (2.0 * last_r - 1.0) if last_c != 0.0 else 0.0)
        if last_c != 0.0:
            oc = last_c == contra
            logit += (W[s, 1] if oc else W[s, 2]) * last_c
            j = _bin(run)
            if j >= 0:
                logit += (W[s, 4 + j] if oc else W[s, 9 + j]) * last_c
        if not miss[t]:
            ch = 1.0 if np.random.random() < 1.0 / (1.0 + np.exp(-logit)) else -1.0
            c[t] = ch
            p_side = (0.1 if cur_rule == 1 else 0.7) if ch == 1 else (0.7 if cur_rule == 1 else 0.1)
            rw = 1.0 if np.random.random() < p_side else 0.0
            run = run + 1 if ch == last_c else 1
            last_c = ch; last_r = rw
            high = (ch == -1 and cur_rule == 1) or (ch == 1 and cur_rule == 2)
            if high and not crit_met:
                hits += 1
                if hits >= 10:
                    crit_met = True; since_crit = -1; ttc[b] = t_in
                    L = lrand[np.random.randint(len(lrand))]
        if crit_met:
            since_crit += 1
            if since_crit >= L:
                cur_rule = 2 if cur_rule == 1 else 1
                hits = 0; crit_met = False; since_crit = 0; b += 1; t_in = 0
    return c, hr, ttc[:b + 1], b


# ---------------------------------------------------------------- signatures
def signatures(sessions, contra):
    """sessions: list of dicts with c and blocks [(better side, trials to criterion), ...]."""
    S = {"contra": np.zeros(2), "ipsi": np.zeros(2)}
    n_les = n_resp = 0; ttc = {"contra": [], "lesion": []}
    for s in sessions:
        cc = s["c"][~np.isnan(s["c"])]; run = 0
        n_les += (cc == -contra).sum(); n_resp += len(cc)
        for i in range(1, len(cc)):
            run = run + 1 if (i == 1 or cc[i - 1] == cc[i - 2]) else 1
            if run <= 3:
                k = "contra" if cc[i - 1] == contra else "ipsi"
                S[k][0] += cc[i] != cc[i - 1]; S[k][1] += 1
        for better, t in s["blocks"][1:-1]:                     # blocks after the first, last dropped
            if t > 0:
                ttc["contra" if better == contra else "lesion"].append(t)
    return {"sw13_contra": S["contra"][0] / S["contra"][1], "sw13_ipsi": S["ipsi"][0] / S["ipsi"][1],
            "p_lesion_side": n_les / n_resp,
            "ttc_contra": np.mean(ttc["contra"]) if ttc["contra"] else np.nan,
            "ttc_lesion": np.mean(ttc["lesion"]) if ttc["lesion"] else np.nan}


def observed_blocks():
    """Better side and trials to criterion of every block, per session, from the data."""
    d = pd.read_csv(CSV, usecols=["session_file", "block_idx", "hr_side", "block_trial_to_crit"])
    g = d.groupby(["session_file", "block_idx"]).agg(hr=("hr_side", "first"), ttc=("block_trial_to_crit", "first"))
    out = {}
    for ses, sub in g.groupby(level=0):
        out[ses] = [(h, t if np.isfinite(t) else -1) for h, t in zip(sub.hr, sub.ttc)]
    return out


# ---------------------------------------------------------------- main
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    P_fast = grp.load_primary()[1]
    jobs, lrand = lm.load_sessions()
    lrand = lrand.astype(np.int64)
    blocks = observed_blocks()
    uni = sorted({a for (a, ph), (info, _) in jobs.items() if info["group"] == "unilateral"})
    cv_rows, sig_rows, fits = [], [], {}
    t0 = time.time()
    for a in uni:
        info = jobs[(a, "pre")][0]
        contra = -lmf.SIDE_SIGN[info["lesion_side"]]
        sess = [{**s, "post": ph == "post"} for ph in ["pre", "post"] for s in jobs[(a, ph)][1]]
        # folds: pre and post sessions split separately
        rng = np.random.default_rng(0); fold = np.zeros(len(sess), int)
        for ph in [False, True]:
            idx = np.flatnonzero([s["post"] == ph for s in sess]); rng.shuffle(idx)
            fold[idx] = np.arange(len(idx)) % N_FOLDS
        # observed signatures
        for ph in ["pre", "post"]:
            obs_s = [{"c": s["c"], "blocks": blocks.get(s["session"], [])} for s in sess if s["post"] == (ph == "post")]
            sig_rows.append({"animal": a, "phase": ph, "source": "observed", **signatures(obs_s, contra)})
        for model in MODELS:
            ss = design(sess, contra, model)
            seed = zlib.crc32(f"{a}_{model}".encode())
            for k in range(N_FOLDS):
                tr = [i for i in range(len(sess)) if fold[i] != k]
                f = grp.fit_general(grp.BatchD([ss[i] for i in tr]), 2, seed + k, P_fast)
                for i in np.flatnonzero(fold == k):
                    bi = grp.BatchD([ss[i]])
                    ll, _, _ = gr.forward_backward(bi, f["W"], f["P"], f["pi0"], need_posteriors=False)
                    cv_rows.append({"animal": a, "model": model, "fold": k, "session": sess[i]["session"],
                                    "phase": "post" if sess[i]["post"] else "pre", "ll": ll, "n_obs": bi.n_obs})
            f = grp.fit_general(grp.BatchD(ss), 2, seed, P_fast)
            fits[(a, model)] = {"W": f["W"], "pi0": f["pi0"], "agree": f["agree"], "ll": f["ll"]}
            # simulate pre and post with the effective weights
            srng = np.random.default_rng(seed)
            for ph in ["pre", "post"]:
                We = effective_weights(f["W"], contra, model, ph == "post")
                sim = []
                for _ in range(N_SIM):
                    for s in sess:
                        if s["post"] != (ph == "post"):
                            continue
                        c, hr, ttc, nb = sim_side(We, P_fast, f["pi0"], float(contra), np.isnan(s["c"]), lrand,
                                                  int(srng.integers(2**31 - 1)), int(srng.integers(1, 3)))
                        better = []                     # better side of each block, in order
                        prev_hr = None
                        for v in hr:
                            if v != prev_hr:
                                better.append(v); prev_hr = v
                        sim.append({"c": c, "blocks": list(zip(better, ttc[:len(better)]))})
                sig_rows.append({"animal": a, "phase": ph, "source": model, **signatures(sim, contra)})
            print(f"{a} model {model}: agree {f['agree']}  ({time.time()-t0:.0f}s)", flush=True)
    cv = pd.DataFrame(cv_rows); cv.to_csv(OUT / "cv.csv", index=False)
    sig = pd.DataFrame(sig_rows); sig.to_csv(OUT / "signatures.csv", index=False)
    (OUT / "fits.pkl").write_bytes(pickle.dumps(fits))
    summarize(cv, sig)


def summarize(cv, sig):
    post = cv[cv.phase == "post"].groupby(["animal", "model"])[["ll", "n_obs"]].sum()
    lpt = (post.ll / post.n_obs).unstack("model")
    print("held-out post sessions, x10^-3 nats/trial (mean ± SEM over mice, n positive, sign-flip p):")
    for a_, b_ in [("A", "0"), ("B", "0"), ("C", "0"), ("C", "A"), ("C", "B"), ("B", "A")]:
        v = (lpt[a_] - lpt[b_]).to_numpy()
        print(f"  {a_} - {b_}: {v.mean()*1e3:+.2f} ± {v.std(ddof=1)/np.sqrt(len(v))*1e3:.2f}, {(v>0).sum()}/{len(v)}, p = {lmf.signflip_p(v):.3f}")
    w = sig.pivot_table(index=["animal", "source"], columns="phase",
                        values=["sw13_contra", "sw13_ipsi", "p_lesion_side", "ttc_contra", "ttc_lesion"])
    rows = []
    for m in ["sw13_contra", "sw13_ipsi", "p_lesion_side", "ttc_contra", "ttc_lesion"]:
        d = (w[(m, "post")] - w[(m, "pre")]).unstack("source")
        obs = d["observed"].to_numpy()
        row = {"signature": m, "observed_mean": obs.mean(), "observed_p": lmf.signflip_p(obs)}
        for model in MODELS:
            pred = d[model].to_numpy()
            row[f"{model}_mean"] = pred.mean()
            row[f"{model}_r"] = np.corrcoef(obs, pred)[0, 1]
            row[f"{model}_p_vs_obs"] = lmf.signflip_p(obs - pred)
        rows.append(row)
    t = pd.DataFrame(rows); t.to_csv(OUT / "signature_summary.csv", index=False)
    with pd.option_context("display.width", 250):
        print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
