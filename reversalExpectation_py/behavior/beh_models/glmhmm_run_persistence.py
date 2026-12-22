"""
glmhmm_run_persistence.py
=========================
Does run-length persistence survive once the GLM-HMM behavioural state is
accounted for? (Huriye's "critical" control.) Naive cohort (31 mice, 594
sessions, Phase 2 selection).

Part "sim" - can the states alone produce the run-length effect?
  - Agents of the primary GLM-HMM (K = 2, sigma = 1, regressors bias /
    previous choice / WSLS; analysis/glmhmm_primary_K2_sigma1.json) are
    simulated on the exact task (10-hit criterion, empirical L_Random, same
    session lengths and misses), N_REP replicates per mouse. The latent state
    follows the Markov chain on every trial (misses included), as in the EM.
  - belief-CK agents (each mouse's own fit) are simulated the same way.
  - belief-CK and belief-CK + run clock (belief_clock.RUN, reset scheme) are
    fitted per mouse to the real data and to every agent replicate -> kappa_run.
  - P(switch | run length so far) is counted for mice and both agent types.

Part "cv" - does run length add predictive information beyond the states?
  - 5-fold session CV (glmhmm_regularization folds: stratified by animal,
    seed 0) of GLM-HMM K = 2, K = 2 + run length, K = 3 and K = 4 (no run term).
  - Run term: prev_choice x log(1 + run length so far), run length = number of
    consecutive responded same-side choices ending at the last responded trial;
    one weight per state. Same fitting recipe as glmhmm_regularization
    (Ashwood init, sigma = 1, 3 restarts).
  - Also a full-data K = 2 + run fit (weights to report).

Part "simcv" - control: the same CV (K = 2 vs. K = 2 + run length) on mice
simulated from the primary K = 2 GLM-HMM (exact task, same sessions). A gain
in real mice but not in these agents means run length captures something
beyond the states. Output: simcv_rep0_checkpoint.csv (~25 min).

Part "shape" - is the run effect real once (i) its shape is left free (one
weight per run-length bin, run 1 = reference) and (ii) the states are kept fast
(transitions fixed at the primary K = 2 values)? CV of K2_bins, K2fast_log,
K2fast_bins; full fits of K4 and these models; P(switch | run) of simulated
agents of every model vs. mice (ppc_models.csv). About 2-3 h.

Part "three" - reference three-timescale model (three_timescale.py): 2 slow
modes x 2 fast states + run bins, slow modes shift bias and persistence only,
fast transitions fixed at K = 2. Full fit on the naive cohort (full_three.json,
the reference transferred to the lesion cohort) and 5-fold CV (cv_shape_three.csv).

Not included: P(switch | run) within decoded states. Decoding is circular here
(one stay pushes P(engaged) above 0.8, one switch below 0.2), so the decoded
state is almost the run length itself.

Outputs: analysis/glmhmm_vs_run/
  kappa_by_animal.csv          kappa_run for mice / GLM-HMM agents / belief-CK agents
  run_switch_counts.csv        switch counts by run length (animal, source, run)
  cv_checkpoint.csv            held-out LL per test session, model and fold
  cv_by_animal.csv             held-out LL per trial per mouse and model, differences
  full_K2_run.json             full-data K = 2 + run fit
  simcv_rep0_checkpoint.csv    simcv: held-out LL on mice simulated from K = 2
  cv_shape_<model>.csv         shape: held-out LL per test session
  full_<model>.json            shape: full-data fits (K4, K2_bins, K2fast_log, K2fast_bins)
  ppc_models.csv               shape: P(switch | run) counts, mice and every model
  persistence_models_cv_by_animal.csv  held-out LL per trial, every model, per mouse
Run from reversalExpectation_py (numba required); resumable (cache/ per mouse,
CV checkpointed per model and fold). About 10 min (sim) + 2 h (cv) + 25 min (simcv) + 2-3 h (shape):
    python -X utf8 behavior/beh_models/glmhmm_run_persistence.py sim > analysis/glmhmm_vs_run_sim.log 2>&1
    python -X utf8 behavior/beh_models/glmhmm_run_persistence.py cv  > analysis/glmhmm_vs_run_cv.log 2>&1
    python -X utf8 behavior/beh_models/glmhmm_run_persistence.py simcv > analysis/glmhmm_vs_run_simcv.log 2>&1
    python -X utf8 behavior/beh_models/glmhmm_run_persistence.py shape > analysis/glmhmm_vs_run_shape.log 2>&1
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

HERE = Path(__file__).resolve().parent
PY_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PY_ROOT / "behavior" / "lesion"))

import belief_clock as bc                     # noqa: E402
import elife_models as em                     # noqa: E402
import elife_simulate as es                   # noqa: E402
import elife_model_comparison as emc          # noqa: E402
import glmhmm_regularization as gr            # noqa: E402

CSV = PY_ROOT / "analysis" / "bandit_R71_lesion.csv"
PRIMARY = PY_ROOT / "analysis" / "glmhmm_primary_K2_sigma1.json"
OUT = PY_ROOT / "analysis" / "glmhmm_vs_run"
CACHE = OUT / "cache"
CK = "belief_CK_exact"
N_REP, N_STARTS, RUN_MAX = 3, 4, 20
SIGMA, N_RESTARTS = 1.0, 3


# ---------------------------------------------------------------- simulation
def load_primary():
    m = json.loads(PRIMARY.read_text())
    return np.array(m["W_logodds_right"]), np.array(m["transition_matrix"]), np.array(m["pi0"])


@njit(cache=True)
def sim_glmhmm(Wm, P, pi0, miss, lrand, seed, first_rule):
    """GLM-HMM agent on the exact task (same task code as elife_simulate / belief_clock._sim).
    Design: [1, prev_choice, prev_choice * (2*prev_reward - 1)], forward-filled over misses;
    the state follows the Markov chain on every trial (misses included), as in the EM."""
    np.random.seed(seed)
    n = len(miss)
    c = np.full(n, np.nan); r = np.full(n, np.nan)
    rule = np.zeros(n); tau = np.zeros(n); blk = np.zeros(n); z = np.zeros(n)
    cur_rule = first_rule; hits = 0; crit_met = False; since_crit = 0; L = 0; b = 0
    last_c = 0.0; last_r = 0.0
    s = 0 if np.random.random() < pi0[0] else 1
    for t in range(n):
        if t > 0:
            s = 0 if np.random.random() < P[s, 0] else 1
        z[t] = s
        rule[t] = cur_rule; blk[t] = b
        tau[t] = since_crit if crit_met else 0.0
        wsls = last_c * (2.0 * last_r - 1.0) if last_c != 0.0 else 0.0
        logit = Wm[s, 0] + Wm[s, 1] * last_c + Wm[s, 2] * wsls
        pr = 1.0 / (1.0 + np.exp(-logit))
        if not miss[t]:
            c[t] = 1.0 if np.random.random() < pr else -1.0
            p_side = (0.1 if cur_rule == 1 else 0.7) if c[t] == 1 else (0.7 if cur_rule == 1 else 0.1)
            r[t] = 1.0 if np.random.random() < p_side else 0.0
            last_c = c[t]; last_r = r[t]
            high = (c[t] == -1 and cur_rule == 1) or (c[t] == 1 and cur_rule == 2)
            if high and not crit_met:
                hits += 1
                if hits >= 10:
                    crit_met = True; since_crit = -1
                    L = lrand[np.random.randint(len(lrand))]
        switch_now = False
        if crit_met:
            since_crit += 1
            if since_crit >= L:
                switch_now = True
        if switch_now:
            cur_rule = 2 if cur_rule == 1 else 1
            hits = 0; crit_met = False; since_crit = 0; b += 1
    return c, r, rule, tau, blk, z


def sim_glmhmm_like(sess, prim, lrand, seed):
    Wm, P, pi0 = prim
    rng = np.random.default_rng(seed); out = []
    for s in sess:
        c, r, rule, tau, blk, z = sim_glmhmm(Wm, P, pi0, np.isnan(s["c"]), lrand.astype(np.int64),
                                              int(rng.integers(2**31 - 1)), int(rng.integers(1, 3)))
        out.append({"c": c, "r": r, "rule": rule, "tau": tau, "block_idx": blk, "z": z})
    return out


def run_switch_counts(sessions):
    """[run, (n_switch, n_trials)] by run length so far (responded trials only), runs 1..RUN_MAX."""
    s_ = np.zeros((RUN_MAX + 1, 2))
    for s in sessions:
        cc = s["c"][~np.isnan(s["c"])]
        run = 0
        for i in range(1, len(cc)):
            run = run + 1 if (i == 1 or cc[i - 1] == cc[i - 2]) else 1
            if run <= RUN_MAX:
                s_[run, 0] += cc[i] != cc[i - 1]; s_[run, 1] += 1
    return s_


def fit_pair(sess):
    """belief-CK and belief-CK + run clock (reset scheme)."""
    c, r, st = em.build_reset([(s["c"], s["r"]) for s in sess])
    ck = em.fit(CK, c, r, st, True, True, n_starts=N_STARTS, seed=0)
    rn = bc.fit(False, bc.RUN, c, r, st, True, None, n_starts=N_STARTS, seed=0,
                extra_x0=[list(ck["params"]) + [0.0]])
    return ck, rn


def run_sim() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    prim = load_primary()
    coh = emc.load_cohort(str(CSV))
    d = pd.read_csv(CSV, usecols=["session_file", "trial_idx", "block_idx", "block_trial_random_added",
                                  "lesioned", "meets_criteria"])
    d = d[d["lesioned"].isna() & (d["meets_criteria"] == True)]  # noqa: E712
    lrand = es.empirical_lrandom(d.sort_values(["session_file", "trial_idx"]))
    by_animal: dict[str, list] = {}
    for s in coh:
        by_animal.setdefault(s["animal"], []).append(s)
    t0 = time.time()
    res = {}
    for a in sorted(by_animal):
        sess = sorted(by_animal[a], key=lambda s: s["date"])
        path = CACHE / f"animal_{a}.pkl"
        if path.exists():
            res[a] = pickle.loads(path.read_bytes()); continue
        ck, rn = fit_pair(sess)
        out = {"real": {"kappa": rn["params"][4]}, "sig": {"mice": run_switch_counts(sess)},
               "glm": [], "ck": []}
        g_sig = np.zeros((RUN_MAX + 1, 2)); c_sig = np.zeros((RUN_MAX + 1, 2))
        for rep in range(N_REP):
            gs = sim_glmhmm_like(sess, prim, lrand, 1000 * rep + 7)
            g_sig += run_switch_counts(gs)
            out["glm"].append({"kappa": fit_pair(gs)[1]["params"][4]})
            cs = es.simulate_like(CK, ck["params"], sess, lrand, seed=2000 * rep + 11)
            c_sig += run_switch_counts(cs)
            out["ck"].append({"kappa": fit_pair(cs)[1]["params"][4]})
        out["sig"]["glmhmm"] = g_sig; out["sig"]["belief_ck"] = c_sig
        path.write_bytes(pickle.dumps(out)); res[a] = out
        print(f"{a}: real {out['real']['kappa']:+.4f} | GLM-HMM {np.mean([x['kappa'] for x in out['glm']]):+.4f}"
              f" | belief-CK {np.mean([x['kappa'] for x in out['ck']]):+.4f}  ({time.time()-t0:.0f}s)", flush=True)
    animals = sorted(res)
    pd.DataFrame({"animal": animals,
                  "kappa_mice": [res[a]["real"]["kappa"] for a in animals],
                  "kappa_glmhmm_agents": [np.mean([x["kappa"] for x in res[a]["glm"]]) for a in animals],
                  "kappa_beliefck_agents": [np.mean([x["kappa"] for x in res[a]["ck"]]) for a in animals]}
                 ).to_csv(OUT / "kappa_by_animal.csv", index=False)
    rows = [{"animal": a, "source": k, "run": run, "n_switch": int(S[run, 0]), "n_trials": int(S[run, 1])}
            for a in animals for k, S in res[a]["sig"].items() for run in range(1, RUN_MAX + 1)]
    pd.DataFrame(rows).to_csv(OUT / "run_switch_counts.csv", index=False)
    print("sim done")


# ---------------------------------------------------------------- CV
def add_run(y, obs, X):
    """4th regressor: prev_choice * log(1 + run length so far), run length = number of
    consecutive responded trials with the same choice, ending at the last responded trial."""
    T = len(y); run_before = np.zeros(T); run = 0; last = 0.0
    for t in range(T):
        run_before[t] = run
        if obs[t]:
            ch = 1.0 if y[t] == 1 else -1.0
            run = run + 1 if ch == last else 1
            last = ch
    xr = X[:, 1] * np.log1p(run_before)          # X[:,1] = prev_choice (forward-filled)
    return y, obs, np.column_stack([X, xr])


class BatchD(gr.Batch):
    """gr.Batch for any number of regressors."""
    def __init__(self, ss):
        S, T, D = len(ss), max(len(s[0]) for s in ss), ss[0][2].shape[1]
        self.y = np.zeros((S, T)); self.obs = np.zeros((S, T), bool); self.valid = np.zeros((S, T), bool)
        self.X = np.zeros((S, T, D))
        for i, (y, o, X) in enumerate(ss):
            n = len(y); self.y[i, :n], self.obs[i, :n], self.valid[i, :n], self.X[i, :n] = y, o, True, X
        self.n_obs = int(self.obs.sum()); self.Xo = self.X[self.obs]; self.yo = self.y[self.obs]


def fit_glmhmm(b, K, seed):
    """Same recipe as gr.fit_glmhmm (Ashwood hierarchical init), any number of regressors."""
    rng = np.random.default_rng(seed); D = b.X.shape[2]
    w_glm = gr.weighted_logistic_map(b.Xo, b.yo, np.ones(len(b.yo)), SIGMA, np.zeros(D))
    P0 = np.full((K, K), (1 - gr.STICKY_SELF) / (K - 1)); np.fill_diagonal(P0, gr.STICKY_SELF)
    fits = [gr.fit_em(b, SIGMA, w_glm[None] + rng.normal(0, gr.INIT_NOISE, (K, D)), P0,
                      np.full(K, 1.0 / K)) for _ in range(N_RESTARTS)]
    best = max(fits, key=lambda f: f["logpost"])
    best["agree"] = int(sum(abs(f["logpost"] - best["logpost"]) / b.n_obs < 1e-4 for f in fits))
    return best


def run_cv() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sessions, tags = gr.load_sessions(str(CSV))
    animals = [str(a) for a, _ in tags]
    print(f"[data] {len(sessions)} sessions, {len(set(animals))} animals", flush=True)
    sessions_run = [add_run(*s) for s in sessions]
    models = {"K2": (2, sessions), "K2_run": (2, sessions_run), "K3": (3, sessions), "K4": (4, sessions)}
    folds = gr.session_folds(animals, gr.N_FOLDS, gr.FOLD_SEED)
    ck = OUT / "cv_checkpoint.csv"
    done = set(map(tuple, pd.read_csv(ck)[["model", "fold"]].drop_duplicates().values)) if ck.exists() else set()
    full = OUT / "full_K2_run.json"
    if not full.exists():
        t0 = time.time(); f = fit_glmhmm(BatchD(sessions_run), 2, 0)
        full.write_text(json.dumps({"W": f["W"].tolist(), "P": f["P"].tolist(), "pi0": f["pi0"].tolist(),
                                    "ll": f["ll"], "agree": f["agree"]}))
        print(f"full K2_run fit {time.time()-t0:.0f}s, W={np.round(f['W'], 3).tolist()}", flush=True)
    for fold, te in enumerate(folds):
        tr = np.setdiff1d(np.arange(len(sessions)), te)
        for name, (K, ss) in models.items():
            if (name, fold) in done:
                continue
            t0 = time.time()
            f = fit_glmhmm(BatchD([ss[i] for i in tr]), K, 1 + fold)
            rows = []
            for i in te:                                   # held-out LL per test session
                bi = BatchD([ss[i]])
                ll, _, _ = gr.forward_backward(bi, f["W"], f["P"], f["pi0"], need_posteriors=False)
                rows.append({"model": name, "fold": fold, "session": i, "animal": animals[i],
                             "ll": ll, "n_obs": bi.n_obs, "agree": f["agree"]})
            pd.DataFrame(rows).to_csv(ck, mode="a", header=not ck.exists(), index=False)
            print(f"{name} fold {fold}: {time.time()-t0:.0f}s, restarts agree {f['agree']}/{N_RESTARTS}", flush=True)
    summarize_cv()
    print("CV done")


def session_design(c, r):
    """(y, observed, X) as glmhmm_regularization.session_design, from arrays."""
    observed = ~np.isnan(c)
    signed = np.where(observed, c, 0.0)
    rr = np.nan_to_num(r, nan=0.0)
    T = len(c); prev_c = np.zeros(T); prev_r = np.zeros(T)
    last_c = last_r = 0.0
    for t in range(T):
        prev_c[t], prev_r[t] = last_c, last_r
        if observed[t]:
            last_c, last_r = signed[t], rr[t]
    rs = 2.0 * prev_r - 1.0
    rs[prev_c == 0] = 0.0
    y = np.zeros(T); y[observed] = (c[observed] > 0).astype(float)
    return y, observed, np.column_stack([np.ones(T), prev_c, rs * prev_c])


def run_simcv(rep: int = 0) -> None:
    """Control: mice simulated from the primary K = 2 GLM-HMM (exact task, same
    sessions and misses), then the same CV of K = 2 vs. K = 2 + run length.
    If run length helps in the real mice but not in these agents, the gain is
    not an artefact of fitting the run term to state-switching data."""
    OUT.mkdir(parents=True, exist_ok=True)
    prim = load_primary()
    coh = emc.load_cohort(str(CSV))
    d = pd.read_csv(CSV, usecols=["session_file", "trial_idx", "block_idx", "block_trial_random_added",
                                  "lesioned", "meets_criteria"])
    d = d[d["lesioned"].isna() & (d["meets_criteria"] == True)]  # noqa: E712
    lrand = es.empirical_lrandom(d.sort_values(["session_file", "trial_idx"]))
    sims = sim_glmhmm_like(coh, prim, lrand, 5000 + rep)
    sessions = [session_design(s["c"], s["r"]) for s in sims]
    animals = [str(s["animal"]) for s in coh]
    print(f"[sim rep {rep}] {len(sessions)} sessions, {len(set(animals))} animals", flush=True)
    models = {"K2": (2, sessions), "K2_run": (2, [add_run(*s) for s in sessions])}
    folds = gr.session_folds(animals, gr.N_FOLDS, gr.FOLD_SEED)
    ck = OUT / f"simcv_rep{rep}_checkpoint.csv"
    done = set(map(tuple, pd.read_csv(ck)[["model", "fold"]].drop_duplicates().values)) if ck.exists() else set()
    for fold, te in enumerate(folds):
        tr = np.setdiff1d(np.arange(len(sessions)), te)
        for name, (K, ss) in models.items():
            if (name, fold) in done:
                continue
            t0 = time.time()
            f = fit_glmhmm(BatchD([ss[i] for i in tr]), K, 1 + fold)
            rows = []
            for i in te:
                bi = BatchD([ss[i]])
                ll, _, _ = gr.forward_backward(bi, f["W"], f["P"], f["pi0"], need_posteriors=False)
                rows.append({"model": name, "fold": fold, "session": i, "animal": animals[i],
                             "ll": ll, "n_obs": bi.n_obs, "agree": f["agree"]})
            pd.DataFrame(rows).to_csv(ck, mode="a", header=not ck.exists(), index=False)
            print(f"sim {name} fold {fold}: {time.time()-t0:.0f}s, restarts agree {f['agree']}/{N_RESTARTS}",
                  flush=True)
    print("sim CV done")


# ---------------------------------------------------------------- run shape / fast states
RUN_BINS = [(2, 2), (3, 3), (4, 5), (6, 9), (10, 10**6)]      # run 1 = reference


def run_before(obs, y):
    """Run length (consecutive responded same-side choices) ending at the last responded trial."""
    T = len(y); out = np.zeros(T); run = 0; last = 0.0
    for t in range(T):
        out[t] = run
        if obs[t]:
            ch = 1.0 if y[t] == 1 else -1.0
            run = run + 1 if ch == last else 1
            last = ch
    return out


def add_run_features(y, obs, X, kind):
    """kind 'log': prev_choice x log(1 + run); 'bins': prev_choice x 1[run in bin]."""
    rb = run_before(obs, y)
    if kind == "log":
        extra = [X[:, 1] * np.log1p(rb)]
    else:
        extra = [X[:, 1] * ((rb >= lo) & (rb <= hi)) for lo, hi in RUN_BINS]
    return y, obs, np.column_stack([X] + extra)


def fit_em_fixed_p(b, W_init, P, pi0_init):
    """EM with the transition matrix held fixed (weights and pi0 estimated)."""
    W, pi0 = W_init.copy(), pi0_init.copy(); prev = -np.inf
    for _ in range(gr.MAX_ITERS):
        ll, gamma, xi = gr.forward_backward(b, W, P, pi0)
        lp = (ll + gr.log_prior(W, SIGMA)) / b.n_obs
        if lp - prev < gr.TOL_PER_TRIAL:
            break
        prev = lp
        W, _, pi0 = gr.m_step(b, gamma, xi, W, SIGMA)
    ll, _, _ = gr.forward_backward(b, W, P, pi0, need_posteriors=False)
    order = np.argsort(-W[:, 1])
    return {"W": W[order], "P": P[np.ix_(order, order)], "pi0": pi0[order], "ll": ll,
            "logpost": ll + gr.log_prior(W, SIGMA)}


def fit_general(b, K, seed, P_fixed=None):
    """fit_glmhmm, or with the transitions fixed at P_fixed (fast states kept)."""
    if P_fixed is None:
        return fit_glmhmm(b, K, seed)
    rng = np.random.default_rng(seed); D = b.X.shape[2]
    w_glm = gr.weighted_logistic_map(b.Xo, b.yo, np.ones(len(b.yo)), SIGMA, np.zeros(D))
    fits = [fit_em_fixed_p(b, w_glm[None] + rng.normal(0, gr.INIT_NOISE, (K, D)), P_fixed,
                           np.full(K, 1.0 / K)) for _ in range(N_RESTARTS)]
    best = max(fits, key=lambda f: f["logpost"])
    best["agree"] = int(sum(abs(f["logpost"] - best["logpost"]) / b.n_obs < 1e-4 for f in fits))
    return best


SHAPE_MODELS = {  # name: (K, run feature, fix transitions at the primary K = 2 P)
    "K2_bins": (2, "bins", False),
    "K2fast_log": (2, "log", True),
    "K2fast_bins": (2, "bins", True),
}


@njit(cache=True)
def _sim_feat(W, P, pi0, kind, miss, lrand, seed, first_rule):
    """GLM-HMM agent with run features (kind 0 none, 1 log, 2 bins) on the exact task."""
    np.random.seed(seed)
    K = W.shape[0]
    n = len(miss); c = np.full(n, np.nan)
    cur_rule = first_rule; hits = 0; crit_met = False; since_crit = 0; L = 0
    last_c = 0.0; last_r = 0.0; run = 0
    u = np.random.random(); s = 0; acc = pi0[0]
    while u > acc and s < K - 1:
        s += 1; acc += pi0[s]
    for t in range(n):
        if t > 0:
            u = np.random.random(); ns = 0; acc = P[s, 0]
            while u > acc and ns < K - 1:
                ns += 1; acc += P[s, ns]
            s = ns
        wsls = last_c * (2.0 * last_r - 1.0) if last_c != 0.0 else 0.0
        logit = W[s, 0] + W[s, 1] * last_c + W[s, 2] * wsls
        if kind == 1:
            logit += W[s, 3] * last_c * np.log(1.0 + run)
        elif kind == 2:
            if run == 2:
                logit += W[s, 3] * last_c
            elif run == 3:
                logit += W[s, 4] * last_c
            elif run >= 4 and run <= 5:
                logit += W[s, 5] * last_c
            elif run >= 6 and run <= 9:
                logit += W[s, 6] * last_c
            elif run >= 10:
                logit += W[s, 7] * last_c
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
                    crit_met = True; since_crit = -1
                    L = lrand[np.random.randint(len(lrand))]
        if crit_met:
            since_crit += 1
            if since_crit >= L:
                cur_rule = 2 if cur_rule == 1 else 1
                hits = 0; crit_met = False; since_crit = 0
    return c


def _real_sessions():
    sessions, tags = gr.load_sessions(str(CSV))
    return sessions, [str(a) for a, _ in tags]


def run_shape_cv(models: list[str]) -> None:
    """CV (same folds) of the models in SHAPE_MODELS; checkpoint per model and fold."""
    OUT.mkdir(parents=True, exist_ok=True)
    sessions, animals = _real_sessions()
    P_fast = load_primary()[1]
    folds = gr.session_folds(animals, gr.N_FOLDS, gr.FOLD_SEED)
    for name in models:
        K, kind, fixed = SHAPE_MODELS[name]
        ss = [add_run_features(*s, kind) for s in sessions]
        ck = OUT / f"cv_shape_{name}.csv"
        done = set(pd.read_csv(ck).fold.unique()) if ck.exists() else set()
        for fold, te in enumerate(folds):
            if fold in done:
                continue
            tr = np.setdiff1d(np.arange(len(sessions)), te); t0 = time.time()
            f = fit_general(BatchD([ss[i] for i in tr]), K, 1 + fold, P_fast if fixed else None)
            rows = []
            for i in te:
                bi = BatchD([ss[i]])
                ll, _, _ = gr.forward_backward(bi, f["W"], f["P"], f["pi0"], need_posteriors=False)
                rows.append({"model": name, "fold": fold, "session": i, "animal": animals[i],
                             "ll": ll, "n_obs": bi.n_obs, "agree": f["agree"]})
            pd.DataFrame(rows).to_csv(ck, mode="a", header=not ck.exists(), index=False)
            print(f"{name} fold {fold}: {time.time()-t0:.0f}s, restarts agree {f['agree']}/{N_RESTARTS}", flush=True)


def run_full_and_ppc() -> None:
    """Full-data fits (K4, shape models) and P(switch | run) of simulated agents
    (3 replicates) for K2, K4, K2+log run and the shape models."""
    sessions, animals = _real_sessions()
    prim = load_primary()
    fits = {"K2": {"W": prim[0], "P": prim[1], "pi0": prim[2], "kind": 0}}
    nrun = json.loads((OUT / "full_K2_run.json").read_text())
    fits["K2_run"] = {"W": np.array(nrun["W"]), "P": np.array(nrun["P"]), "pi0": np.array(nrun["pi0"]), "kind": 1}
    for name, (K, kind, fixed) in [("K4", (4, None, False))] + list(SHAPE_MODELS.items()):
        path = OUT / f"full_{name}.json"
        if not path.exists():
            t0 = time.time()
            ss = sessions if kind is None else [add_run_features(*s, kind) for s in sessions]
            f = fit_general(BatchD(ss), K, 0, prim[1] if fixed else None)
            path.write_text(json.dumps({"W": f["W"].tolist(), "P": f["P"].tolist(), "pi0": f["pi0"].tolist(),
                                        "ll": f["ll"], "agree": f["agree"]}))
            print(f"full {name}: {time.time()-t0:.0f}s, dwell {np.round(1/(1-np.diag(f['P'])), 1).tolist()}", flush=True)
        j = json.loads(path.read_text())
        fits[name] = {"W": np.array(j["W"]), "P": np.array(j["P"]), "pi0": np.array(j["pi0"]),
                      "kind": {None: 0, "log": 1, "bins": 2}[kind]}
    coh = emc.load_cohort(str(CSV))
    d = pd.read_csv(CSV, usecols=["session_file", "trial_idx", "block_idx", "block_trial_random_added",
                                  "lesioned", "meets_criteria"])
    d = d[d["lesioned"].isna() & (d["meets_criteria"] == True)]  # noqa: E712
    lrand = es.empirical_lrandom(d.sort_values(["session_file", "trial_idx"])).astype(np.int64)
    rows = [{"source": "mice", "run": r, "n_switch": int(S[r, 0]), "n_trials": int(S[r, 1])}
            for S in [run_switch_counts(coh)] for r in range(1, RUN_MAX + 1)]
    for name, f in fits.items():
        rng = np.random.default_rng(0); cs = []
        for _ in range(N_REP):
            for s in coh:
                cs.append({"c": _sim_feat(f["W"], f["P"], f["pi0"], f["kind"], np.isnan(s["c"]), lrand,
                                          int(rng.integers(2**31 - 1)), int(rng.integers(1, 3)))})
        S = run_switch_counts(cs)
        rows += [{"source": name, "run": r, "n_switch": int(S[r, 0]), "n_trials": int(S[r, 1])}
                 for r in range(1, RUN_MAX + 1)]
    pd.DataFrame(rows).to_csv(OUT / "ppc_models.csv", index=False)
    summarize_all_models()
    print("full fits and PPC done")


def summarize_all_models() -> pd.DataFrame:
    """Held-out LL per trial for every model, one row per mouse."""
    parts = [pd.read_csv(OUT / "cv_checkpoint.csv")] + [pd.read_csv(f) for f in sorted(OUT.glob("cv_shape_*.csv"))]
    cv = pd.concat(parts)
    pa = cv.groupby(["animal", "model"])[["ll", "n_obs"]].sum().reset_index()
    pa["ll_per_trial"] = pa.ll / pa.n_obs
    w = pa.pivot(index="animal", columns="model", values="ll_per_trial")
    w.columns = [f"heldout_ll_per_trial_{c}" for c in w.columns]
    w = w.reset_index()
    w.to_csv(OUT / "persistence_models_cv_by_animal.csv", index=False)
    return w


# ---------------------------------------------------------------- three timescales
def three_init(n_slow: int):
    """Start of the three-timescale model: fast weights from fast K2 + bins, fast transitions
    of the primary K = 2 (held fixed), slow mode 1 less persistent, slow dwell ~1000 trials."""
    import three_timescale as tt
    fb = json.loads((OUT / "full_K2fast_bins.json").read_text())
    P_fast = load_primary()[1]
    if n_slow == 1:
        return tt.Model(fb["W"], [[0.0, 0.0]], [[1.0]], P_fast, fb["pi0"])
    return tt.Model(fb["W"], [[0.0, 0.0], [0.0, -0.5]], [[0.999, 0.001], [0.0015, 0.9985]], P_fast, np.full(4, 0.25))


def run_three() -> None:
    """Reference three-timescale model on the naive cohort: full fit (W, slow shift, P_slow;
    fast transitions fixed at K = 2) and 5-fold session CV against fast K2 + bins."""
    import three_timescale as tt
    sessions, animals = _real_sessions()
    ss = [add_run_features(*s, "bins") for s in sessions]
    path = OUT / "full_three.json"
    if not path.exists():
        t0 = time.time()
        f = tt.fit_restarts(BatchD(ss), three_init(2), n_restarts=N_RESTARTS, seed=0, free=("W", "shift", "P_slow"))
        d = tt.to_json(f["model"]); d.update({"ll": f["ll"], "agree": f["agree"], "occ_slow": f["occ_slow"].tolist()})
        path.write_text(json.dumps(d))
        m = f["model"]
        print(f"full three: {time.time()-t0:.0f}s, agree {f['agree']}, shift {np.round(m.shift, 3).tolist()}, "
              f"slow dwell {np.round(1/(1-np.diag(m.P_slow)), 1).tolist()}, occ slow {np.round(f['occ_slow'], 3).tolist()}", flush=True)
    folds = gr.session_folds(animals, gr.N_FOLDS, gr.FOLD_SEED)
    ck = OUT / "cv_shape_three.csv"
    done = set(pd.read_csv(ck).fold.unique()) if ck.exists() else set()
    for fold, te in enumerate(folds):
        if fold in done:
            continue
        tr = np.setdiff1d(np.arange(len(ss)), te); t0 = time.time()
        f = tt.fit_restarts(BatchD([ss[i] for i in tr]), three_init(2), n_restarts=N_RESTARTS, seed=1 + fold,
                            free=("W", "shift", "P_slow"))
        rows = [{"model": "three", "fold": fold, "session": i, "animal": animals[i],
                 "ll": tt.heldout_ll(BatchD([ss[i]]), f["model"]), "n_obs": BatchD([ss[i]]).n_obs, "agree": f["agree"]}
                for i in te]
        pd.DataFrame(rows).to_csv(ck, mode="a", header=not ck.exists(), index=False)
        print(f"three fold {fold}: {time.time()-t0:.0f}s, agree {f['agree']}", flush=True)
    summarize_all_models()
    print("three done")


def summarize_cv() -> pd.DataFrame:
    cv = pd.read_csv(OUT / "cv_checkpoint.csv")
    pa = cv.groupby(["animal", "model"])[["ll", "n_obs"]].sum().reset_index()
    pa["ll_per_trial"] = pa.ll / pa.n_obs
    w = pa.pivot(index="animal", columns="model", values="ll_per_trial")
    w["K2run_minus_K2"] = w["K2_run"] - w["K2"]
    w["K3_minus_K2"] = w["K3"] - w["K2"]
    w["K2run_minus_K3"] = w["K2_run"] - w["K3"]
    w["n_heldout_trials"] = pa[pa.model == "K2"].set_index("animal").n_obs
    w = w.reset_index()
    w.to_csv(OUT / "cv_by_animal.csv", index=False)
    return w


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    if part in ("sim", "all"):
        run_sim()
    if part in ("cv", "all"):
        run_cv()
    if part in ("simcv", "all"):
        run_simcv(0)
    if part in ("shape", "all"):
        run_shape_cv(list(SHAPE_MODELS))
        run_full_and_ppc()
    if part in ("three", "all"):
        run_three()
