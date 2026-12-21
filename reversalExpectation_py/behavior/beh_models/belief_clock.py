"""
belief_clock.py
===============
Belief-CK with an anticipatory "push to switch" that grows with time measured
by a clock the animal could actually keep (Huriye, Dec 2026: the animal does
not know the task criterion, so the clock must start from something it does).

Model: belief-CK (exact Bayes, constant hazard per side, choice kernel per
side, as funbelief_CK_bilateral.m) plus, before the choice on trial t, the
value of the side chosen last is lowered by kappa_side * clock[t].
kappa = 0 gives belief_CK_bilateral / belief_CK_exact exactly.

Clocks (value at trial t uses information up to trial t-1 only; trials are
counted including misses, i.e. elapsed trials; reset at a session start):
  CRITERION = 0  trials since the task criterion (tau; NOT known to the animal,
                 kept as the reference used so far)
  RUN       = 1  trials since the animal's last change of choice (current run)
  SUSTAINED = 2  trials since the start of the animal's last run that lasted
                 >= SUSTAIN_N choices (a switch it stuck to; single exploratory
                 choices do not reset it)
  BELIEF    = 3  trials since the model's belief about which side is better
                 last flipped (subjective reversal)

Two clocks: an optional second clock (clock2) adds its own push
kappa2 * clock2[t] away from the last choice, so a history-shape term (RUN)
and an anticipation term (BELIEF or CRITERION) can be fitted together.

Parameter vectors:
  symmetric  ("belief_CK_clock"):  [H, beta, alpha_ck, beta_ck, kappa]
  two clocks ("belief_CK_clock2"):   [H, beta, alpha_ck, beta_ck, kappa, kappa2]
  side-specific:                    [H_L, H_R, alpha_L, alpha_R, beta, beta_ck,
                                    kappa_L, kappa_R(, kappa2_L, kappa2_R)]
  general form (internal):          the 10-parameter side-specific vector

This module is self-contained (kernel, simulator on the exact task, fitting)
so the validated elife_models / elife_simulate code is not modified; with
kappa = 0 the kernel and the simulator reproduce elife_models.belief_CK_bilateral
and elife_simulate exactly (see check_against_elife()).
"""

from __future__ import annotations

import numpy as np
from numba import njit

CRITERION, RUN, SUSTAINED, BELIEF = 0, 1, 2, 3
CLOCK_NAMES = {CRITERION: "criterion", RUN: "run", SUSTAINED: "sustained", BELIEF: "belief"}
SUSTAIN_N = 3
REALMIN = 2.2250738585072014e-308

SYM_LABELS = ["H", "beta", "alpha_ck", "beta_ck", "kappa"]
SYM_LB = np.array([0, 0, 0, 0, -0.5])
SYM_UB = np.array([1, 100, 1, 100, 0.5])
SYM_X0 = np.array([0.3, 5, 0.2, 3, 0.0])
SYM2_LABELS = SYM_LABELS + ["kappa2"]
SYM2_LB = np.r_[SYM_LB, -0.5]
SYM2_UB = np.r_[SYM_UB, 0.5]
SYM2_X0 = np.r_[SYM_X0, 0.0]
SIDE_LABELS = ["H_left", "H_right", "alpha_ck_left", "alpha_ck_right", "beta", "beta_ck",
               "kappa_left", "kappa_right"]
SIDE_LB = np.array([0, 0, 0, 0, 0, 0, -0.5, -0.5])
SIDE_UB = np.array([1, 1, 1, 1, 100, 100, 0.5, 0.5])
SIDE_X0 = np.array([0.3, 0.3, 0.2, 0.2, 5, 3, 0.0, 0.0])


def to_general(x, side):
    """Map a parameter vector to the general 10-parameter form
    [H_L, H_R, a_L, a_R, beta, beta_ck, k_L, k_R, k2_L, k2_R]."""
    x = np.asarray(x, float)
    if side:
        return x if len(x) == 10 else np.r_[x, 0.0, 0.0]
    H, beta, a, b, k = x[:5]
    k2 = x[5] if len(x) > 5 else 0.0
    return np.array([H, H, a, a, beta, b, k, k, k2, k2])


# ---------------------------------------------------------------------------
# Likelihood kernel
# ---------------------------------------------------------------------------
@njit(cache=True)
def _clock_value(ctype, k, tau_k, last, run_start, committed, bflip):
    if ctype == 0:
        return tau_k
    if ctype == 1:
        return float(k - run_start) if last != 0.0 else 0.0
    if ctype == 2:
        return float(k - committed)
    return float(k - bflip)


@njit(cache=True)
def _kernel(x, clock_type, clock2, c, r, is_start, tau_ext):
    HL, HR, aL, aR, beta, b_ck, kL, kR = x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]
    k2L, k2R = x[8], x[9]
    n = len(c)
    ll = np.full(n, np.nan)
    ps0, ps1 = 0.1, 0.7
    pr0 = pr1 = 0.5
    p0 = p1 = 0.5
    mu_l = np.full(n + 1, np.nan)
    mu_r = np.full(n + 1, np.nan)
    ckr = ckl = 0.0
    last = 0.0
    run_start = run_len = committed = bflip = 0
    bsign = 0.0
    for k in range(n):
        if is_start[k]:
            p0, p1 = pr0, pr1
            ckr = ckl = 0.0
            mu_l[k] = np.nan
            mu_r[k] = np.nan
            last = 0.0
            run_start = committed = bflip = k
            run_len = 0
            bsign = 0.0
        # ---- clock values (information up to k-1)
        clk = _clock_value(clock_type, k, tau_ext[k], last, run_start, committed, bflip)
        clk2 = 0.0
        if clock2 >= 0:
            clk2 = _clock_value(clock2, k, tau_ext[k], last, run_start, committed, bflip)
        Vr = beta * mu_r[k] + b_ck * ckr
        Vl = beta * mu_l[k] + b_ck * ckl
        if last == 1.0:
            Vr -= kR * clk + k2R * clk2
        elif last == -1.0:
            Vl -= kL * clk + k2L * clk2
        a, b = np.exp(Vr), np.exp(Vl)
        prr, pll = a / (a + b), b / (a + b)
        if prr == 0.0:
            prr = REALMIN
        if pll == 0.0:
            pll = REALMIN
        ch, out = c[k], r[k]
        if ch == 1:
            ll[k] = np.log(prr)
        elif ch == -1:
            ll[k] = np.log(pll)
        if not np.isnan(ch) and not np.isnan(out):
            if ch == 1:
                H = HR
                q0, q1 = 1 - p0, 1 - p1
                q0 = q0 * (1 - H) + pr0 * H
                q1 = q1 * (1 - H) + pr1 * H
                s = q0 + q1
                q0, q1 = q0 / s, q1 / s
                p0, p1 = 1 - q0, 1 - q1
            else:
                H = HL
                p0 = p0 * (1 - H) + pr0 * H
                p1 = p1 * (1 - H) + pr1 * H
            s = p0 + p1
            p0, p1 = p0 / s, p1 / s
            if ch == -1:
                if out == 1:
                    p0, p1 = p0 * ps0, p1 * ps1
                elif out == 0:
                    p0, p1 = p0 * (1 - ps0), p1 * (1 - ps1)
                s = p0 + p1
                p0, p1 = p0 / s, p1 / s
            else:
                q0, q1 = 1 - p0, 1 - p1
                if out == 1:
                    q0, q1 = q0 * ps0, q1 * ps1
                elif out == 0:
                    q0, q1 = q0 * (1 - ps0), q1 * (1 - ps1)
                s = q0 + q1
                q0, q1 = q0 / s, q1 / s
                p0, p1 = 1 - q0, 1 - q1
                s = p0 + p1
                p0, p1 = p0 / s, p1 / s
            mu_l[k + 1] = ps0 * p0 + ps1 * p1
            mu_r[k + 1] = ps0 * (1 - p0) + ps1 * (1 - p1)
            # belief clock: which side the belief favours now
            d = mu_r[k + 1] - mu_l[k + 1]
            sg = 1.0 if d > 0 else (-1.0 if d < 0 else 0.0)
            if sg != 0.0 and sg != bsign:
                if bsign != 0.0:
                    bflip = k + 1
                bsign = sg
        else:
            if k > 0 and not is_start[k]:
                mu_l[k] = mu_l[k - 1]
                mu_r[k] = mu_r[k - 1]
        # ---- run / sustained clocks and choice kernel
        if ch == 1 or ch == -1:
            if ch != last:
                run_start = k
                run_len = 1
                last = ch
            else:
                run_len += 1
            if run_len == SUSTAIN_N:
                committed = run_start
            if ch == 1:
                ckr = (1 - aR) * ckr + aR
                ckl = (1 - aR) * ckl
            else:
                ckr = (1 - aL) * ckr
                ckl = (1 - aL) * ckl + aL
    return ll


def reset_mask(n, starts, reset):
    m = np.zeros(n, np.bool_)
    if reset:
        m[np.asarray(starts, np.int64)] = True
    m[0] = True
    return m


def trial_loglik(x, side, clock, c, r, starts, reset, tau=None, clock2=-1):
    c = np.asarray(c, float)
    t = np.zeros(len(c)) if tau is None else np.asarray(tau, float)
    return _kernel(to_general(x, side), int(clock), int(clock2), c, np.asarray(r, float),
                   reset_mask(len(c), starts, reset), t)


def negloglike(x, side, clock, c, r, starts, reset, tau=None, clock2=-1):
    return float(-np.nansum(trial_loglik(x, side, clock, c, r, starts, reset, tau, clock2)))


def fit(side, clock, c, r, starts, reset, tau=None, n_starts=8, seed=0, extra_x0=None,
        clock2=-1):
    """Bounded multi-start maximum likelihood (L-BFGS-B), as elife_models.fit.
    With clock2 >= 0 the symmetric model has a sixth parameter, kappa2."""
    from scipy.optimize import minimize
    if side:
        lb, ub, x0 = SIDE_LB, SIDE_UB, SIDE_X0
        if clock2 >= 0:
            lb, ub, x0 = np.r_[lb, -0.5, -0.5], np.r_[ub, 0.5, 0.5], np.r_[x0, 0.0, 0.0]
    else:
        lb, ub, x0 = (SYM2_LB, SYM2_UB, SYM2_X0) if clock2 >= 0 else (SYM_LB, SYM_UB, SYM_X0)
    rng = np.random.default_rng(seed)
    draw_ub = np.where(ub > 1, np.minimum(ub, 20.0), ub)
    draw_lb = np.where(lb < 0, lb * 0.1, lb)               # kappa starts near 0
    starts_x = [x0.copy()] + [np.clip(np.asarray(e, float), lb, ub) for e in (extra_x0 or [])]
    while len(starts_x) < n_starts:
        starts_x.append(rng.uniform(draw_lb, np.where(ub > 1, draw_ub, np.where(lb < 0, ub * 0.1, ub))))

    def f(x):
        v = negloglike(x, side, clock, c, r, starts, reset, tau, clock2)
        return v if np.isfinite(v) else 1e12

    res = sorted((minimize(f, s, method="L-BFGS-B", bounds=list(zip(lb, ub)),
                           options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-8})
                  for s in starts_x), key=lambda o: o.fun)
    allv = np.array([o.fun for o in res])
    return {"params": res[0].x, "negloglike": float(res[0].fun),
            "starts_agree": int(np.sum(allv - res[0].fun < 1e-3)), "n_starts": len(res)}


# ---------------------------------------------------------------------------
# Simulator on the exact task (copy of elife_simulate._sim_session, belief branch)
# ---------------------------------------------------------------------------
@njit(cache=True)
def _sim(x, clock_type, clock2, miss, lrand, seed, first_rule):
    HL, HR, aL, aR, beta, bck, kL, kR = x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]
    k2L, k2R = x[8], x[9]
    np.random.seed(seed)
    n = len(miss)
    c = np.full(n, np.nan)
    r = np.full(n, np.nan)
    rule = np.zeros(n)
    tau = np.zeros(n)
    blk = np.zeros(n)
    cur_rule = first_rule
    hits = 0
    crit_met = False
    since_crit = 0
    L = 0
    b = 0
    ckr = ckl = 0.0
    p0 = p1 = 0.5
    mu_l = 0.4
    mu_r = 0.4
    last = 0.0
    run_start = run_len = committed = bflip = 0
    bsign = 0.0
    for t in range(n):
        rule[t] = cur_rule
        blk[t] = b
        tau[t] = since_crit if crit_met else 0.0
        clk = _clock_value(clock_type, t, tau[t], last, run_start, committed, bflip)
        clk2 = 0.0
        if clock2 >= 0:
            clk2 = _clock_value(clock2, t, tau[t], last, run_start, committed, bflip)
        Vr = beta * mu_r + bck * ckr
        Vl = beta * mu_l + bck * ckl
        if last == 1.0:
            Vr -= kR * clk + k2R * clk2
        elif last == -1.0:
            Vl -= kL * clk + k2L * clk2
        pr = 1.0 / (1.0 + np.exp(Vl - Vr))
        if not miss[t]:
            c[t] = 1.0 if np.random.random() < pr else -1.0
            p_side = (0.1 if cur_rule == 1 else 0.7) if c[t] == 1 else (0.7 if cur_rule == 1 else 0.1)
            r[t] = 1.0 if np.random.random() < p_side else 0.0
            high = (c[t] == -1 and cur_rule == 1) or (c[t] == 1 and cur_rule == 2)
            if high and not crit_met:
                hits += 1
                if hits >= 10:
                    crit_met = True
                    since_crit = -1
                    L = lrand[np.random.randint(len(lrand))]
        switch_now = False
        if crit_met:
            since_crit += 1
            if since_crit >= L:
                switch_now = True
        ch = c[t]
        if not np.isnan(ch):
            H = HR if ch == 1 else HL
            p0 = p0 * (1 - H) + 0.5 * H
            p1 = p1 * (1 - H) + 0.5 * H
            s = p0 + p1
            p0, p1 = p0 / s, p1 / s
            if ch == -1:
                l0 = 0.1 if r[t] == 1 else 0.9
                l1 = 0.7 if r[t] == 1 else 0.3
            else:
                l0 = 0.7 if r[t] == 1 else 0.3
                l1 = 0.1 if r[t] == 1 else 0.9
            p0, p1 = p0 * l0, p1 * l1
            s = p0 + p1
            p0, p1 = p0 / s, p1 / s
            mu_l = 0.1 * p0 + 0.7 * p1
            mu_r = 0.7 * p0 + 0.1 * p1
            d = mu_r - mu_l
            sg = 1.0 if d > 0 else (-1.0 if d < 0 else 0.0)
            if sg != 0.0 and sg != bsign:
                if bsign != 0.0:
                    bflip = t + 1
                bsign = sg
            if ch != last:
                run_start = t
                run_len = 1
                last = ch
            else:
                run_len += 1
            if run_len == SUSTAIN_N:
                committed = run_start
            if ch == 1:
                ckr = (1 - aR) * ckr + aR
                ckl = (1 - aR) * ckl
            else:
                ckr = (1 - aL) * ckr
                ckl = (1 - aL) * ckl + aL
        if switch_now:
            cur_rule = 2 if cur_rule == 1 else 1
            hits = 0
            crit_met = False
            since_crit = 0
            b += 1
    return c, r, rule, tau, blk


def simulate_like(x, side, clock, sessions, lrand, seed=0, clock2=-1):
    """Same session lengths and miss pattern as `sessions` (dicts with 'c')."""
    rng = np.random.default_rng(seed)
    g = to_general(x, side)
    out = []
    for s in sessions:
        c, r, rule, tau, blk = _sim(g, int(clock), int(clock2), np.isnan(s["c"]),
                                    np.asarray(lrand, np.int64),
                                    int(rng.integers(2 ** 31 - 1)), int(rng.integers(1, 3)))
        out.append({"c": c, "r": r, "rule": rule, "tau": tau, "block_idx": blk})
    return out


def check_against_elife():
    """kappa = 0 must reproduce elife_models / elife_simulate exactly."""
    import elife_models as em
    import elife_simulate as es
    rng = np.random.default_rng(1)
    lr = rng.integers(5, 30, 300)
    p6 = [0.25, 0.4, 0.45, 0.5, 1.4, 2.6]
    s1 = es.simulate_session("belief_CK_bilateral", p6, np.r_[np.zeros(500, bool), np.ones(5, bool),
                                                              np.zeros(300, bool)], lr, 3)
    g = np.r_[p6, 0.0, 0.0, 0.0, 0.0]
    c, r, *_ = _sim(g, 2, 3, np.r_[np.zeros(500, bool), np.ones(5, bool), np.zeros(300, bool)],
                    lr.astype(np.int64), 3, 1)
    same_sim = np.array_equal(np.nan_to_num(s1["c"], nan=9), np.nan_to_num(c, nan=9))
    out = {"sim_identical": same_sim}
    for clock in range(4):
        a = em.negloglike("belief_CK_bilateral", p6, c, r, [0], False)
        b = negloglike(g, True, clock, c, r, [0], False, tau=s1["tau"], clock2=(clock + 1) % 4)
        out[f"nll_diff_clock{clock}"] = abs(a - b)
    return out


# ---------------------------------------------------------------------------
# Trial-by-trial latents (for neural analyses)
# ---------------------------------------------------------------------------
@njit(cache=True)
def _latents(x, c, r, is_start):
    """Latents known before the choice on each trial, with the same updates as
    _kernel (exact Bayes, choice kernel, clocks):
      run    : trials since the mouse's own last switch (0 before the first choice)
      ckpull : CK(last chosen side) - CK(other side)  (pull towards repeating)
      flip   : trials since the belief about the better side last flipped
      belief : mu(right) - mu(left) before the choice (NaN where undefined)"""
    HL, HR, aL, aR = x[0], x[1], x[2], x[3]
    n = len(c)
    run = np.zeros(n)
    ckpull = np.zeros(n)
    flip = np.zeros(n)
    bel = np.full(n, np.nan)
    ps0, ps1 = 0.1, 0.7
    pr0 = pr1 = 0.5
    p0 = p1 = 0.5
    mu_l = np.full(n + 1, np.nan)
    mu_r = np.full(n + 1, np.nan)
    ckr = ckl = 0.0
    last = 0.0
    run_start = bflip = 0
    bsign = 0.0
    for k in range(n):
        if is_start[k]:
            p0, p1 = pr0, pr1
            ckr = ckl = 0.0
            mu_l[k] = np.nan
            mu_r[k] = np.nan
            last = 0.0
            run_start = bflip = k
            bsign = 0.0
        run[k] = float(k - run_start) if last != 0.0 else 0.0
        flip[k] = float(k - bflip)
        if last == 1.0:
            ckpull[k] = ckr - ckl
        elif last == -1.0:
            ckpull[k] = ckl - ckr
        bel[k] = mu_r[k] - mu_l[k]
        ch, out = c[k], r[k]
        if not np.isnan(ch) and not np.isnan(out):
            if ch == 1:
                H = HR
                q0, q1 = 1 - p0, 1 - p1
                q0 = q0 * (1 - H) + pr0 * H
                q1 = q1 * (1 - H) + pr1 * H
                s = q0 + q1
                q0, q1 = q0 / s, q1 / s
                p0, p1 = 1 - q0, 1 - q1
            else:
                H = HL
                p0 = p0 * (1 - H) + pr0 * H
                p1 = p1 * (1 - H) + pr1 * H
            s = p0 + p1
            p0, p1 = p0 / s, p1 / s
            if ch == -1:
                if out == 1:
                    p0, p1 = p0 * ps0, p1 * ps1
                elif out == 0:
                    p0, p1 = p0 * (1 - ps0), p1 * (1 - ps1)
                s = p0 + p1
                p0, p1 = p0 / s, p1 / s
            else:
                q0, q1 = 1 - p0, 1 - p1
                if out == 1:
                    q0, q1 = q0 * ps0, q1 * ps1
                elif out == 0:
                    q0, q1 = q0 * (1 - ps0), q1 * (1 - ps1)
                s = q0 + q1
                q0, q1 = q0 / s, q1 / s
                p0, p1 = 1 - q0, 1 - q1
                s = p0 + p1
                p0, p1 = p0 / s, p1 / s
            mu_l[k + 1] = ps0 * p0 + ps1 * p1
            mu_r[k + 1] = ps0 * (1 - p0) + ps1 * (1 - p1)
            d = mu_r[k + 1] - mu_l[k + 1]
            sg = 1.0 if d > 0 else (-1.0 if d < 0 else 0.0)
            if sg != 0.0 and sg != bsign:
                if bsign != 0.0:
                    bflip = k + 1
                bsign = sg
        else:
            if k > 0 and not is_start[k]:
                mu_l[k] = mu_l[k - 1]
                mu_r[k] = mu_r[k - 1]
        if ch == 1 or ch == -1:
            if ch != last:
                run_start = k
                last = ch
            if ch == 1:
                ckr = (1 - aR) * ckr + aR
                ckl = (1 - aR) * ckl
            else:
                ckr = (1 - aL) * ckr
                ckl = (1 - aL) * ckl + aL
    return run, ckpull, flip, bel


def latents(x, side, c, r):
    """Latents of one session (dict of arrays, one value per trial)."""
    c = np.asarray(c, float)
    run, ckpull, flip, bel = _latents(to_general(x, side), c, np.asarray(r, float),
                                      reset_mask(len(c), [0], True))
    return {"run": run, "ckpull": ckpull, "flip": flip, "belief": bel}
