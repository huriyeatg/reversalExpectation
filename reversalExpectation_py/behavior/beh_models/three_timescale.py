"""
three_timescale.py
==================
GLM-HMM with three timescales of choice persistence:
  - slow modes (n_slow = 1 or 2; session-level), which shift the baseline
    choice bias and the previous-choice weight (persistence) only;
  - fast engaged / disengaged states (2), with their own GLM weights;
  - run-length dependence: one weight per run-length bin inside each fast
    state's GLM (glmhmm_run_persistence.add_run_features 'bins').
Joint state k = n_fast * m + f (slow mode m, fast state f); transitions
P = kron(P_slow, P_fast), so the expected complete log-likelihood separates
and both factors have closed-form M-steps (optional Dirichlet prior on
P_fast). Slow mode 0 is the reference (no shift); mode 1 adds
shift = [d_bias, d_prev] to the logit (d_prev multiplies the signed previous
choice). Emission weights are MAP with a N(0, sigma^2) prior, as in
glmhmm_regularization.

fit(...) estimates any subset of {W_fast, shift, P_slow, P_fast}; the rest are
held at their given values. Used by
  - glmhmm_run_persistence.py part "three": reference fit on the 31 naive mice
    and 5-fold session CV;
  - lesion/lesion_three_timescale.py: per mouse x phase fits with the slow
    component fixed at the naive reference.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit

SIGMA = 1.0
MAX_ITERS, TOL = 300, 1e-7


def _wlogistic(X, y, w, offset, w0, sigma=SIGMA):
    """argmax sum w * log P(y | X b + offset) - ||b||^2 / (2 sigma^2)."""
    def f(b):
        z = X @ b + offset
        ll = w * (y * log_expit(z) + (1 - y) * log_expit(-z))
        g = X.T @ (w * (y - expit(z)))
        return -(ll.sum() - 0.5 * b @ b / sigma ** 2), -(g - b / sigma ** 2)
    return minimize(f, w0, jac=True, method="L-BFGS-B").x


class Model:
    def __init__(self, W, shift, P_slow, P_fast, pi0, prev_cols=(1,)):
        self.W = np.asarray(W, float)                 # (n_fast, D)
        self.shift = np.asarray(shift, float)         # (n_slow, 2); row 0 = 0
        self.P_slow = np.asarray(P_slow, float)
        self.P_fast = np.asarray(P_fast, float)
        self.pi0 = np.asarray(pi0, float)             # (n_slow * n_fast,)
        self.prev_cols = list(prev_cols)              # columns summing to the signed previous choice

    @property
    def P(self):
        return np.kron(self.P_slow, self.P_fast)

    def copy(self):
        return Model(self.W.copy(), self.shift.copy(), self.P_slow.copy(), self.P_fast.copy(),
                     self.pi0.copy(), self.prev_cols)

    def logits(self, b):
        """(S, T, K) logit of choosing right in each joint state."""
        base = b.X @ self.W.T                                         # (S, T, n_fast)
        prev = b.X[:, :, self.prev_cols].sum(-1)
        sh = self.shift[:, 0][None, None] + self.shift[:, 1][None, None] * prev[..., None]   # (S, T, n_slow)
        return (sh[..., :, None] + base[..., None, :]).reshape(*b.X.shape[:2], -1)


def emission_lik(b, model):
    z = model.logits(b)
    lik = np.where(b.y[..., None] == 1, expit(z), expit(-z))
    lik[~b.obs] = 1.0
    return lik


def forward_backward(b, model, need_posteriors=True):
    """As glmhmm_regularization.forward_backward, with this model's emissions."""
    lik = emission_lik(b, model); P = model.P
    S, T, K = lik.shape
    alpha = np.empty((S, T, K)); scale = np.empty((S, T))
    prior = np.broadcast_to(model.pi0, (S, K)).copy()
    for t in range(T):
        a = prior * lik[:, t]
        scale[:, t] = a.sum(1)
        alpha[:, t] = a / scale[:, t, None]
        prior = alpha[:, t] @ P
    ll = float(np.log(scale[b.valid]).sum())
    if not need_posteriors:
        return ll, None, None
    beta = np.ones((S, T, K)); xi = np.zeros((K, K))
    for t in range(T - 2, -1, -1):
        lb = lik[:, t + 1] * beta[:, t + 1]
        beta[:, t] = (lb @ P.T) / scale[:, t + 1, None]
        m = b.valid[:, t + 1]
        if m.any():
            xi += (alpha[m, t][:, :, None] * P[None] * lb[m][:, None, :] / scale[m, t + 1][:, None, None]).sum(0)
    gamma = alpha * beta
    gamma /= gamma.sum(2, keepdims=True)
    return ll, gamma, xi


def log_prior(model):
    return float(-0.5 * ((model.W ** 2).sum() + (model.shift ** 2).sum()) / SIGMA ** 2)


def fit(b, init: Model, free=("W", "shift", "P_slow", "P_fast"), fast_prior=None):
    """EM. free: parameters estimated. fast_prior: (n_fast, n_fast) Dirichlet
    pseudo-counts added to the expected fast transition counts."""
    m = init.copy()
    n_slow, n_fast = m.P_slow.shape[0], m.P_fast.shape[0]
    Xo, yo = b.X[b.obs], b.y[b.obs]
    prev_o = Xo[:, m.prev_cols].sum(1)
    Z = np.column_stack([np.ones(len(yo)), prev_o])
    prev_lp = -np.inf
    for it in range(MAX_ITERS):
        ll, gamma, xi = forward_backward(b, m)
        lp = (ll + log_prior(m)) / b.n_obs
        if lp - prev_lp < TOL:
            break
        prev_lp = lp
        g = gamma[b.obs].reshape(-1, n_slow, n_fast)                       # (N, slow, fast)
        m.pi0 = gamma[:, 0].sum(0); m.pi0 /= m.pi0.sum()
        x4 = xi.reshape(n_slow, n_fast, n_slow, n_fast)
        if "P_slow" in free and n_slow > 1:
            c = x4.sum((1, 3)); m.P_slow = c / c.sum(1, keepdims=True)
        if "P_fast" in free:
            c = x4.sum((0, 2)) + (0 if fast_prior is None else fast_prior)
            m.P_fast = c / c.sum(1, keepdims=True)
        if "W" in free:
            for f in range(n_fast):
                X2 = np.vstack([Xo] * n_slow); y2 = np.concatenate([yo] * n_slow)
                off = np.concatenate([m.shift[s, 0] + m.shift[s, 1] * prev_o for s in range(n_slow)])
                w2 = np.concatenate([g[:, s, f] for s in range(n_slow)])
                m.W[f] = _wlogistic(X2, y2, w2, off, m.W[f])
        if "shift" in free and n_slow > 1:
            for s in range(1, n_slow):
                Z2 = np.vstack([Z] * n_fast); y2 = np.concatenate([yo] * n_fast)
                off = np.concatenate([Xo @ m.W[f] for f in range(n_fast)])
                w2 = np.concatenate([g[:, s, f] for f in range(n_fast)])
                m.shift[s] = _wlogistic(Z2, y2, w2, off, m.shift[s])
    ll, gamma, _ = forward_backward(b, m)
    order = np.argsort(-m.W[:, m.prev_cols].sum(1))                          # fast state 0 = engaged
    if not np.array_equal(order, np.arange(n_fast)):
        m.W = m.W[order]; m.P_fast = m.P_fast[np.ix_(order, order)]
        perm = np.array([n_fast * s + f for s in range(n_slow) for f in order])
        m.pi0 = m.pi0[perm]; gamma = gamma[..., perm]
    g = gamma[b.obs].reshape(-1, n_slow, n_fast)
    return {"model": m, "ll": ll, "logpost": ll + log_prior(m), "n_iters": it,
            "occ_slow": g.sum(2).mean(0), "occ_fast": g.sum(1).mean(0)}


def fit_restarts(b, init: Model, n_restarts=3, seed=0, noise=0.2, **kw):
    """Restart 0 from init, the others with noise on the weights (and shift if estimated)."""
    rng = np.random.default_rng(seed); fits = []
    for k in range(n_restarts):
        m0 = init.copy()
        if k:
            m0.W = m0.W + rng.normal(0, noise, m0.W.shape)
            if "shift" in kw.get("free", ("shift",)) and m0.shift.shape[0] > 1:
                m0.shift[1:] += rng.normal(0, noise, m0.shift[1:].shape)
        fits.append(fit(b, m0, **kw))
    best = max(fits, key=lambda f: f["logpost"])
    best["agree"] = int(sum(abs(f["logpost"] - best["logpost"]) / b.n_obs < 1e-4 for f in fits))
    return best


def heldout_ll(b, model):
    return forward_backward(b, model, need_posteriors=False)[0]


def to_json(m: Model) -> dict:
    return {"W": m.W.tolist(), "shift": m.shift.tolist(), "P_slow": m.P_slow.tolist(),
            "P_fast": m.P_fast.tolist(), "pi0": m.pi0.tolist(), "prev_cols": m.prev_cols}


def from_json(d: dict) -> Model:
    return Model(d["W"], d["shift"], d["P_slow"], d["P_fast"], d["pi0"], d.get("prev_cols", [1]))
