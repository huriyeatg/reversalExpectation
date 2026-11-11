"""
lesion_session_fits.py
======================
Per-session fits of belief_CK_bilateral for the lesion cohort (the
"per-session" panels B, D, F, H of eLife Figure 4; bandit_fittingPerSession.m),
with statistics that use the ANIMAL as the unit.

The eLife per-session panels compared ~140-190 sessions from 9 mice with
rank-sum / signed-rank tests, treating sessions as independent replicates.
Here every session is still fitted on its own (same model, bounds and initial
values as bandit_fittingPerSession.m), and the session values are shown as in
the paper, but each test uses one value per animal: the median of that
animal's session parameters in each phase. The session-level tests of the
paper are also computed, for the log only, to show how much they inflate
significance.

Sides are oriented to the lesion as in flipLesionSideFittingParameters.m
(see lesion_model_fits.orient).

Outputs (analysis/lesion/):
  step2_session_fits.csv     one row per session (raw and oriented parameters)
  step2_session_tests.csv    animal-level tests on per-animal session medians
Log: analysis/lesion_step02_sessions.log

Run from reversalExpectation_py (revExp env, numba required):
    python -X utf8 behavior/lesion/lesion_session_fits.py > analysis/lesion_step02_sessions.log 2>&1
Resumable: finished sessions are cached in analysis/lesion/step2_session_cache.csv.
"""

from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ranksums, wilcoxon

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lesion_model_fits as lmfit       # noqa: E402  (load_sessions, orient, em, lmf)

em, lmf = lmfit.em, lmfit.lmf
OUT_DIR = lmfit.OUT_DIR
CACHE = OUT_DIR / "step2_session_cache.csv"
M6 = lmfit.M6
PARAMS = ["H_contra", "H_lesion", "aK_contra", "aK_lesion", "beta_sum", "beta_ratio",
          "H_mean", "aK_mean"]


def fit_session(args):
    """Fit one session on its own (no concatenation, single sequence)."""
    info, s, n_starts = args
    c, r = s["c"], s["r"]
    o = em.fit(M6, c, r, [0], False, literal=True, n_starts=n_starts, seed=0)
    row = {**info, "session": s["session"], "date": s["date"],
           "n_responded": int(np.sum(~np.isnan(c))), "negloglike": o["negloglike"],
           "starts_agree": o["starts_agree"]}
    row.update({f"par_{l}": v for l, v in zip(em.MODELS[M6].labels, o["params"])})
    row.update(lmfit.orient(o["params"], info["lesion_side"]))
    return row


def animal_tests(ses: pd.DataFrame) -> pd.DataFrame:
    """Tests on per-animal medians of session parameters (unilateral mice)."""
    uni = ses[ses["group"] == "unilateral"]
    med = uni.groupby(["animal", "phase"])[PARAMS].median().unstack("phase")
    rows = []
    for p in PARAMS:
        d = (med[(p, "post")] - med[(p, "pre")]).to_numpy()
        rows.append({"test": f"{p}: post - pre", "n_animals": len(d),
                     "pre_mean": med[(p, "pre")].mean(), "post_mean": med[(p, "post")].mean(),
                     "mean": np.mean(d), "n_pos": int((d > 0).sum()),
                     "p_animal": lmf.signflip_p(d)})
    for p in ["H", "aK"]:
        for ph in ["pre", "post"]:
            d = (med[(f"{p}_contra", ph)] - med[(f"{p}_lesion", ph)]).to_numpy()
            rows.append({"test": f"{p}: contra - lesion [{ph}]", "n_animals": len(d),
                         "mean": np.mean(d), "n_pos": int((d > 0).sum()),
                         "p_animal": lmf.signflip_p(d)})
    return pd.DataFrame(rows)


def session_level_tests(ses: pd.DataFrame) -> pd.DataFrame:
    """The eLife session-level tests (sessions as replicates), for comparison only."""
    uni = ses[ses["group"] == "unilateral"]
    pre, post = uni[uni["phase"] == "pre"], uni[uni["phase"] == "post"]
    rows = []
    for p in PARAMS:
        rows.append({"test": f"{p}: post vs pre (rank-sum)", "n_pre": len(pre),
                     "n_post": len(post), "p_session": ranksums(post[p], pre[p]).pvalue})
    for p in ["H", "aK"]:
        rows.append({"test": f"{p}: contra vs lesion [post] (rank-sum)",
                     "p_session": ranksums(post[f"{p}_contra"], post[f"{p}_lesion"]).pvalue})
        rows.append({"test": f"{p}: contra vs lesion [post] (signed-rank)",
                     "p_session": wilcoxon(post[f"{p}_contra"], post[f"{p}_lesion"]).pvalue})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--n-starts", type=int, default=10)
    args = ap.parse_args()

    jobs, _ = lmfit.load_sessions()
    done = pd.read_csv(CACHE, dtype={"animal": str}) if CACHE.exists() else pd.DataFrame()
    done_ids = set(done["session"]) if len(done) else set()
    todo = [(info, s, args.n_starts) for info, sess in jobs.values() for s in sess
            if s["session"] not in done_ids]
    print(f"{sum(len(v[1]) for v in jobs.values())} sessions, {len(todo)} to fit", flush=True)

    if todo:
        em.fit(M6, todo[0][1]["c"][:300], todo[0][1]["r"][:300], [0], False, n_starts=1)
        with Pool(args.n_jobs) as pool:
            # write in chunks so an interrupted run keeps its progress
            for i in range(0, len(todo), 20):
                rows = pool.map(fit_session, todo[i:i + 20])
                chunk = pd.DataFrame(rows)
                chunk.to_csv(CACHE, mode="a", header=not CACHE.exists(), index=False)
                print(f"  {min(i + 20, len(todo))}/{len(todo)}", flush=True)

    ses = pd.read_csv(CACHE, dtype={"animal": str})
    ses.to_csv(OUT_DIR / "step2_session_fits.csv", index=False)
    at = animal_tests(ses)
    at.to_csv(OUT_DIR / "step2_session_tests.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n=== Sessions fitted per group x phase ===")
    print(ses.groupby(["group", "phase"]).size().to_string())
    print(f"  restarts reaching best optimum: median {ses['starts_agree'].median():.0f}/"
          f"{args.n_starts}, min {ses['starts_agree'].min()}")
    print("\n=== Unilateral, animal-level tests on per-animal session medians (n = 9) ===")
    print(at.round(4).to_string(index=False))
    print("\n=== For comparison: eLife-style session-level tests (sessions as replicates) ===")
    print(session_level_tests(ses).round(5).to_string(index=False))


if __name__ == "__main__":
    main()
