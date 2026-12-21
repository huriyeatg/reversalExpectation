"""
belief_clock_neuromod_fit.py
============================
Pooled fit of the history model (belief-CK + run clock, belief_clock.py) on the
imaging cohort's own behaviour, for the trial-by-trial latents used in the NE /
ACh pre-cue analysis (neuromodulator_state_baseline.py --specs precue_clock).

Same session selection as belief_vhr_neuromod.py (phase 31, > 100 responded
trials, >= 4 switches; behaviour of every imaging animal, including 19303, whose
neural data are excluded elsewhere). One parameter set for the whole cohort
(NE and ACh mice together), every session starting from the initial latent
state ("reset" scheme), as for the belief_vhr latents: per-animal parameters
are not used because they are unreliable in this cohort.

Output: analysis/belief_clock_neuromod_params.csv (H, beta, alpha_ck, beta_ck,
kappa, plus the fit summary); also per-cohort fits for reference.
Run from reversalExpectation_py:
    python -X utf8 behavior/beh_models/belief_clock_neuromod_fit.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import belief_clock as bc                                        # noqa: E402
from behavior.beh_models.belief_vhr_neuromod import load_tables   # noqa: E402

OUT = ROOT / "analysis" / "belief_clock_neuromod_params.csv"


def build(df: pd.DataFrame):
    """Concatenate sessions (reset scheme). Returns c, r, starts."""
    cs, rs, starts, n = [], [], [], 0
    for _, d in df.groupby(["animal", "session_file"], sort=False):
        d = d.sort_values("trial_idx")
        starts.append(n)
        cs.append(d["choice"].to_numpy(float))
        rs.append(d["rewarded"].to_numpy(float))
        n += len(d)
    return np.concatenate(cs), np.concatenate(rs), np.asarray(starts)


def main():
    df = load_tables()
    rows = []
    for label, sub in [("all", df)] + [(k, g) for k, g in df.groupby("cohort")]:
        c, r, st = build(sub)
        o = bc.fit(False, bc.RUN, c, r, st, True, None, n_starts=8, seed=0)
        rows.append({"cohort": label, "n_sessions": len(st), "n_animals": sub["animal"].nunique(),
                     **dict(zip(bc.SYM_LABELS, o["params"])), "negloglike": o["negloglike"],
                     "starts_agree": o["starts_agree"]})
        print(f"[{label}] " + ", ".join(f"{k}={v:.4f}" for k, v in zip(bc.SYM_LABELS, o["params"]))
              + f"  ({len(st)} sessions, restarts agreeing {o['starts_agree']}/8)", flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
