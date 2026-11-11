"""
make_supp_glmhmm.py
===================
Supplementary figures validating the GLM-HMM (primary spec: K = 2, prior
sigma = 1). Reuses the plotting functions of
behavior/beh_models/glmhmm_model_selection_figures.py, so the paper version
and the working version can never drift apart; only the style and the output
format change.

  supp_glmhmm_kselection.svg   Why K = 2 (held-out LL, K = 1..4; fit stability)
  supp_glmhmm_lapse.svg        GLM-HMM vs. single-strategy lapse models

Inputs (no refitting):
    analysis/glmhmm_kselection_cv/{checkpoint.csv, cv_per_fold.csv}
    analysis/glmhmm_lapse_comparison/{cv_per_animal.csv, cv_per_fold.csv}

Usage (from reversalExpectation_py/):
    python paper/make_supp_glmhmm.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "behavior" / "beh_models"))

import figstyle as fs                          # noqa: E402
import glmhmm_model_selection_figures as msf   # noqa: E402  (sets its own rcParams on import)


def main() -> None:
    # Apply the paper style AFTER importing msf, so it overrides msf's defaults
    fs.apply_style()
    fs.OUT_DIR.mkdir(parents=True, exist_ok=True)

    msf.figure_kselection(msf.KSEL_DIR, fs.OUT_DIR, formats=("svg",),
                          name="supp_glmhmm_kselection",
                          figsize=(fs.mm(fs.DOUBLE_COL_MM), fs.mm(60)))
    print("  wrote paper_figures/supp_glmhmm_kselection.svg")

    msf.figure_glm_versions(msf.LAPSE_DIR, fs.OUT_DIR, formats=("svg",),
                            name="supp_glmhmm_lapse",
                            figsize=(fs.mm(fs.DOUBLE_COL_MM), fs.mm(66)))
    print("  wrote paper_figures/supp_glmhmm_lapse.svg")


if __name__ == "__main__":
    main()
