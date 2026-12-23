"""
make_all.py
===========
Regenerate every paper figure (SVG) into reversalExpectation_py/paper_figures/.
Each script only reads saved results; nothing is refitted.

Usage (from reversalExpectation_py/):
    python paper/make_all.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import make_fig4_lesion     # noqa: E402
import make_supp_lesion_controls  # noqa: E402
import make_explore_lesion_vhr  # noqa: E402
import make_explore_ck_mechanism  # noqa: E402
import make_explore_elapsed_time  # noqa: E402
import make_explore_clock_models  # noqa: E402
import make_explore_ne_clock  # noqa: E402
import make_explore_glmhmm_vs_run  # noqa: E402
import make_explore_persistence_components  # noqa: E402
import make_explore_lesion_persistence  # noqa: E402
import make_explore_lesion_three_timescales  # noqa: E402
import make_explore_lesion_bias_vs_persistence  # noqa: E402
import make_fig_ne_precue   # noqa: E402
import make_supp_glmhmm     # noqa: E402

SCRIPTS = [make_supp_glmhmm, make_fig_ne_precue, make_fig4_lesion, make_supp_lesion_controls, make_explore_lesion_vhr, make_explore_ck_mechanism, make_explore_elapsed_time, make_explore_clock_models, make_explore_ne_clock, make_explore_glmhmm_vs_run, make_explore_persistence_components, make_explore_lesion_persistence, make_explore_lesion_three_timescales, make_explore_lesion_bias_vs_persistence]

if __name__ == "__main__":
    for mod in SCRIPTS:
        print(f"[{mod.__name__}]")
        mod.main()
