"""
Vendored copies of the two things this tool used to import from sAMPle.

The Expression Wizard was extracted from the sAMPle repository, where it imported the N-end rule
half-life table and the conda-environment probe from ``sample.peptide_predictors``. Both are
reproduced here verbatim so the tool stands alone.

**The half-life table is a published constant, not a shared implementation.** It is Bachmair,
Finley & Varshavsky (1986) as tabulated by ExPASy ProtParam. A copy cannot drift from the source
it transcribes without one of the two being simply wrong, so duplicating it is safe in a way that
duplicating logic would not be.
"""
import logging
import os
import shutil
import subprocess
from typing import Dict, List, Optional

logger = logging.getLogger("sample.expression_halflife")

#: Conda environment probed when a caller names none. The wizard's own sub-tools (ViennaRNA,
#: MPEPE) each pass their own, so this is only a fallback.
DEFAULT_TOOL_ENV: str = os.environ.get("EXPRESSION_WIZARD_TOOL_ENV", "expression-wizard")


N_END_RULE_HALF_LIFE: Dict[str, Dict[str, float]] = {
    # residue: {mammalian (h), yeast (h), e_coli (h)}
    "A": {"mammalian": 4.4, "yeast": 20.0, "e_coli": 10.0},
    "R": {"mammalian": 1.0, "yeast": 0.033, "e_coli": 0.033},
    "N": {"mammalian": 1.4, "yeast": 0.05, "e_coli": 10.0},
    "D": {"mammalian": 1.1, "yeast": 0.05, "e_coli": 10.0},
    "C": {"mammalian": 1.2, "yeast": 20.0, "e_coli": 10.0},
    "Q": {"mammalian": 0.8, "yeast": 0.167, "e_coli": 10.0},
    "E": {"mammalian": 1.0, "yeast": 0.5, "e_coli": 10.0},
    "G": {"mammalian": 30.0, "yeast": 20.0, "e_coli": 10.0},
    "H": {"mammalian": 3.5, "yeast": 10.0, "e_coli": 10.0},
    "I": {"mammalian": 20.0, "yeast": 30.0, "e_coli": 10.0},
    "L": {"mammalian": 5.5, "yeast": 3.0, "e_coli": 0.033},
    "K": {"mammalian": 1.3, "yeast": 0.033, "e_coli": 0.033},
    "M": {"mammalian": 30.0, "yeast": 20.0, "e_coli": 10.0},
    "F": {"mammalian": 1.1, "yeast": 3.0, "e_coli": 0.033},
    "P": {"mammalian": 20.0, "yeast": 20.0, "e_coli": 10.0},
    "S": {"mammalian": 1.9, "yeast": 20.0, "e_coli": 10.0},
    "T": {"mammalian": 7.2, "yeast": 20.0, "e_coli": 10.0},
    "W": {"mammalian": 2.8, "yeast": 3.0, "e_coli": 0.033},
    "Y": {"mammalian": 2.8, "yeast": 10.0, "e_coli": 2.0},
    "V": {"mammalian": 100.0, "yeast": 20.0, "e_coli": 10.0},
}


def predictor_command(executable: str, env: Optional[str] = None) -> Optional[List[str]]:
    """
    Builds the command used to invoke a predictor, preferring its isolated environment.

    :param executable: The tool's entry-point name.
    :param env: The conda environment the tool lives in. Each predictor pins its OWN environment
        (macrel, AMPlify and AntiCP2 each need a scikit-learn/numpy pin that would fight the others
        in a shared env), so this is per-tool rather than one global predictors environment. Falls
        back to :data:`DEFAULT_TOOL_ENV` when omitted.
    :returns: The argv prefix to run it with, or ``None`` when the tool cannot be found in either
        its environment or on ``PATH``.
    """
    # The executable must be shown to EXIST, not merely be plausible. Returning a `conda run`
    # command just because the environment exists reported every adapter as available -- including
    # tools that were never installed -- so the availability map claimed predictions that would
    # have failed at call time, which is worse than reporting the tool as missing.
    env = env or DEFAULT_TOOL_ENV
    for env_root in (os.environ.get("CONDA_ENVS_PATH"),
                     os.path.join(os.path.expanduser("~"), "miniconda3", "envs"),
                     os.path.join(os.path.expanduser("~"), "anaconda3", "envs")):
        if not env_root:
            continue
        candidate = os.path.join(env_root, env, "bin", executable)
        if os.path.exists(candidate):
            return [candidate]
    if shutil.which(executable):
        return [shutil.which(executable)]
    return None
