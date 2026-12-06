"""The grid search has to run without DiCE, because the API serves it and DiCE will not be
installed there. conftest.py loads DiCE for the other tests, so this one runs the search
in a fresh Python process and looks at what that process imported."""
import subprocess
import sys

from src.config import ROOT

RUN_THE_SEARCH = """
import sys
sys.path.insert(0, "tests")
from helpers import NO_WAY_OUT
from src.examples import EXAMPLES, to_frame
from src.search import card_names, lowest_risk, obeys_rules, suggest
from src.shared import load_meta, load_model, p_default

meta = load_meta()
for name, cutoff in meta["thresholds"].items():
    model = load_model(name)
    obeys_rules(model)
    for values in [*EXAMPLES.values(), NO_WAY_OUT]:
        applicant = to_frame(values)
        if p_default(model, applicant)[0] >= cutoff:
            shown = suggest(model, cutoff, meta, None, applicant)
            card_names(shown["distance"], shown["effort"])
            lowest_risk(model, applicant)

print(sorted(module for module in sys.modules
             if module.split(".")[0] in ("dice_ml", "raiutils") or module == "src.recourse"))
"""


def test_the_search_runs_without_loading_dice():
    """Every model on the app's examples and on NO_WAY_OUT, called the way the app calls the
    search. That covers applicants with and without options and the early stop when the
    proof says nothing exists."""
    done = subprocess.run([sys.executable, "-c", RUN_THE_SEARCH], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]", f"the search loaded {done.stdout.strip()}"
