"""Shared setup. These tests need no Kaggle data: they use the trained models in models/
and the made up applicants in src/examples.py, so they run anywhere, including on GitHub."""
import pandas as pd
import pytest

from helpers import NO_WAY_OUT, NOTHING_TO_CHANGE, made_up_applicants
from src.config import MODEL_NAMES
from src.examples import EXAMPLES, to_frame
from src.recourse import make_explainer
from src.shared import load_meta, load_model


@pytest.fixture(scope="session")
def meta():
    return load_meta()


@pytest.fixture(scope="session")
def models():
    return {name: load_model(name) for name in MODEL_NAMES}


@pytest.fixture(scope="session")
def explainers(models, meta):
    return {name: make_explainer(model, meta) for name, model in models.items()}


@pytest.fixture(scope="session")
def declined():
    """An applicant every model declines but can still give suggestions to."""
    return to_frame(EXAMPLES["Maxed out cards"])


@pytest.fixture
def several():
    """Six applicants in one frame, with an index that is deliberately not 0 to 5."""
    rows = [*EXAMPLES.values(), NO_WAY_OUT, NOTHING_TO_CHANGE]
    frame = pd.concat([to_frame(values) for values in rows])
    frame.index = [50, 10, 40, 20, 60, 30]
    return frame


@pytest.fixture
def crowd():
    """300 made up applicants."""
    return made_up_applicants(300)
