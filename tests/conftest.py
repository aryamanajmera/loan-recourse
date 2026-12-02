"""Shared setup. These tests need no Kaggle data: they use the trained models in models/
and the made up applicants in src/examples.py, so they run anywhere, including on GitHub."""
import pytest

from src.config import MODEL_NAMES
from src.examples import EXAMPLES, to_frame
from src.recourse import load_meta, load_model, make_explainer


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
