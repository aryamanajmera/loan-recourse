"""The service uvicorn runs:  python -m uvicorn api.main:app

Settings come from environment variables. See Settings.from_env in api/service.py.
"""
import os

# One thread for the models, set before NumPy and XGBoost load. On a small server more threads
# cost XGBoost more CPU time, not less. One thread also means every score is computed the same way.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

from .service import Settings, create_app  # noqa: E402  (the threads have to be set first)

app = create_app(Settings.from_env())
