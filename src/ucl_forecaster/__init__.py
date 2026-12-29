"""UCL Forecaster: who wins the 2026/27 Champions League, and how sure are we?"""

import os

# The matrices here are small. One thread each is faster, because the seasons already run in
# parallel. This has to happen before NumPy is imported.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

__version__ = "2.0.0"
