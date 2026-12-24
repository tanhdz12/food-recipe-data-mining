"""Run independent jobs in a few processes. One BLAS thread each, so the machine stays usable."""
import os
import time

from joblib import Parallel, delayed

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
N_JOBS = int(os.environ.get("FOOD_JOBS", min(6, max(1, (os.cpu_count() or 2) // 2))))


def run(jobs):
    """jobs: list of (function, args). Results keep the order of the list."""
    t = time.time()
    out = Parallel(n_jobs=min(N_JOBS, len(jobs)), batch_size=1)(delayed(f)(*a) for f, a in jobs)
    print(f"{len(jobs)} jobs in {time.time() - t:.0f} s")
    return out
