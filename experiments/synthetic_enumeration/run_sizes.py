"""The synthetic enumeration benchmark at other codebook sizes (Supp Fig S1b,c).

Everything except the codebook size is imported from benchmark.py: the same 20 pools, four noise
channels, three error rates, exact accuracies, optimizer settings and hypervolume ratio.
Size 10 is not rerun; make_size_figure.py takes it from conditions.csv.

Writes size_<m>.csv to the config's outdir, one row per condition (same columns as conditions.csv),
for each size in the config's `sizes`.

This is the script that produced the paper's tables (as run 2026-12-27), changed only to take the
output folder, the number of processes, the pools and the sizes from the config file.

Usage: python run_sizes.py --config config.yaml
"""
import itertools
import time
from multiprocessing import Pool

import benchmark as B  # the script's own folder is on sys.path; also sets one BLAS thread per process
import numpy as np
import pandas as pd


def set_size(m):
    B.M = m
    B.CODEBOOKS = np.array(list(itertools.combinations(range(B.N), m)), dtype=np.int16)


if __name__ == "__main__":
    outdir, procs, pools, sizes = B.read_config()
    jobs = [(p, c, r) for p in pools for c in B.CHANNELS for r in B.RATES]
    for m in sizes:
        t0 = time.time()
        with Pool(procs, initializer=set_size, initargs=(m,)) as pool:
            rows = [row for row, _ in pool.map(B.run, jobs, chunksize=1)]
        pd.DataFrame(rows).to_csv(outdir / f"size_{m}.csv", index=False)
        print(f"size {m}: {len(rows)} conditions in {time.time() - t0:.0f} s", flush=True)
