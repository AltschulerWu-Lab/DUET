"""The classic greedy rule on the synthetic enumeration benchmark (medians quoted in the Methods).

Candidates are considered in descending order of score, and one is accepted if its distance from every
accepted codeword is at least a cutoff (Conway and Sloane 1986; Sivanandan et al.). Every distinct pairwise
distance in the pool is tried as the cutoff. A cutoff that accepts fewer than M codewords gives no codebook.

Reads fronts.pkl and conditions.csv from the config's outdir (true fronts and reference points,
written by benchmark.py) and writes classic_greedy_rule.csv there: the hypervolume ratio and the
number of distinct codebooks per condition.

This is the script that produced the paper's table (as run 2026-12-27), changed only to take the
output folder and the number of processes from the config file.

Usage: python classic_greedy_rule.py --config config.yaml
"""
import pickle
from multiprocessing import Pool

import benchmark as B  # the script's own folder is on sys.path; also sets one BLAS thread per process
import numpy as np
import pandas as pd

FRONTS = {}


def load_fronts(outdir):
    """Read fronts.pkl into this process (the pool initializer, so workers need not be forked)."""
    with open(outdir / "fronts.pkl", "rb") as fh:
        FRONTS.update(pickle.load(fh))


def select(D, order, cutoff):
    S = []
    for i in order:
        if all(D[i, j] >= cutoff for j in S):
            S.append(i)
            if len(S) == B.M:
                return sorted(S)
    return None


def run(job):
    c, f = B.Condition(*job), FRONTS[job]
    order, row = np.argsort(-c.score), dict(zip(("pool", "channel", "error_rate"), job))
    for k, D in (("nll", c.nll.round(9)), ("hamming", c.hamming)):
        cutoffs = np.unique(D[np.triu_indices(B.N, 1)])
        S = np.unique([s for t in cutoffs if (s := select(D, order, t))], axis=0)
        front = B.nondominated(np.column_stack([c.accuracy(S).round(12), c.score[S].mean(1)]))
        front = front[(front > f["ref"]).all(1)]  # points beyond the reference point dominate no area
        row[f"hvr_{k}"] = B.hypervolume(front, f["ref"]) / B.hypervolume(f["true"], f["ref"])
        row[f"codebooks_{k}"] = len(S)
    return row


if __name__ == "__main__":
    outdir, procs, _, _ = B.read_config()
    load_fronts(outdir)
    with Pool(procs, initializer=load_fronts, initargs=(outdir,)) as pool:
        out = pd.DataFrame(pool.map(run, list(FRONTS), chunksize=1))
    out.to_csv(outdir / "classic_greedy_rule.csv", index=False)
    duet = pd.read_csv(outdir / "conditions.csv").merge(out, on=["pool", "channel", "error_rate"], validate="1:1")
    for k in ("nll", "hamming"):
        print(f"{k}: median HVR {out[f'hvr_{k}'].median():.3f}, median codebooks {out[f'codebooks_{k}'].median():.0f}, "
              f"DUET higher in {(duet.hvr_swap_duet > duet[f'hvr_{k}']).sum()} of {len(duet)}")
