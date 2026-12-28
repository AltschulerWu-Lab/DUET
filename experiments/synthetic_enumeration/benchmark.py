"""Synthetic enumeration benchmark (Fig 2b-e, Supp Fig S1a): every codebook of a small design problem.

A pool holds 20 distinct random length-8 binary codewords, each with a uniform random score,
and a codebook is any 10 of them (184,756 codebooks). Decoding accuracy is exact: it is summed
over all 256 possible reads, and a read whose best score is tied counts as an error, as in
unique-minimum decoding. 20 pools x 4 noise channels x 3 error rates = 240 conditions.

Five surrogates: DUET's (summed pairwise error probabilities) and the mean and minimum pairwise NLL
and Hamming distance. NLL is the direction-averaged, diagonal-centered pairwise distance (Methods).

    rho_<surrogate>         Spearman rho with accuracy over all codebooks (exact PEPs)
    hvr_swap_<surrogate>    hypervolume ratio of the front recovered by the DUET optimizer with this
                            surrogate, lambda = 0, 0.01, ..., 1 and patience 200. DUET's own
                            surrogate uses PEPs from 20,000 simulated reads per codeword. Each
                            distance-based surrogate is scaled to a range of 1 over all codebooks.
    hvr_greedy_<surrogate>  the same for greedy selection: one codeword at a time by lambda * separation
                            + (1 - lambda) * score, both min-max scaled over the remaining candidates.
                            Separation summarizes the candidate's pairs with the codewords already
                            selected as the surrogate does (summed PEP, mean or minimum distance).

One reference point per condition, shared by the true front and all ten recovered fronts.
Writes conditions.csv (one row per condition) and fronts.pkl (true and recovered fronts) to the
config's outdir.

This is the script that produced the paper's tables (as run 2026-12-27), changed only to read the
output folder, the number of processes and the pools from a config file, and to import the
installed duet instead of adding a source path. run.sh runs it from this folder.

Usage: python benchmark.py --config config.yaml
"""
import argparse
import itertools
import os
import pickle
import time
from multiprocessing import Pool
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from duet.benchmark.baseline_objectives import _create_noise_and_decoding_metric, compute_pairwise_nll  # noqa: E402
from duet.pareto_optimization import DUET, DecodingSwapCache, ObjectiveSwapCache, ScoreSwapCache, enumerate_within_group_swaps  # noqa: E402

N, M, L, K, PATIENCE = 20, 10, 8, 20_000, 200
CHANNELS = ["symmetric", "position_varying", "asymmetric", "position_varying_asymmetric"]
RATES = [0.05, 0.10, 0.20]
LAMBDAS = np.arange(101) / 100
SURROGATES = ["duet", "mean_nll", "min_nll", "mean_hamming", "min_hamming"]
READS = np.array(list(itertools.product([0, 1], repeat=L)), dtype=np.int8)
CODEBOOKS = np.array(list(itertools.combinations(range(N), M)), dtype=np.int16)


def read_config(argv=None):
    """The config named by --config: outdir (relative to the cwd), processes, pools and sizes."""
    import yaml

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="YAML file with outdir, processes, pools and sizes")
    cfg = yaml.safe_load(open(parser.parse_args(argv).config))
    outdir = Path(cfg["outdir"])
    outdir.mkdir(parents=True, exist_ok=True)
    return outdir, int(cfg["processes"]), [int(p) for p in cfg["pools"]], [int(m) for m in cfg["sizes"]]


def make_pool(pool):
    """Codewords and scores of pool 1, 2, ..., 20."""
    a, b = np.random.SeedSequence(41 + pool).spawn(2)
    return READS[np.random.default_rng(a).choice(2**L, N, replace=False)], np.random.default_rng(b).uniform(size=N)


def pair_reduce(D, cb):
    """Mean and minimum of D over the unordered pairs of each codebook."""
    tot, low = np.zeros(len(cb)), np.full(len(cb), np.inf)
    for a, b in itertools.combinations(range(M), 2):
        v = D[cb[:, a], cb[:, b]]
        tot += v
        np.minimum(low, v, out=low)
    return tot / (M * (M - 1) / 2), low


class Condition:
    """One pool under one noise channel, scored exactly over the 256 reads."""

    def __init__(self, pool, channel, rate, pool_data=None):
        self.X, self.score = pool_data or make_pool(pool)
        self.metric = _create_noise_and_decoding_metric(channel, rate, L, 2)[1]
        cost = np.asarray(self.metric.compute(READS, self.X), float)
        # Costs are negative log-likelihoods up to one constant shared by all codewords.
        P = np.exp(-cost)
        assert np.allclose(P.sum(0), P.sum(0)[0], rtol=1e-9)
        self.P = P / P.sum(0)  # P(read | codeword)
        # Integer rank of every candidate for each read; costs that differ by rounding share a rank.
        o = np.argsort(cost, axis=1)
        step = np.diff(np.take_along_axis(cost, o, 1), axis=1) > 1e-9
        self.R = np.empty(cost.shape, np.int16)
        np.put_along_axis(self.R, o, np.concatenate([np.zeros((len(READS), 1), int), step.cumsum(1)], 1).astype(np.int16), 1)
        pep = np.array([(self.P[:, i, None] * (self.R <= self.R[:, i, None])).sum(0) for i in range(N)])
        self.W = pep + pep.T
        np.fill_diagonal(self.W, 0)
        self.nll = compute_pairwise_nll(self.metric, self.X)
        self.hamming = (self.X[:, None] != self.X[None]).sum(-1).astype(float)

    def accuracy(self, cb, chunk=4000):
        """Exact decoding accuracy of each codebook; tied reads are errors."""
        R, P, out = self.R.T, self.P.T, np.empty(len(cb))
        for s in range(0, len(cb), chunk):
            c = cb[s:s + chunk]
            best, p, n = R[c[:, 0]].copy(), P[c[:, 0]].copy(), np.ones((len(c), len(READS)), np.int8)
            for k in range(1, M):
                r = R[c[:, k]]
                n = np.where(r < best, 1, n + (r == best)).astype(np.int8)
                np.minimum(best, r, out=best)
                np.maximum(p, P[c[:, k]], out=p)
            out[s:s + chunk] = (p * (n == 1)).sum(1) / M
        return out

    def surrogates(self, cb):
        """The five surrogates, higher is better; DUET's is one minus the union bound."""
        v = {"duet": 1 - pair_reduce(self.W, cb)[0] * (M - 1) / 2}
        v["mean_nll"], v["min_nll"] = pair_reduce(self.nll, cb)
        v["mean_hamming"], v["min_hamming"] = pair_reduce(self.hamming, cb)
        return {k: x.round(9) for k, x in v.items()}


def spearman(a, b):
    return np.corrcoef(rankdata(a), rankdata(b))[0, 1]


def nondominated(a):
    a = np.unique(a, axis=0)
    return np.array([p for p in a if not ((a >= p).all(1) & (a > p).any(1)).any()])


def hypervolume(f, ref):
    f, y, h = f[np.argsort(-f[:, 0])], ref[1], 0.0
    for a, b in f:  # decreasing accuracy, increasing score
        h, y = h + (a - ref[0]) * (b - y), b
    return h


class MinSwapCache(ObjectiveSwapCache):
    """Swap deltas for the minimum pairwise distance of the codebook (M times the change, as for sums)."""

    def __init__(self, D, pools, quota):
        super().__init__("decode", pools)
        self.D, self.pools, self.quota = D.round(9), pools, quota
        np.fill_diagonal(self.D, np.inf)
        self.drop = np.eye(M, dtype=bool)[:, :, None] | np.eye(M, dtype=bool)[:, None, :]  # [k]: row and column k

    def build_cache(self, S):
        self.S = np.array(S)
        self._codebook_index_to_remove, self._pool_index_to_add = enumerate_within_group_swaps(self.S, self.quota, self.pools)
        self._refresh()
        self._is_valid = True

    def _refresh(self):
        A = self.D[self.S]  # selected x all
        P = A[:, self.S]
        o = np.partition(A, 1, axis=0)[:2]  # nearest and second nearest selected codeword of every candidate
        near = np.where(A == o[0], o[1], o[0])  # [k, c]: nearest to c once k is removed
        kept = np.where(self.drop, np.inf, P).min(axis=(1, 2))  # [k]: minimum over the pairs left once k is removed
        r, c = self._codebook_index_to_remove, self._pool_index_to_add
        self.deltas = M * (np.minimum(kept[r], near[r, c]) - P.min())

    def update_after_swap(self, remove_idx, old_candidate, new_candidate):
        self.S[remove_idx] = new_candidate
        moved = (self._codebook_index_to_remove == remove_idx) & (self._pool_index_to_add == new_candidate)
        self._pool_index_to_add[moved] = old_candidate
        self._refresh()

    def compute_objective(self, S):
        return float(self.D[np.ix_(S, S)].min())


def scale(x):
    """Min-max scaling; values that differ only by rounding count as equal."""
    return np.zeros(len(x)) if np.ptp(x) < 1e-9 else (x - x.min()) / np.ptp(x)


def greedy(D, summary, score, order, lam):
    """Add one candidate at a time; ties go to the first in `order`."""
    S, rem = [], list(order)
    while len(S) < M:
        sep = summary(D[np.ix_(rem, S)], axis=1) if S else np.zeros(len(rem))
        S.append(rem.pop(int(np.argmax((lam * scale(sep) + (1 - lam) * scale(score[rem])).round(9)))))
    return S


def recovered(c, pool, channel, rate, val):
    """Codebooks returned along the lambda sweep by each search with each surrogate."""
    seed, quota, pools = 41 + pool, ["g"] * M, {"g": list(range(N))}
    rng = np.random.default_rng([seed, CHANNELS.index(channel), int(rate * 100)])
    counts = np.zeros((N, N), np.uint16)  # simulated reads of i for which j scores as well or better
    for i in range(N):
        n = rng.multinomial(K, c.P[:, i] / c.P[:, i].sum())
        counts[i] = (n[:, None] * (c.R <= c.R[:, i, None])).sum(0)
    dist = {"nll": c.nll, "hamming": c.hamming}
    span = {k: np.ptp(v) or 1.0 for k, v in val.items()}

    def mean_cache(d):
        G = (dist[d].max() - dist[d]) / ((M - 1) * span[f"mean_{d}"])  # maximizing the mean distance as minimizing a pair sum
        np.fill_diagonal(G, 0)
        return DecodingSwapCache.from_pep_matrix(G, pools, quota, duplicate_offset=200.0)

    cache = {"duet": lambda: DecodingSwapCache.from_pep_matrix(counts, pools, quota, n_samples=K, duplicate_offset=200.0)}
    pairs = {"duet": (-(counts + counts.T.astype(float)) / K, np.sum)}
    for d in dist:
        cache[f"mean_{d}"] = lambda d=d: mean_cache(d)
        cache[f"min_{d}"] = lambda d=d: MinSwapCache(dist[d] / span[f"min_{d}"], pools, quota)
        pairs |= {f"mean_{d}": (dist[d], np.mean), f"min_{d}": (dist[d], np.min)}
    init, order, out = list(np.random.default_rng(seed).choice(N, M, replace=False)), list(range(N)), {}
    np.random.default_rng(seed).shuffle(order)
    for k in SURROGATES:
        out[f"swap_{k}"] = []
        for lam in LAMBDAS:
            opt = DUET(group_to_candidates=pools, codeword_to_group=quota,
                       objective_caches=[cache[k](), ScoreSwapCache(c.score, pools, codeword_to_group=quota)],
                       weights={"decode": float(lam), "score": float(1 - lam)}, temperature=0.0, max_iter=100_000, max_patience=PATIENCE)
            opt.optimize(init, seed=seed + int(round(lam, 2) * 1000))
            out[f"swap_{k}"].append(opt.best_S)
        out[f"greedy_{k}"] = [greedy(*pairs[k], c.score, order, lam) for lam in LAMBDAS]
    return {k: np.sort(np.array(S, np.int16), axis=1) for k, S in out.items()}


def run(job):
    c = Condition(*job)
    acc, val = c.accuracy(CODEBOOKS), c.surrogates(CODEBOOKS)
    rho = {f"rho_{k}": spearman(v, acc.round(12)) for k, v in val.items()}
    front = nondominated_all(acc.round(12), c.score[CODEBOOKS].mean(1))
    fronts = {}
    for k, S in recovered(c, *job, val).items():
        S = np.unique(S, axis=0)
        fronts[k] = nondominated(np.column_stack([c.accuracy(S).round(12), c.score[S].mean(1)]))
    u = np.vstack([front, *fronts.values()])
    ref = u.min(0) - 0.1 * (u.max(0) - u.min(0))  # worst value on each axis, moved out by 10% of the range
    hvr = {f"hvr_{k}": hypervolume(f, ref) / hypervolume(front, ref) for k, f in fronts.items()}
    row = dict(zip(("pool", "channel", "error_rate"), job)) | rho | hvr
    return row, dict(true=front, ref=ref, **fronts)


def nondominated_all(x, y):
    """Non-dominated points of all codebooks, both axes maximized."""
    o = np.lexsort((-y, -x))
    keep = y[o] > np.concatenate([[-np.inf], np.maximum.accumulate(y[o])[:-1]])
    return np.column_stack([x, y])[o[keep]]


if __name__ == "__main__":
    outdir, procs, pools, _ = read_config()
    jobs = [(p, c, r) for p in pools for c in CHANNELS for r in RATES]
    t0 = time.time()
    with Pool(procs) as pool:
        res = pool.map(run, jobs, chunksize=1)
    pd.DataFrame([r for r, _ in res]).to_csv(outdir / "conditions.csv", index=False)
    with open(outdir / "fronts.pkl", "wb") as fh:
        pickle.dump({j: f for j, (_, f) in zip(jobs, res)}, fh)
    print(f"{len(res)} conditions in {time.time() - t0:.0f} s; wrote {outdir}/conditions.csv and fronts.pkl")
