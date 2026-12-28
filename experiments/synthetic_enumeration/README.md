# synthetic_enumeration: Fig 2 and Supp Fig S1 (synthetic benchmark with every codebook enumerated)

A design problem small enough to score every codebook exactly. A pool holds 20 distinct random length-8 binary codewords, each with a uniform random score, and a codebook is any 10 of them (184,756 codebooks). Decoding accuracy is exact: it is summed over all 256 possible reads, and a read whose best score is tied counts as an error. There are 240 conditions: 20 pools × 4 noise channels × 3 error rates (5%, 10%, 20%).

Five surrogates are compared: DUET's (summed pairwise error probabilities) and the mean and minimum pairwise NLL and Hamming distance. Each is judged in two ways: by its Spearman ρ with decoding accuracy over all codebooks, and by the hypervolume ratio (HVR) of the Pareto front (decoding accuracy against mean score) that a λ sweep recovers with it, once under DUET's swap search and once under greedy selection. The benchmark is then repeated at codebook sizes 4, 5, 6, 8 and 12, and the classic greedy rule with a distance cutoff is scored on the same conditions.

## Run

<!-- docs-test: skip (runs the experiment) -->
```bash
conda activate duet          # any env whose `duet` imports from this clone (run.sh checks)
bash experiments/synthetic_enumeration/run.sh
```

- **Environment.** The DUET environment from `environment.yml` (this clone installed editable with the `benchmark` extra) is all it needs. See [Reproducing the paper](../../docs/reproducing_the_paper.md#setup). Determinism lists the library versions it was run with.
- Works from any cwd. run.sh `cd`s into this folder and stops unless the config exists, has its four keys, and the active env imports `duet` from this repo's `src/`. It then runs five scripts in order, each as `python <script> --config <config>`:
  1. `benchmark.py`: the 240 conditions at codebook size 10. Writes `conditions.csv` and `fronts.pkl`.
  2. `classic_greedy_rule.py`: the classic greedy rule on the same conditions. Reads both files and writes `classic_greedy_rule.csv`.
  3. `run_sizes.py`: the benchmark at the config's other `sizes`. Writes `size_<m>.csv`.
  4. `make_figure.py`: Fig 2. It imports `panel_a.py`, which draws Fig 2a (a hand-made pool, not one of the benchmark's) and asserts what the panel shows.
  5. `make_size_figure.py`: Supp Fig S1.
- These are the scripts that produced the paper's tables and drew its figures (as run 2026-12-27). They were changed only to take the output folder, the processes, the pools and the sizes from the config, to import the installed `duet`, and to pass `orientation="horizontal"` to `boxplot` in place of the deprecated `vert=False`.
- To redraw the figures only, run from this folder: `python make_figure.py --config config.yaml` and `python make_size_figure.py --config config.yaml`. The scripts import `benchmark.py` from this folder and resolve `outdir` against the cwd.
- No GPU, no data files, no PEP cache, no scratch. The scripts read only the config, their own outputs and the shared stylesheet `src/duet/plotting/duet_publication.mplstyle`.
- run.sh writes one log per step to `<outdir>/logs/` and exports `PYTHONUNBUFFERED=1` and `PYTHONDONTWRITEBYTECODE=1` (so it leaves no `__pycache__` here). For the full config it ends by comparing the result tables with the paper's (below).
- **Cost.** 26m34s on the reference machine (40 logical CPUs, shared with other jobs) with 20 processes: `benchmark.py` 5 min, `run_sizes.py` 21 min (3.6 to 4.9 min per size), and the classic greedy rule and both figures 15 s. That is about 8.4 CPU-hours, so expect several hours on a few cores. The smoke test takes about 1 min.

## Settings

`config.yaml` holds only where to write and how much to run:

- `outdir`: `../../results/experiments/synthetic_enumeration`, relative to this folder.
- `processes: 20`: worker processes, one condition each. It does not change the results.
- `pools`: 1 to 20. Pool p is drawn from seed 41 + p.
- `sizes: [4, 5, 6, 8, 12]`: the codebook sizes of Supp Fig S1b,c besides 10.

The design problem is fixed in `benchmark.py`:

- **Pools.** 20 distinct codewords drawn without replacement from the 256 binary words of length 8, and 20 scores drawn uniformly from [0, 1]. One group, quota 10.
- **Noise channels.** `symmetric`, `position_varying`, `asymmetric` and `position_varying_asymmetric`, each at mean per-bit error rates 0.05, 0.10 and 0.20, built by `_create_noise_and_decoding_metric` of `src/duet/benchmark/baseline_objectives.py`. Reads are decoded with the channel's own NLL metric.
- **Accuracy.** The probability of every read given every codeword is computed from the channel, so accuracies and the exact pairwise error probabilities (PEPs) involve no sampling. Costs that differ by less than 1e-9 are ties.
- **Surrogates.** DUET's surrogate is one minus the union bound from the PEPs. NLL is the direction-averaged, diagonal-centered pairwise distance (`compute_pairwise_nll`). ρ uses exact PEPs.
- **λ.** 0, 0.01, …, 1 (101 values). λ weights decoding accuracy, so λ = 1 is decode-only ([ADR 0001](../../docs/adr/0001-lambda-weights-decoding-accuracy.md)).
- **Swap search** (`hvr_swap_<surrogate>`). `duet.pareto_optimization.DUET` at temperature 0 with patience 200, weights λ on the surrogate and 1 − λ on the mean score. Every surrogate and every λ starts from the same random codebook. DUET's own surrogate uses PEPs estimated from 20,000 simulated reads per codeword, as a real design would. Each distance-based surrogate is scaled to a range of 1 over all codebooks; the minimum distances use the `MinSwapCache` defined in `benchmark.py`.
- **Greedy selection** (`hvr_greedy_<surrogate>`, MMR-based). One codeword is added at a time by λ · separation + (1 − λ) · score, both min-max scaled over the remaining candidates. Separation summarizes the candidate's pairs with the codewords already selected as the surrogate does (summed PEP, mean distance or minimum distance).
- **Classic greedy rule.** Candidates are considered in descending order of score, and one is accepted if its distance from every accepted codeword is at least a cutoff. Every distinct pairwise distance in the pool is tried as the cutoff; a cutoff that accepts fewer than 10 codewords gives no codebook.
- **Hypervolume ratio.** The hypervolume of a recovered front divided by that of the true front, which is known from the enumeration. Each condition has one reference point, shared by the true front and all ten recovered fronts: the worst value on each axis, moved out by 10% of the range.
- **Example condition.** Fig 2b and 2d show pool 13 under the position-varying asymmetric channel at 10% error. It was chosen as an illustration, not by a rule; `make_figure.py` prints where its values fall among the 240 conditions.

## Outputs

Under `results/experiments/synthetic_enumeration/`:

| file | use |
|---|---|
| `figures/synthetic_enumeration.svg`, `.pdf` | **Fig 2**, all five panels (180 × 105 mm) |
| `figures/synthetic_enumeration.png` | the same figure, for viewing |
| `figures/synthetic_codebook_size.svg`, `.pdf` | **Supp Fig S1**, all three panels (180 × 58 mm) |
| `conditions.csv` | 240 rows × 18 columns: `pool`, `channel`, `error_rate`, then `rho_<surrogate>`, `hvr_swap_<surrogate>` and `hvr_greedy_<surrogate>` for the five surrogates. Input to Fig 2c,e and Supp Fig S1a, and the size-10 points of S1b,c |
| `fronts.pkl` | a dict keyed by (pool, channel, error rate). Each value holds `true` (the true front), `ref` (the reference point), and `swap_<surrogate>` and `greedy_<surrogate>` (the recovered fronts), as arrays of (decoding accuracy, mean score). Input to Fig 2d |
| `classic_greedy_rule.csv` | 240 rows × 7 columns: `hvr_nll`, `codebooks_nll`, `hvr_hamming` and `codebooks_hamming` per condition. Its medians are quoted in the Methods |
| `size_4.csv`, `size_5.csv`, `size_6.csv`, `size_8.csv`, `size_12.csv` | the columns of `conditions.csv` at each other codebook size. Input to Supp Fig S1b,c |
| `config.yaml` | copy of the config used |
| `logs/` | `benchmark.log`, `classic_greedy_rule.log`, `run_sizes.log`, `make_figure.log`, `make_size_figure.log` and, for the full config, `paper_tables.log` |

`make_figure.log` and `make_size_figure.log` hold the numbers quoted in the paper's text.

## Compare after a re-run

For the full config, run.sh ends with `sha256sum --check paper_tables.sha256` on the seven result tables (`conditions.csv`, `classic_greedy_rule.csv` and the five `size_<m>.csv`). It prints `OK` when they are byte-identical to the paper's. Otherwise it prints a warning and still exits with 0; in that case compare the medians below, which the two figure scripts print.

Medians over the 240 conditions at codebook size 10 (Fig 2c, Fig 2e and Supp Fig S1a):

| surrogate | Spearman ρ | HVR, swap search | HVR, greedy selection |
|---|---|---|---|
| DUET | 0.9472 | 0.9495 | 0.9162 |
| mean NLL | 0.5466 | 0.5566 | 0.5769 |
| min NLL | 0.2378 | 0.5770 | 0.7635 |
| mean Hamming | 0.5339 | 0.5412 | 0.5705 |
| min Hamming | 0.1791 | 0.3349 | 0.6948 |

- DUET's value is strictly the highest of the five in 240 of 240 conditions for ρ, 240 for the swap search and 226 for greedy selection.
- DUET's swap search is above greedy selection with DUET's surrogate in 183 conditions, and above all eight distance-based alternatives (four surrogates, two searches) in 233.
- The example condition of Fig 2b,d: ρ 0.98 (DUET), 0.77, 0.19, 0.74 and 0.17 (mean NLL, min NLL, mean Hamming, min Hamming); HVR 0.94, 0.59, 0.71, 0.59 and 0.48. Its true front has 33 points, and the fronts recovered by the swap search have 9, 6, 4, 5 and 2.
- Classic greedy rule (`classic_greedy_rule.log`): NLL median HVR 0.617 with a median of 3 distinct codebooks; Hamming 0.223 with 2. DUET's swap search is higher in 240 of 240 conditions for both.

Medians by codebook size (Supp Fig S1b,c; `make_size_figure.log`):

| value | surrogate | 4 | 5 | 6 | 8 | 10 | 12 |
|---|---|---|---|---|---|---|---|
| Spearman ρ | DUET | 0.995 | 0.990 | 0.982 | 0.964 | 0.947 | 0.930 |
| | mean NLL | 0.675 | 0.630 | 0.604 | 0.567 | 0.547 | 0.530 |
| | min NLL | 0.765 | 0.643 | 0.509 | 0.331 | 0.238 | 0.168 |
| | mean Hamming | 0.666 | 0.625 | 0.597 | 0.560 | 0.534 | 0.525 |
| | min Hamming | 0.707 | 0.556 | 0.398 | 0.243 | 0.179 | 0.114 |
| HVR, swap search | DUET | 0.977 | 0.977 | 0.964 | 0.967 | 0.950 | 0.942 |
| | mean NLL | 0.902 | 0.764 | 0.754 | 0.699 | 0.557 | 0.559 |
| | min NLL | 0.856 | 0.821 | 0.803 | 0.753 | 0.577 | 0.437 |
| | mean Hamming | 0.885 | 0.732 | 0.750 | 0.701 | 0.541 | 0.578 |
| | min Hamming | 0.811 | 0.739 | 0.691 | 0.555 | 0.335 | 0.227 |

DUET's ρ is the highest in 240 of 240 conditions at every size. Its swap-search HVR is the highest in 199, 233, 233, 236, 240 and 240 conditions at sizes 4, 5, 6, 8, 10 and 12.

Two full re-runs (2026-12-27) repeated the paper's results:
- With the library versions of `ci/constraints-oldest.txt`, which wrote the paper's tables: the seven result tables and `fronts.pkl` were byte-identical to the paper's. Both SVGs matched the paper's except for the embedded date and matplotlib's generated element ids, and the PNG was byte-identical.
- With numpy 2.4.6, scipy 1.17.1, pandas 3.0.6 and matplotlib 3.11.2: the seven result tables and `fronts.pkl` were byte-identical to the paper's.

To compare values instead of files, read the tables with `pd.read_csv(path, float_precision="round_trip")`. pandas' default parser is not exact in the last digit: it reads 1,038 of the 3,840 numbers in `conditions.csv` differently, by up to 1.1e-16.

## Determinism

- CPU only, float64, with one BLAS thread per process (`benchmark.py` sets it). There is no device setting and no GPU path.
- **Seeds.** Everything is seeded from the pool number. Seed 41 + p gives pool p's codewords and scores, the initial codebook of the swap search and the tie-break order of greedy selection. The 20,000 simulated reads per codeword are drawn from `default_rng([41 + p, channel index, 100 × error rate])`. The per-λ optimizer seed is `41 + p + int(λ·1000)`; at temperature 0 it only breaks exact ties among maximal swap deltas.
- **`processes` does not change the results.** Conditions are independent, and each is computed in one process. The tables were byte-identical with 16, 20 and 24 processes.
- **`pools` and `sizes` select what is run.** A condition's row does not depend on which other pools or sizes are run: the smoke run's rows equal the pool-13 rows of the full run.
- **Library versions.** The paper's tables were written with numpy 2.4.2, scipy 1.17.0 and pandas 3.0.0, the versions of `ci/constraints-oldest.txt` (install them with `pip install -c ci/constraints-oldest.txt ".[benchmark,test]"`). Re-runs with those versions and with numpy 2.4.6, scipy 1.17.1 and pandas 3.0.6 were byte-identical. Other versions have not been tried.
- The SVGs are not byte-reproducible: matplotlib writes a date and random ids into them. With matplotlib 3.10.8, which drew the paper's figures, nothing else differed from the paper's SVGs, and the PNG was byte-identical. With matplotlib 3.11.2 the paths and the embedded images were unchanged, but most text labels moved by up to 0.8 pt, and the PNG was not byte-identical. The scatter of Fig 2b is rasterized inside the SVG and the PDF.
- **Code.** The scripts import the noise channels and `compute_pairwise_nll` from `src/duet/benchmark/` and the optimizer and swap caches from `src/duet/pareto_optimization.py`. A change there can change the output.

## Smoke test

`VARIANT=smoke bash experiments/synthetic_enumeration/run.sh` reads `config.smoke.yaml`, which is tracked beside `config.yaml`. It runs pool 13 only (12 conditions) and one other codebook size (4) on 12 processes, writes to `results/smoke/synthetic_enumeration`, and takes about 1 min. It runs all five scripts and skips the comparison with the paper's tables.

Pool 13 holds the example condition of Fig 2b,d, so a smoke run draws those two panels as in the paper, and `make_figure.py` prints the paper's values for it:

```text
example: 13 position_varying_asymmetric 0.1 [0.98, 0.77, 0.19, 0.74, 0.17, 0.94, 0.59, 0.71, 0.59, 0.48]
```

These are ρ and then the swap-search HVR, each for DUET, mean NLL, min NLL, mean Hamming and min Hamming. The box plots and the size curves of a smoke run summarize 12 conditions instead of 240.
