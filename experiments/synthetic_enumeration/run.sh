#!/usr/bin/env bash
# =============================================================================
# Fig 2 and Supp Fig S1: the synthetic enumeration benchmark. Every codebook of
# a small design problem (any 10 of 20 random length-8 binary codewords,
# 184,756 codebooks) is scored exactly, in 20 pools x 4 noise channels x 3
# error rates (240 conditions). Five surrogates are compared: by rank
# correlation with accuracy, and by the Pareto front each recovers under the
# same swap search and under greedy selection. The benchmark is then repeated
# at codebook sizes 4, 5, 6, 8 and 12.
#
# The six Python scripts here are the ones that produced the paper's tables and
# drew its figures (as run 2026-12-27), changed only to take their folders,
# processes, pools and sizes from the config, to import the installed duet, and
# to pass orientation="horizontal" to boxplot in place of the deprecated
# vert=False. For the full config the last step compares the sha256 of the
# seven result tables with the paper's (paper_tables.sha256) and only reports
# a difference.
#
# Activate an env whose `duet` resolves to this repo first (checked below).
# Works from any cwd.
#   bash experiments/synthetic_enumeration/run.sh
#   VARIANT=smoke bash experiments/synthetic_enumeration/run.sh
#       (reads config.smoke.yaml beside config.yaml: one pool, one other size)
#
# Outputs: the config's outdir (results/experiments/synthetic_enumeration/);
# logs: <outdir>/logs/. CPU only, about 27 min with 20 processes. No data
# files, no PEP cache, no scratch.
# =============================================================================
set -euo pipefail

HERE="$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
REPO_ROOT="$(dirname "$(dirname "$HERE")")"
CONFIG="config${VARIANT:+.$VARIANT}.yaml"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1   # the scripts import benchmark.py from this folder; leave no __pycache__ here

yaml_get() {  # $1 config, $2 dotted key; fails if the key is missing or null
    python -c 'import sys, yaml; d = yaml.safe_load(open(sys.argv[1]))
for k in sys.argv[2].split("."): d = d[k]
sys.exit(f"{sys.argv[2]} is null in {sys.argv[1]}") if d is None else print(d)' "$1" "$2"
}
check_duet() {  # the active env must import duet from this repo's src/duet/
    python -c 'import sys, pathlib, duet; p = pathlib.Path(duet.__file__).resolve(); r = pathlib.Path(sys.argv[1]).resolve()
sys.exit(0 if r in p.parents else f"ERROR: the active env imports duet from {p}, not from {r}")' "$REPO_ROOT/src/duet"
}
step() {  # $1 log name, $2 script: run it with the config, output to the terminal and <outdir>/logs/
    echo "=== $2 === $(date)"
    python "$2" --config "$CONFIG" 2>&1 | tee "$LOGDIR/$1.log"
}

cd "$HERE"
[[ -f "$CONFIG" ]] || { echo "ERROR: $HERE/$CONFIG not found (VARIANT=smoke selects the smoke config; leave VARIANT unset for the real run)" >&2; exit 1; }
check_duet
OUTDIR="$(realpath -m "$(yaml_get "$CONFIG" outdir)")"
for key in processes pools sizes; do yaml_get "$CONFIG" "$key" > /dev/null; done
LOGDIR="$OUTDIR/logs"
mkdir -p "$LOGDIR"
cp "$CONFIG" "$OUTDIR/config.yaml"

echo "=== synthetic_enumeration ($CONFIG) === started $(date)"
step benchmark benchmark.py                     # conditions.csv, fronts.pkl
step classic_greedy_rule classic_greedy_rule.py # classic_greedy_rule.csv
step run_sizes run_sizes.py                     # size_<m>.csv
step make_figure make_figure.py                 # figures/synthetic_enumeration.{svg,pdf,png}
step make_size_figure make_size_figure.py       # figures/synthetic_codebook_size.{svg,pdf}

# Provenance check, full config only: the seven result tables should equal the
# paper's byte for byte, as they did in re-runs with the library versions of
# ci/constraints-oldest.txt (the paper environment) and with numpy 2.4.6, scipy
# 1.17.1 and pandas 3.0.6. A difference is reported, not fatal. README.md lists
# the values to compare.
if [[ -z "${VARIANT:-}" ]]; then
    echo "=== Comparison with the paper's tables === $(date)"
    if (cd "$OUTDIR" && sha256sum --check "$HERE/paper_tables.sha256") 2>&1 | tee "$LOGDIR/paper_tables.log"; then
        echo "OK: the seven result tables are byte-identical to the paper's" | tee -a "$LOGDIR/paper_tables.log"
    else
        echo "WARNING: some result tables differ from the paper's (the lines marked FAILED above)." | tee -a "$LOGDIR/paper_tables.log"
        echo "         Compare the medians printed above with README.md (Compare after a re-run)." | tee -a "$LOGDIR/paper_tables.log"
    fi
fi

echo "=== synthetic_enumeration === finished $(date)"
echo "Figures: $OUTDIR/figures/"
