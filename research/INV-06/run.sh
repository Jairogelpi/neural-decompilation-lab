#!/usr/bin/env bash
# On a machine with 8 cores, from the root, with the proofs built (`cd theory && lake build Theory anycheck qrnncheck`). Everything goes to research/INV-06/results.
set -u; cd "$(dirname "$0")/../.."; R=$PWD; O=$R/research/INV-06/results; mkdir -p "$O"; export OPENBLAS_NUM_THREADS=1; PY=${PY:-python}; C=$R/theory/.lake/build/bin/anycheck; cd research/INV-06
go() { "$PY" nets.py "{\"out\": \"$O/$1.json\", $2}" "$C" > "$O/$1.txt" 2>&1; echo "exit $?" >> "$O/$1.txt"; }
go transformer '"kind": "transformer", "n": 32, "steps": 6000, "threads": 1' &
go transformer_c1 '"kind": "transformer", "n": 32, "steps": 6000, "threads": 1, "c": 1.0' &
go gru '"kind": "gru", "n": 64, "steps": 3000, "threads": 1' &
go lstm '"kind": "lstm", "n": 64, "steps": 3000, "threads": 1' &
go gru_closed '"kind": "gru", "n": 256, "steps": 6000, "threads": 3, "price": 1.0' &
wait
