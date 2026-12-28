#!/usr/bin/env bash
# On the machine of vm.sh, from the root: builds the proofs, trains, and asks Lean. Nothing to choose. Everything goes to research/INV-05/results.
set -u; cd "$(dirname "$0")/../.."; R=$PWD; O=$R/research/INV-05/results; mkdir -p "$O"
export OPENBLAS_NUM_THREADS=1 PATH=$HOME/.elan/bin:$PATH PY=${PY:-python}
( cd theory && lake exe cache get && lake build Theory qrnncheck ) > "$O/lean.txt" 2>&1; echo "lean exit $?" | tee -a "$O/lean.txt" &
"$PY" -m pytest -q tests/test_inv04.py tests/test_inv05.py > "$O/tests.txt" 2>&1 &
cd research/INV-05
for s in 0 1 2; do "$PY" ../INV-04/text.py "{\"kind\": \"qrnn\", \"price\": 0, \"steps\": 6000, \"threads\": 4, \"seed\": $s, \"out\": \"$O/letters_$s.json\"}" > "$O/letters_$s.log" 2>&1 & done
"$PY" open.py gru "{\"kind\": \"gru\", \"price\": 0, \"steps\": 6000, \"threads\": 3, \"seed\": 0, \"out\": \"$O/gru.json\"}" > "$O/gru.txt" 2>&1 &
wait
for s in 0 1 2; do "$PY" open.py letters "$O/letters_$s.json.pt" "$R/theory/.lake/build/bin/qrnncheck" > "$O/open_$s.txt" 2>&1 & done; wait
tail -n 4 "$O"/lean.txt "$O"/tests.txt "$O"/gru.txt "$O"/open_*.txt
