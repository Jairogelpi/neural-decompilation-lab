# The evaluation of README.md, section 3. bash eval.sh glasscheck out_dir   (needs INV03)
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 PYTHONUTF8=1; PY=${PY:-python3}; D=$2; mkdir -p $D
T='["series:interest", "series:jobless", "series:inflation", "series:nile", "series:sunspots", "series:co2"'; for i in $(seq 0 11); do T="$T, \"law:2026122804:$i\""; done; T="$T]"
$PY train.py "{\"tasks\": $T, \"kinds\": [\"gru\", \"relu\"], \"seeds\": 3, \"steps\": 3000, \"cores\": 15, \"out\": \"$D/free.json\"}" > $D/free.log 2>&1
for c in "3 14" "6 24"; do set -- $1 $D $c; $PY train.py "{\"tasks\": $T, \"kinds\": [\"glass\"], \"seeds\": 3, \"steps\": 3000, \"width\": 16, \"cores\": 15, \"proof\": 1e-4, \"units\": $3, \"terms\": $4, \"out\": \"$D/g$3.json\"}" > $D/g$3.log 2>&1; $PY cert.py $D/g$3.json 0.1 $1 $D/c$3.json > $D/c$3.txt 2>&1; done
$PY judge.py $D > $D/judge.txt 2>&1; echo end > $D/end
