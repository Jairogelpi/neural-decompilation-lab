#!/bin/bash
# bash evaluate.sh out_folder [cores]: the whole evaluation, then the kernel of Lean on every theorem. 2 to 6 GB for each Lean.
cd "$(dirname "$0")"; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PATH=$HOME/.elan/bin:$PATH; O=$(realpath -m $1); N=${2:-10}; T=${THEORY:-../../../theory}
if [ -z "$ONLY_LEAN" ]; then for g in main second real; do nice ${PY:-python} evaluate.py move $O $g 14 > $O.$g.log 2>&1; done; fi
cd $T; lake build Theory.Decompile || exit 1
one() { s=$(date +%s); timeout 6000 lake env lean $1 > ${1%.lean}.out 2>&1; echo "exit $? seconds $(($(date +%s) - s))" >> ${1%.lean}.out; }; export -f one
ls $O/*_wrong.lean | nice xargs -P $N -I{} bash -c 'one {}'
ls $O/*.lean | grep -v _wrong | nice xargs -P $N -I{} bash -c 'one {}'
echo LEAN_DONE > $O.done
