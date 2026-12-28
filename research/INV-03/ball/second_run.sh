# One evaluation with the second method. bash second_run.sh nets.json method_dir out_dir ballcheck jobs threads   (needs INV03 and the folder readout in PYTHONPATH)
export NETS=$(realpath $1) M=$(realpath $2) OUT=$3 CHECK=$(realpath $4) TH=$6; mkdir -p $OUT; OUT=$(realpath $OUT); export PYTHONPATH=$M:$PYTHONPATH PY=${PY:-python3}
one() { i=$1; o=$OUT/$i; cd $M; [ -f $o.done ] && return
  OPENBLAS_NUM_THREADS=$TH $PY closing.py $NETS $i "(16,16,8,4,2,1)" $o.sets > $o.close 2>&1
  if [ -f $o.sets ]; then
    OPENBLAS_NUM_THREADS=1 $PY ball.py $NETS $i $o.sets "(1,2,3)" $o $TH 3 > $o.program 2>&1
    if grep -q "^CLOSED" $o.program; then
      $PY ball_lean.py $o.pkl $o > $o.lean 2>&1; $PY rank.py $o.pkl 48 $TH > $o.worst
      n=$($CHECK $o.head $o.nodes need $(cat $o.worst)); EPS=$($PY -c "print($n / 2 ** 20 * 1.01)"); echo "eps $EPS" > $o.eps
      EPS=$EPS $PY ball_lean.py $o.pkl $o > $o.lean 2>&1
    fi; rm -f $o.sets
  fi; echo ok > $o.done; }
export -f one; n=$($PY -c "import json; print(len(json.load(open('$NETS'))))"); seq 0 $((n - 1)) | xargs -P $5 -I{} bash -c "one {}"; echo end > $OUT/end
