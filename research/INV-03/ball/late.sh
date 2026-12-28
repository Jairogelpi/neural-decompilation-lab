# After the third evaluation: more room in the first sets, and every class in Lean. late.sh jobs name=in.pkl ...
cd ~/mech; export INV03=$HOME/ev/research/INV-03 PYTHONPATH=$HOME/mech/method4:$HOME/mech:$HOME/tube; P=$HOME/v/bin/python; B=$HOME/mech/theory2/.lake/build/bin; J=$1; shift; mkdir -p late/c
for a in "$@"; do n=${a%%=*}; f=${a#*=}; o=late/$n; [ -f $o.end ] && continue
  if [ ! -f $o.lean ]; then
    $P late/again3.py $f $o 1.3 6 > $o.program 2>&1 || { echo "failed" > $o.end; continue; }
    $P method4/ball_lean.py $o.pkl $o > /dev/null 2>&1; OPENBLAS_NUM_THREADS=1 $P method4/rank.py $o.pkl 48 6 > $o.worst
    BB=$($P method4/bounds.py $o.pkl $o $B/ballneed) || { echo "no bounds" > $o.end; continue; }
    BOUNDS="$BB" $P method4/ball_lean.py $o.pkl $o > $o.lean.tmp 2>&1 && mv $o.lean.tmp $o.lean; fi
  T=$(head -1 $o.nodes); rm -f late/c/$n.*.tmp
  seq 0 180 $((T-1)) | xargs -P $J -I{} bash -c "[ -f late/c/$n.{} ] || { nice $B/ballcheck $o.head $o.nodes {} \$(({}+180)) > late/c/$n.{}.tmp && mv late/c/$n.{}.tmp late/c/$n.{}; }"
  for w in $o.wrong? $o.bent?; do $B/ballcheck $w $o.nodes 0 $T stop > late/c/$n.no.${w##*.}; done
  cat $(ls late/c/$n.* | grep -E '\.[0-9]+$') | awk '{l+=$12; w+=$14; if ($4!="true" || $6!="true") b=1} END {print "looked", l, "wrong", w, "bad form", b+0}' > $o.end.tmp
  for w in late/c/$n.no.*; do echo "${w##*.} $(grep -o "looked.*wrong [0-9]*" $w)"; done >> $o.end.tmp; mv $o.end.tmp $o.end
done
