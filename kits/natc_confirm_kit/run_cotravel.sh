#!/bin/bash
# run_cotravel.sh -- crisdsc0, in tmux, AFTER run_confirm.sh has finished (test ii runs after test i, as pre-registered).
# The co-travel test on the same held-out table (README_confirm.txt).  Runs test_cotravel.py first.  NATCC_PROCS (default 32), nice 19.
# Writes $D/STATUS, $D/cot_<date>/ (cotravel.log, cotravel_sim.json, cotravel_real.json), bundle $D/cotravel_<date>.tar.gz.
D=${NATCC_DIR:-/home/omowuyi/natc_confirm}; D1=${NATCP_DIR:-/home/omowuyi/natc_pilot1}; K=$(cd "$(dirname "$0")" && pwd)
PY=$D1/env/bin/python; mkdir -p $D
st() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $D/STATUS; }
(cd $K && md5sum -c --quiet MANIFEST.md5) > /dev/null 2>&1 || { st "STOP: kit files differ from MANIFEST.md5"; exit 1; }
[ -s $D/pairs/edge_data_new.pkl ] || { st "STOP: no $D/pairs/edge_data_new.pkl"; exit 1; }
grep -q "CONFIRM FINISHED" $D/STATUS 2>/dev/null || { st "STOP: test (i) has not finished (no CONFIRM FINISHED in $D/STATUS); test (ii) runs after it"; exit 1; }
pgrep -f "natc_confirm_kit/confirm_" > /dev/null && { st "STOP: a confirm run is already going"; exit 1; }
P=${NATCC_PROCS:-32}; R=cot_$(date +%m%d_%H%M%S); O=$D/$R; mkdir -p $O
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
(cd $K && nice -n 19 $PY -I test_cotravel.py $O/selftest) > $O/selftest.txt 2>&1; t=$(tail -1 $O/selftest.txt)
echo "$t" | grep -q "COTRAVEL TEST: PASS" || { st "STOP: the kit's test failed ($t; see $O/selftest.txt)"; exit 1; }
st "cotravel start $R: $t; $P processes, nice 19"
nice -n 19 $PY -I $K/confirm_cotravel.py $D/pairs $O --procs $P > $O/cotravel.out 2>&1 < /dev/null
v=$(grep -a "NATC COTRAVEL: " $O/cotravel.log 2>/dev/null | tail -1 | sed 's/^\[[^]]*\] //'); [ -n "$v" ] || v="NATC COTRAVEL: no verdict ($(tail -2 $O/cotravel.out | tr '\n' ' ' | cut -c1-200))"
tar czf $D/cotravel_$R.tar.gz -C $D $R
st "COTRAVEL FINISHED $R: $v | bundle $D/cotravel_$R.tar.gz"
