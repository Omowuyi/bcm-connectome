#!/bin/bash
# run_robust.sh [VARIANTS] -- crisdsc0, tmux natcc, AFTER the co-travel run (COTRAVEL FINISHED in STATUS).  The robustness runs
# of the confirmed Nature result on the held-out table (Extended Data Fig. 3): eight variants (or the comma-separated list given), each one change (threshold window 100 and
# 1,000 bins; the published reliability filter; stimulus halves; signal-correlation covariate only), identifiability at
# drifts 0.25 and 0.5 (100 cortices per rule) and the real counts once per variant.  About 6 h at 32 processes.
# Writes $D/rob_<date>/robust.log, robust.json; bundle $D/robust_<date>.tar.gz; STATUS line 'ROBUST FINISHED ...'.
D=${NATCC_DIR:-/home/omowuyi/natc_confirm}; D1=${NATCP_DIR:-/home/omowuyi/natc_pilot1}; K=$(cd "$(dirname "$0")" && pwd); PY=$D1/env/bin/python
st() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $D/STATUS; }
(cd $K && md5sum -c --quiet MANIFEST.md5) > /dev/null 2>&1 || { st "STOP: kit files differ from MANIFEST.md5"; exit 1; }
[ -s $D/pairs/edge_data_new.pkl ] || { st "STOP: no $D/pairs/edge_data_new.pkl"; exit 1; }
grep -q "COTRAVEL FINISHED" $D/STATUS 2>/dev/null || { st "STOP: the co-travel run has not finished (no COTRAVEL FINISHED in $D/STATUS)"; exit 1; }
pgrep -f "natc_confirm_kit/confirm_" > /dev/null && { st "STOP: a confirm run is already going"; exit 1; }
V=${1:-}; [ -z "$V" ] || { [ -s $D/pairs/celltypes.csv ] || { st "STOP: no $D/pairs/celltypes.csv (scp it from crisdsc3 first)"; exit 1; }; }
P=${NATCC_PROCS:-32}; R=rob_$(date +%m%d_%H%M%S); O=$D/$R; mkdir -p $O
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
(cd $K && nice -n 19 $PY -I test_robust.py $O/selftest) > $O/selftest.txt 2>&1; t=$(tail -1 $O/selftest.txt)
echo "$t" | grep -q "ROBUST TEST: PASS" || { st "STOP: the kit's test failed ($t; see $O/selftest.txt)"; exit 1; }
st "robust start $R: $t; $P processes, nice 19"
nice -n 19 $PY -I $K/robust_l1d.py $D/pairs $O --procs $P ${V:+--variants $V} > $O/robust.out 2>&1 < /dev/null
v=$(grep -a "NATC ROBUST DONE" $O/robust.log 2>/dev/null | tail -1 | sed 's/^\[[^]]*\] //'); [ -n "$v" ] || v="no DONE line ($(tail -2 $O/robust.out | tr '\n' ' ' | cut -c1-200))"
tar czf $D/robust_$R.tar.gz -C $D $R
st "ROBUST FINISHED $R: $v | bundle $D/robust_$R.tar.gz"
