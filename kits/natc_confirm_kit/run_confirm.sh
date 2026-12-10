#!/bin/bash
# run_confirm.sh -- crisdsc0 (level 1's Python environment, /home/omowuyi/natc_pilot1/env): the pre-registered confirmatory
# test on the new axons' table (README_confirm.txt).  Input: $D/pairs/edge_data_new.pkl and node_data_new.pkl from crisdsc3's
# natc_pairs_out.tar.gz.  Runs test_confirm.py first and stops unless it passes.  NATCC_PROCS processes (default 32), nice 19.
# Writes $D/STATUS, $D/run_<date>/ (confirm.log, confirm_sim.json, confirm_real.json) and the bundle $D/confirm_run_<date>.tar.gz.
D=${NATCC_DIR:-/home/omowuyi/natc_confirm}; D1=${NATCP_DIR:-/home/omowuyi/natc_pilot1}; K=$(cd "$(dirname "$0")" && pwd)
PY=$D1/env/bin/python; mkdir -p $D
st() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $D/STATUS; }
(cd $K && md5sum -c --quiet MANIFEST.md5) > /dev/null 2>&1 || { st "STOP: kit files differ from MANIFEST.md5"; exit 1; }
[ -x $PY ] || { st "STOP: no Python at $PY (level 1's setup)"; exit 1; }
[ -s $D/pairs/edge_data_new.pkl ] && [ -s $D/pairs/node_data_new.pkl ] || { st "STOP: $D/pairs/edge_data_new.pkl and node_data_new.pkl are not there (unpack natc_pairs_out.tar.gz into $D/pairs)"; exit 1; }
pgrep -f "natc_confirm_kit/confirm_l1d.py" > /dev/null && { st "STOP: a confirm run is already going"; exit 1; }
P=${NATCC_PROCS:-32}; mem=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
[ "${mem:-0}" -ge 32 ] || { st "STOP: only ${mem} GB of memory available"; exit 1; }
R=run_$(date +%m%d_%H%M%S); O=$D/$R; mkdir -p $O
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
(cd $K && nice -n 19 $PY -I test_confirm.py $O/selftest) > $O/selftest.txt 2>&1; t=$(tail -1 $O/selftest.txt)
echo "$t" | grep -q "CONFIRM TEST: PASS" || { st "STOP: the kit's test failed ($t; see $O/selftest.txt)"; exit 1; }
st "start $R: $t; table $(md5sum $D/pairs/edge_data_new.pkl | cut -c1-8); $P processes, nice 19; memory $mem GB; kit $(md5sum $K/confirm_l1d.py | cut -c1-8)"
nice -n 19 $PY -I $K/confirm_l1d.py $D/pairs $O --procs $P > $O/confirm.out 2>&1 < /dev/null
v=$(grep -a "NATC CONFIRM: " $O/confirm.log 2>/dev/null | tail -1 | sed 's/^\[[^]]*\] //')
[ -n "$v" ] || v="NATC CONFIRM: no verdict ($(tail -2 $O/confirm.out | tr '\n' ' ' | cut -c1-200))"
tar czf $D/confirm_$R.tar.gz -C $D $R
st "CONFIRM FINISHED $R: $v | bundle $D/confirm_$R.tar.gz"
