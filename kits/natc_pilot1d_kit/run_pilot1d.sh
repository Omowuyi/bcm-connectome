#!/bin/bash
# run_pilot1d.sh -- crisdsc0.  The identifiability pilot, level 1d (README.txt).  No setup of its own: it uses level 1's Python
# environment and tables (/home/omowuyi/natc_pilot1, from setup_pilot1.sh, read only).  Runs test_pilot1d.py first and stops
# unless all pass.  NATCP_PROCS processes (default 32, one thread each), nice 19.  Nothing on the card, no sudo.
# Writes $D/STATUS (appended), $D/run_<date>/ and the bundle $D/pilot1d_run_<date>.tar.gz.
D=${NATCP1D_DIR:-/home/omowuyi/natc_pilot1d}; D1=${NATCP_DIR:-/home/omowuyi/natc_pilot1}; K=$(cd "$(dirname "$0")" && pwd)
PY=$D1/env/bin/python; mkdir -p $D
st() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $D/STATUS; }
(cd $K && md5sum -c --quiet MANIFEST.md5) > /dev/null 2>&1 || { st "STOP: kit files differ from MANIFEST.md5"; exit 1; }
grep -q "SETUP OK" $D1/setup.log 2>/dev/null || { st "STOP: level 1's setup ($D1/setup.log) is not SETUP OK"; exit 1; }
[ -x $PY ] || { st "STOP: no Python at $PY"; exit 1; }
[ -n "$NATCP1D_SYNTH" ] || [ -s $D1/data/edge_data_v1.pkl ] || { st "STOP: level 1's tables are not in $D1/data"; exit 1; }
P=${NATCP_PROCS:-32}; mem=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
[ "${mem:-0}" -ge ${NATCP_MINMEM_GB:-32} ] || { st "STOP: only ${mem} GB of memory available (needs ${NATCP_MINMEM_GB:-32})"; exit 1; }
R=run_$(date +%m%d_%H%M%S); O=$D/$R; mkdir -p $O
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
(cd $K && nice -n 19 $PY test_pilot1d.py $O/selftest) > $O/selftest.txt 2>&1
t=$(tail -1 $O/selftest.txt)
echo "$t" | grep -q "TESTS: [0-9]* passed, 0 failed" || { st "STOP: tests failed ($t; see $O/selftest.txt)"; exit 1; }
st "start $R: tests $t; $P processes, nice 19; memory available $mem GB, load $(cut -d' ' -f1 /proc/loadavg); kit MANIFEST $(md5sum $K/MANIFEST.md5 | cut -c1-8)"
if [ -n "$NATCP1D_SYNTH" ]; then src="--synthetic"; extra="--reps-scale ${NATCP1D_SCALE:-0.02} --npre-c 80"; else src="$D1/data"; extra=""; fi
if [ -n "$NATCP1D_SYNTH" ]; then nice -n 19 $PY $K/pilot_l1d.py --synthetic $O --procs $P $extra > $O/pilot1d.out 2>&1 < /dev/null
else nice -n 19 $PY $K/pilot_l1d.py $D1/data $O --procs $P > $O/pilot1d.out 2>&1 < /dev/null; fi
v=$(grep -a "PILOT1D: " $O/pilot1d.log 2>/dev/null | tail -1 | sed 's/^\[[^]]*\] //')
[ -n "$v" ] || v="PILOT1D: no verdict ($(tail -2 $O/pilot1d.out | tr '\n' ' ' | cut -c1-200))"
tar czf $D/pilot1d_$R.tar.gz -C $D $R
st "PILOT1D FINISHED $R: $v | bundle $D/pilot1d_$R.tar.gz"
