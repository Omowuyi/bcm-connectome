#!/bin/bash
# run_pairs.sh -- crisdsc3, detached (setsid nohup; no tmux needed): the candidate-pair table of the new axons (README_pairs.txt).
# Needs setup_pairs.sh 'PAIRS SETUP OK'.  Writes /data/omowuyi/natc_pairs: STATUS, pairs.log, edge_data_new.pkl, node_data_new.pkl,
# pairs_summary.{json,txt}, check_ding.json, skel/ (cached skeletons, reused on a rerun), and the bundle natc_pairs_out.tar.gz
# (without skel/).  NATC_MAXPRE=N runs the first N axons only (a quick look).  Nice 10; up to NATC_PROCS (default 24) processes
# in the proximity step and NATC_WORKERS (default 8) parallel skeleton downloads.
D=${NATC_PAIRS_DIR:-/data/omowuyi/natc_pairs}; K=$(cd "$(dirname "$0")" && pwd)
PY=${NATC_PY:-$(cat /data/omowuyi/natc_python.txt 2>/dev/null)}
mkdir -p $D && cd $D || { echo "run_pairs: cannot write $D"; exit 1; }
st() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $D/STATUS; }
(cd $K && md5sum -c --quiet MANIFEST.md5) > /dev/null 2>&1 || { st "STOP: kit files differ from MANIFEST.md5"; exit 1; }
DING=""; for d in /data/omowuyi/natb/data /data/omowuyi/natb_v3/data; do [ -s $d/node_data_v1.pkl ] && [ -s $d/edge_data_v1.pkl ] && { DING=$d; break; }; done
[ -n "$DING" ] || { st "STOP: Ding et al.'s tables not found under /data/omowuyi/natb*/data"; exit 1; }
pgrep -f "natc_pairs_kit/natc_pairs.py" > /dev/null && { st "STOP: a pairs run is already going (status_pairs.sh)"; exit 1; }
st "start: kit $(md5sum $K/natc_pairs.py | cut -c1-8), python $PY, Ding tables $DING; max-pre ${NATC_MAXPRE:-all}; procs ${NATC_PROCS:-24}, workers ${NATC_WORKERS:-8}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
setsid nohup bash -c "
  nice -n 10 $PY -I $K/natc_pairs.py minnie65_public $D --ding-dir $DING --check-ding ${NATC_CHECK:-5} --procs ${NATC_PROCS:-24} --workers ${NATC_WORKERS:-8} ${NATC_MAXPRE:+--max-pre $NATC_MAXPRE} > $D/pairs.log 2>&1
  v=\$(grep -a 'NATC PAIRS DONE' $D/pairs.log | tail -1)
  tar czf $D/natc_pairs_out.tar.gz -C $D STATUS pairs.log pairs_summary.json pairs_summary.txt check_ding.json edge_data_new.pkl node_data_new.pkl 2>/dev/null
  echo \"[\$(date '+%m-%d %H:%M:%S')] NATC PAIRS FINISHED: \${v:-NOT DONE (see pairs.log)}; bundle $D/natc_pairs_out.tar.gz\" >> $D/STATUS
" > /dev/null 2>&1 < /dev/null &
st "detached (pid $!); status: $K/status_pairs.sh"
