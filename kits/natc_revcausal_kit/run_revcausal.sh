#!/bin/bash
# run_revcausal.sh -- crisdsc0, detached (setsid nohup): the reverse-causal control on the held-out table (README).
# Writes /home/omowuyi/natc_confirm/rev_<date>/{revcausal.log,revcausal.json}; 100 cortices at strengths 0.25 and 0.5, 32 processes.
# Each cortex recomputes the drives (about 10 min of one core), so the run takes about 1.5 h; status: status_revcausal.sh.
PY=/home/omowuyi/natc_pilot1/env/bin/python; P=/home/omowuyi/natc_confirm/pairs; K=$(cd "$(dirname "$0")" && pwd); O=/home/omowuyi/natc_confirm/rev_$(date +%m%d_%H%M)
[ -s $P/edge_data_new.pkl ] || { echo "STOP: no pairs table at $P"; exit 1; }
pgrep -f "revcausal_l1d.py" > /dev/null && { echo "STOP: a reverse-causal run is already going"; exit 1; }
mkdir -p $O; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
setsid nohup bash -c "nice -n 10 $PY -I $K/revcausal_l1d.py $P $O --procs ${REV_PROCS:-32} --reps ${REV_REPS:-100} > $O/stdout.txt 2>&1; tar czf $O.tar.gz -C $(dirname $O) $(basename $O)/revcausal.log $(basename $O)/revcausal.json" > /dev/null 2>&1 &
sleep 1; echo "started: $O (log $O/revcausal.log; bundle $O.tar.gz when done)"
