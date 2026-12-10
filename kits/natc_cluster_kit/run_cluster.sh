#!/bin/bash
# run_cluster.sh -- crisdsc0, foreground (about 15 min, one process): cluster-robust standard errors of the confirmed BCM
# coefficient on the held-out table (README).  Writes /home/omowuyi/natc_confirm/clu_<date>/{cluster.log,cluster.json}.
PY=/home/omowuyi/natc_pilot1/env/bin/python; P=/home/omowuyi/natc_confirm/pairs; K=$(cd "$(dirname "$0")" && pwd); O=/home/omowuyi/natc_confirm/clu_$(date +%m%d_%H%M)
mkdir -p $O; export OMP_NUM_THREADS=4; nice -n 10 $PY -I $K/cluster_l1d.py $P $O 2>&1 | tee $O/stdout.txt | grep -a "CLUSTER\|cluster-robust" | cut -c1-300
