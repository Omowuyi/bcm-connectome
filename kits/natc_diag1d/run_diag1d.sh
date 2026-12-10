#!/bin/bash
# run_diag1d.sh -- crisdsc0, no card, no sudo, about 15 minutes with 32 processes: the level 1d diagnosis (diag1d.py) on the real
# MICrONS tables of level 1 (/home/omowuyi/natc_pilot1, read only) with the pilot 1c kit's code (/home/omowuyi/natc_pilot1c_kit).
# Writes /home/omowuyi/natc_diag1d/run_<date>/diag1d.{log,json}; last line 'DIAG1D: ...'.
D=${NATCD_DIR:-/home/omowuyi/natc_diag1d}; D1=${NATCP_DIR:-/home/omowuyi/natc_pilot1}; K=$(cd "$(dirname "$0")" && pwd)
export NATCP1C_KIT=${NATCP1C_KIT:-/home/omowuyi/natc_pilot1c_kit}; PY=$D1/env/bin/python; mkdir -p $D
(cd $K && md5sum -c --quiet MANIFEST.md5) > /dev/null 2>&1 || { echo "DIAG1D: kit files differ from MANIFEST.md5"; exit 1; }
[ -x $PY ] || { echo "DIAG1D: no Python at $PY"; exit 1; }; [ -f $NATCP1C_KIT/pilot_l1c.py ] || { echo "DIAG1D: $NATCP1C_KIT/pilot_l1c.py missing"; exit 1; }
R=run_$(date +%m%d_%H%M%S); O=$D/$R; mkdir -p $O; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ -n "$NATCD_SYNTH" ]; then nice -n 19 $PY $K/diag1d.py --synthetic $O --procs ${NATCP_PROCS:-32} --reps ${NATCD_REPS:-6} --npre-c 80 > $O/diag1d.out 2>&1 < /dev/null
else nice -n 19 $PY $K/diag1d.py $D1/data $O --procs ${NATCP_PROCS:-32} --reps ${NATCD_REPS:-60} > $O/diag1d.out 2>&1 < /dev/null; fi
grep -a "DIAG1D\|BCM-beyond\|^\[.*\]   " $O/diag1d.log | tail -12; echo "(whole log: $O/diag1d.log)"
