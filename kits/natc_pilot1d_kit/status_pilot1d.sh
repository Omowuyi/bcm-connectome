#!/bin/bash
# status_pilot1d.sh -- read only.
D=${NATCP1D_DIR:-/home/omowuyi/natc_pilot1d}
echo "== STATUS"; tail -n 3 $D/STATUS 2>/dev/null || echo "  no run yet"
O=$(ls -td $D/run_*/ 2>/dev/null | head -1)
[ -n "$O" ] && { echo "== $O"; tail -n 3 $O/pilot1d.log 2>/dev/null | cut -c1-300; }
echo "== running: $(pgrep -fc 'natc_pilot1d_kit/pilot_l1d.py' 2>/dev/null) process(es); load: $(cut -d' ' -f1-3 /proc/loadavg); memory available: $(awk '/MemAvailable/{printf "%.0f GB", $2/1048576}' /proc/meminfo)"
