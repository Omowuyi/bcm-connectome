#!/bin/bash
# status_pairs.sh -- read only
D=${NATC_PAIRS_DIR:-/data/omowuyi/natc_pairs}
echo "== STATUS"; tail -n 3 $D/STATUS 2>/dev/null || echo "  no run yet"
echo "== pairs.log (last 4)"; tail -n 4 $D/pairs.log 2>/dev/null | cut -c1-220
echo "== skeletons cached: $(ls $D/skel 2>/dev/null | wc -l); running: $(pgrep -fc 'natc_pairs_kit/natc_pairs.py') process(es); load $(cut -d' ' -f1-3 /proc/loadavg); memory available $(awk '/MemAvailable/{printf "%.0f GB", $2/1048576}' /proc/meminfo)"
