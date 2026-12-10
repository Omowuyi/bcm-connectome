#!/bin/bash
D=${NATCC_DIR:-/home/omowuyi/natc_confirm}
echo "== STATUS"; tail -n 3 $D/STATUS 2>/dev/null || echo "  no run yet"
O=$(ls -td $D/run_*/ 2>/dev/null | head -1); [ -n "$O" ] && { echo "== $O"; tail -n 3 $O/confirm.log 2>/dev/null | cut -c1-300; }
echo "== running: $(pgrep -fc 'natc_confirm_kit/confirm_l1d.py') process(es); load $(cut -d' ' -f1-3 /proc/loadavg); memory available $(awk '/MemAvailable/{printf "%.0f GB", $2/1048576}' /proc/meminfo)"
