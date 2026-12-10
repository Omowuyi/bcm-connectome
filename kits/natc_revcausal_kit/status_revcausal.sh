#!/bin/bash
O=$(ls -td /home/omowuyi/natc_confirm/rev_*/ 2>/dev/null | head -1); [ -n "$O" ] || { echo "no reverse-causal run yet"; exit 0; }
echo "== $O"; grep -a "start\|invariance\|strength\|DONE" $O/revcausal.log | cut -c1-260; echo "processes: $(pgrep -fc revcausal_l1d.py)"; tail -2 $O/stdout.txt 2>/dev/null | grep -v "^\[" | cut -c1-160
