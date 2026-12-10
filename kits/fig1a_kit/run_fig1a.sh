#!/bin/bash
# run_fig1a.sh -- crisdsc3, foreground (about a minute): renders one candidate pair for Fig. 1a from the cached skeletons.
# Writes /data/omowuyi/natc_fig1a/{fig1a.png,fig1a.svg,fig1a.json}; refuses to overwrite an existing fig1a.png.
D=/data/omowuyi/natc_pairs; O=/data/omowuyi/natc_fig1a; K=$(cd "$(dirname "$0")" && pwd); PY=$(cat /data/omowuyi/natc_python.txt)
[ -s $O/fig1a.png ] && { echo "FIG1A ALREADY DONE: $O/fig1a.png ($(stat -c %y $O/fig1a.png | cut -c1-16)); $(cat $O/fig1a.json | tr -d '\n' | cut -c1-200)"; exit 0; }
[ -d $D/skel ] || { echo "FIG1A STOP: no skeleton cache at $D/skel"; exit 1; }
$PY -c "import matplotlib" 2>/dev/null || $(dirname $PY)/pip install -q matplotlib
mkdir -p $O; $PY -I $K/fig1a_render.py $D $O "$@" 2>&1 | tee $O/fig1a.log | tail -3
