#!/bin/bash
# setup_pairs.sh -- crisdsc3: adds scipy to the census Python environment (/data/omowuyi/natc_env, made by setup_natc.sh) and
# checks the saved MICrONS token.  Safe to run again.  Last line 'PAIRS SETUP OK' or 'PAIRS SETUP FAIL ...'.
PY=${NATC_PY:-$(cat /data/omowuyi/natc_python.txt 2>/dev/null)}; K=$(cd "$(dirname "$0")" && pwd)
[ -x "$PY" ] || { echo "PAIRS SETUP FAIL: no census Python (run the census kit's setup_natc.sh first)"; exit 1; }
$PY -c "import scipy" 2>/dev/null || $PY -m pip install -q "scipy<1.15" || { echo "PAIRS SETUP FAIL: pip install scipy"; exit 1; }
# kit v2: caveclient's skeleton client imports cloud-volume (Dec 7: every fetch failed with ImportError without it)
$PY -c "import cloudvolume" 2>/dev/null || $PY -m pip install -q "cloud-volume" || { echo "PAIRS SETUP FAIL: pip install cloud-volume (needs the internet from crisdsc3)"; exit 1; }
$PY -c "import caveclient, pandas, numpy, scipy; print('caveclient', caveclient.__version__, 'scipy', scipy.__version__)" || { echo "PAIRS SETUP FAIL: imports"; exit 1; }
$PY -I $K/natc_token.py --only minnie65_public > /tmp/natc_pairs_token.txt 2>&1 || { echo "PAIRS SETUP FAIL: the MICrONS token check (see /tmp/natc_pairs_token.txt; run: $PY -I $K/natc_token.py)"; exit 1; }
# kit v2: one real skeleton through the service before anything else
$PY - > /tmp/natc_pairs_skel.txt 2>&1 <<'PYEOF'
import json
from caveclient import CAVEclient
from caveclient.auth import server_token_filename
tok = json.load(open(server_token_filename('https://global.daf-apis.com')))['token']
c = CAVEclient('minnie65_public', server_address='https://global.daf-apis.com', auth_token=tok, write_server_cache=False); c.version = 1926
N = c.materialize.query_table('nucleus_detection_v0', materialization_version=1926, limit=20); r = int(N[N['pt_root_id'] != 0]['pt_root_id'].iloc[0])
sk = c.skeleton.get_skeleton(r, skeleton_version=4, output_format='dict')
assert 'compartment' in sk and len(sk['vertices']) > 10, list(sk.keys())
import numpy as np; comp = np.asarray(sk['compartment']); print('SKELETON OK: root %d, %d vertices, compartments %s' % (r, len(sk['vertices']), dict(zip(*np.unique(comp, return_counts=True)))))
PYEOF
tail -1 /tmp/natc_pairs_skel.txt | grep -q "^SKELETON OK" || { echo "PAIRS SETUP FAIL: a real skeleton could not be fetched: $(tail -3 /tmp/natc_pairs_skel.txt | tr '\n' ' ' | cut -c1-400)"; exit 1; }
echo "$(tail -1 /tmp/natc_pairs_skel.txt)"
(cd $K && $PY -I test_pairs.py > /tmp/natc_pairs_test.txt 2>&1); t=$(tail -1 /tmp/natc_pairs_test.txt)
echo "$t" | grep -q "PAIRS TEST: PASS" || { echo "PAIRS SETUP FAIL: the kit's test ($t; see /tmp/natc_pairs_test.txt)"; exit 1; }
echo "PAIRS SETUP OK ($t)"
