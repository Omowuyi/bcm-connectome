#!/bin/bash
# run_refs.sh -- crisdsc0: verify the candidate reference lists against Crossref; ~5 min in all; writes refs_out/ (Nature, 194
# candidates) and refs_ml_out/ (NMI and NeurIPS, 46 candidates), each with refs.json, refs.txt, unverified.txt, and one tar.
cd "$(dirname "$0")"
python3 refs_verify.py candidates.txt refs_out 2>&1 | tee refs_out.log
python3 refs_verify.py candidates_ml.txt refs_ml_out 2>&1 | tee refs_ml_out.log
tar czf natc_refs_out.tar.gz refs_out refs_out.log refs_ml_out refs_ml_out.log && echo "bundle: $(pwd)/natc_refs_out.tar.gz"
