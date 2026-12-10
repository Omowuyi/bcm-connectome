natc_confirm_kit (Dec 7): Nature candidate C, the pre-registered confirmatory test on the new axons.  crisdsc0, in tmux
(tmux new -A -s natcc), about as long as pilot 1d (8.5 h at 32 processes for a table of similar size; the log prints progress).

WHAT IT IS.  Level 1d's test, byte for byte (pilot_l1d.py, pilot_l1.py, pilot_l1b.py, mic_stage1.py are the pilot-1d kit's files,
checksums in MANIFEST.md5), applied once to the table natc_pairs_kit built on crisdsc3 (the 750 new axons).  confirm_l1d.py
adds only the loader for that table and the order of operations fixed in its docstring: identifiability on this table first
(400 fresh cortices per rule at drifts 0.2 to 0.5, the same bar), the real counts last, once.
WHAT IT DECIDES.  'NATC CONFIRM: identifiability PASS; real counts GO' confirms the BCM signature on data the test never saw:
that line is the Nature paper's result.  'real counts NO GO': the signature does not replicate, and the paper says so.
'identifiability FAIL': the test does not separate the rules on this table (the real result stays sealed and does not count).
OUTPUT: run_<date>/confirm.log (the table and the verdict), confirm_sim.json, confirm_real.json; bundle confirm_run_<date>.tar.gz.
EFFECT ON RUNS IN PROGRESS: CPU only, nice 19, 32 processes; the card chain and pprop_bptt are unaffected.

TEST (ii), kit v2 (Dec 7): confirm_cotravel.py and run_cotravel.sh, the pre-registered geometry test (the dendritic co-travel
length, log-linear with presynaptic intercepts, the same covariates, drives, decision rules and bar; identifiability on the
table first, 400 cortices per rule, seed 20261208; the real lengths last and once).  Runs AFTER test (i) (run_cotravel.sh
refuses before CONFIRM FINISHED).  Verdict line 'NATC COTRAVEL: ...'.  test_cotravel.py: 6 checks (least squares with
intercepts against the explicit solution; planted BCM lengths GO, no-rule lengths not; end to end).
