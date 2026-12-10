natc_pilot1d_kit -- crisdsc0, no card, no sudo.  Nature candidate C, identifiability pilot level 1d.
WHY: level 1c failed at drift 0.25 (COV and COVHEBB 13/400 false GO, bound 0.051 > 0.05).  The level-1d diagnosis
(natc_diag1d, run_1205_170121, on the same cortices) found the cause: level 1c's flexible terms are hinges of the raw drives at
the 5..95% quantiles, and in COV-made cortices the BCM-beyond coefficient under them averages +0.004 (4 s.e. above 0; a correct
null gives 0).  Hinges of the rank-normal drives at knots 1..99% give 0.000 +- 0.001 at drifts 0.2 and 0.25 with BCM power
intact.  Level 1d is level 1c with that one change (pilot_l1d.py's header); the bar is unchanged; fresh cortices (seed 20261206).
WHAT IT DECIDES: PILOT1D PASS -> the test is identifiable at drifts 0.2 to 0.5 and candidate C goes to pre-registration (the real
counts GO under every form of the test so far: 1d's verdict on them is reported too).  FAIL -> the rows that fail say where.
RUN (crisdsc0; about 4 to 5 hours with 32 processes, as 1b and 1c; the terminal must stay open, or run it in tmux):
  tar xzf natc_pilot1d_kit.tar.gz -C /home/omowuyi && bash /home/omowuyi/natc_pilot1d_kit/run_pilot1d.sh
  status: bash /home/omowuyi/natc_pilot1d_kit/status_pilot1d.sh ; bundle /home/omowuyi/natc_pilot1d/pilot1d_run_<date>.tar.gz
EFFECT ON RUNS IN PROGRESS: 32 processes at nice 19 beside the chain, the NMI runs and the baseline jobs.
