natc_revcausal_kit (Dec 10): the reverse-causal control for the Nature paper, on the held-out 750-axon table (crisdsc0, no card).
Why: a referee's first objection is reverse causality: neurons that receive more synapses from these axons fire more, so a
count-to-rate effect could masquerade as a sliding-threshold signature.  Two answers.  (1) Proved in the code: a change of
overall rate cannot reach the BCM or covariance drive, which are computed from each cell's response divided by its own mean
(the run prints the invariance on the real responses).  (2) Measured: counts drawn with no rule, the targets' responses
rewritten with their measured input pattern added at 0.25 and 0.5 s.d., the drives recomputed, the level-1d test run; BCM
accepted in at most 5% (one-sided 95% upper bound) is the pre-registered null bound, the same bound as for every other null.
How it connects: same table, same base model, same decision code and bar as confirm_run_1207_161226 and the robustness runs;
nothing in the main analysis changes.  Output: rev_<date>/revcausal.log and .json; the DONE line names which strengths met the
bound.  Duration: about 1.5 h (100 cortices per strength, each recomputing the drives, 32 processes).  Runs beside the CIFAR
card run (CPU and memory only; about 5 GB per process).  Upload rev_<date>.tar.gz when the DONE line is in.
Self-test (no network, a minute): /home/omowuyi/natc_pilot1/env/bin/python -I test_revcausal.py /tmp/rct  ->  'REVCAUSAL TEST: PASS (6 of 6)'.
