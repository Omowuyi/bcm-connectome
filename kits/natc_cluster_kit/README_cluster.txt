natc_cluster_kit (Dec 10): cluster-robust standard errors for the confirmed BCM coefficient (Nature, Methods and Table 1 note).
Why: the main P values are likelihood-ratio tests over 2.6 million pairs that share 749 axons and 12,861 dendrites; a referee
will ask for inference that treats pairs of one cell as correlated.  This computes the sandwich standard error clustered by
axon, by dendrite and two-way, for condition (a) (BCM alone) and condition (g) (beyond every flexible alternative), on the
same table, model and code as the confirmation; the coefficient is unchanged, only its uncertainty is recomputed.
Run: bash run_cluster.sh (crisdsc0, foreground, about 15 to 30 minutes, one process, no card); it prints the CLUSTER lines.
Self-test: /home/omowuyi/natc_pilot1/env/bin/python -I test_cluster.py /tmp/clt -> 'CLUSTER TEST: PASS (3 of 3)'.
Reference: Cameron, Gelbach & Miller, J. Bus. Econ. Stat. 29, 238-249 (2011), the two-way clustered sandwich.
