natc_pairs_kit (Dec 7): Nature candidate C, step 2 of the census: the candidate-pair table of the NEW axons.  crisdsc3.

WHY
The identifiability test passed (level 1d, Dec 6), and the real counts of Ding et al.'s 148 axons GO under it, but those counts
were looked at while the test was being built, so they are exploratory.  The Dec 3 census found 750 axon-proofread cells with a
digital-twin response that are not among the 148: their synapse counts have never been tested.  This kit builds their
candidate-pair table in Ding et al.'s own form, so that the pre-registered level-1d test can be run on it once, by
natc_confirm_kit (crisdsc0).  GO there is the paper's confirmed discovery.

WHAT IT DOES (natc_pairs.py; Ding et al.'s method from github.com/cajal/microns-funconn-2025, methods/compute_proximities.ipynb)
  skeletons of the 750 axons and of every response cell (about 12,900 dendrites) from the CAVE skeleton service (version 4,
    compartment labels), cached in skel/ (a rerun reuses them); a cell without a skeleton is counted and left out
  edges discretised to at most 1,000 nm; an axon-dendrite proximity is a vertex pair within 5,000 nm; dend_len is the length of
    the dendritic edges touching a proximal vertex (their filter_edges); synapses of the pair within 3,000 nm of a proximal vertex
    are counted; synapse_size is their summed size
  covariates as Ding et al.'s: in_silico_sig_corr_cvt, readout_location_distance_cvt (digital-twin tables), readout_similarity_cvt
    only if the node table holds the 512-d readout weights (the summary says which)
  --check-ding 5: five of Ding et al.'s own axons recomputed with this pipeline and compared with their edge table (pair-set
    Jaccard, dend_len ratio and rank correlation, synapse-count agreement) -> check_ding.json.  That is how far our table is
    from theirs; it goes in the paper's methods.
  no rule predictor and no test is computed here

OUTPUT (/data/omowuyi/natc_pairs): edge_data_new.pkl, node_data_new.pkl (the schema the test reads), pairs_summary.txt/.json
(counts: axons, cells, ADP pairs, connected pairs, synapses, missing skeletons), check_ding.json, bundle natc_pairs_out.tar.gz.
STATUS last line 'NATC PAIRS FINISHED: NATC PAIRS DONE; bundle ...'.

DURATION: not measured.  The skeleton step prints 'skeletons: N of 13,6xx' every 500, so the rate is visible within minutes
(status_pairs.sh); the proximity step prints one line per dendrite chunk of 400 cells (about 33 chunks).  Expect hours.
A quick look first: NATC_MAXPRE=20 ./run_pairs.sh (20 axons; the dendrites are still all downloaded and cached).

WHAT IT DECIDES: nothing by itself.  It produces the held-out table; natc_confirm_kit decides.
EFFECT ON RUNS IN PROGRESS: none (CPU only, nice 10, no card; stage B on crisdsc3 keeps running).
UPLOAD when FINISHED: natc_pairs_out.tar.gz to the laptop, then to crisdsc0 for natc_confirm_kit (commands in the message).

KIT v2 (Dec 7 01:40).  The Dec 6 23:37 run fetched no skeleton: caveclient's skeleton client imports cloud-volume, which the
census environment did not have, so every fetch raised ImportError and was retried; the kit only reported failures at the end.
v2: setup_pairs.sh installs cloud-volume and fetches one real skeleton through the service before anything else ('SKELETON OK'
with its compartment counts); natc_pairs.py fetches the first skeleton alone and stops on an error, logs every failure as it
happens, and stops if the first 50 fail.  Nothing else changed (test 18 of 18).  The killed run left nothing to reuse (skel/ empty).

KIT v3 (Dec 7 07:20).  The v2 run fetched every skeleton (12,863 cached, 03:12) and stopped in the proximity step on a cell
whose skeleton is a soma alone (no edge: an edges array of shape (0,)).  v3 reshapes edges and vertices (test 19 of 19).  A rerun
reuses the cached skeletons and goes straight to the proximities.
