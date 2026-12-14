# A sliding-threshold rule shaped the synaptic wiring of mouse visual cortex

Code, run records and figure scripts for the paper. Everything that produced a number in the paper is here: the pair-building
pipeline on the MICrONS release, the pre-registered test and its simulated cortices, the diagnosis of the test's basis, the
confirmatory run on the 750 held-out axons, the geometric test, the robustness variants, the cluster-robust estimator, the
reverse-causal control, the figure scripts and the reference-verification script.

## Layout

| folder | what | paper |
|---|---|---|
| `kits/natc_pairs_kit` | skeletons from the CAVE service, subdivision, 5 um proximity search, co-travel length, synapse assignment, agreement check against the published table | Methods: Candidate pairs; Extended Data Fig. 7 |
| `kits/natc_pilot1d_kit` | the test (`mic_stage1.py`: rank normalisation, hinge bases, profiled fixed-effects Poisson, likelihood-ratio tests, folds; `pilot_l1.py`, `pilot_l1d.py`: simulated cortices, the decision rule, the identifiability series) | Fig. 2; Extended Data Table 1a; Supplementary Table 1 |
| `kits/natc_diag1d` | the diagnosis of the alternative-term basis on the cortices on which the previous version failed | Extended Data Fig. 1; Fig. 2d |
| `kits/natc_confirm_kit` | the confirmatory run on the held-out table (`confirm_l1d.py`) and the geometric test (`confirm_cotravel.py`) | Figs 2 and 3; Extended Data Table 1b; Supplementary Table 2 |
| `kits/natc_robust_kit` | the eight robustness variants, each with its own identifiability check | Fig. 5a,b,d,e; Extended Data Fig. 3 |
| `kits/natc_cluster_kit` | sandwich standard errors clustered by axon, by dendrite and two-way | Fig. 5c |
| `kits/natc_revcausal_kit` | the reverse-causal control (input pattern imprinted on the targets' responses) | Methods: Reverse-causal control; Extended Data Fig. 6 |
| `kits/fig1a_kit` | the Fig. 1a pair rendered from the cached skeletons, with the proximity recomputed by the pipeline's own geometry | Fig. 1a |
| `kits/natc_refs_kit` | verification of every candidate reference against Crossref; `verified_references.txt` is the verified list | References |
| `figures/` | Figs 1 to 5 (`fig1.py` to `fig5.py`), Extended Data Figs 1 to 9 (`edfigs.py` for 1 to 5 and 7, `ed6.py` for the reverse-causal control, `ed89.py` for 8 and 9) and the Extended Data Table 1 image (`edtable1.py`) at Nature specification (`style.py`: 180 mm wide, at most 170 mm deep, 5 to 7 pt, Okabe-Ito palette); `rawdep.py` computes the raw-dependence ratios of Fig. 4 (`results/fig4/rawdep.json`); `ed_new_data.py` computes the descriptive breakdown of Extended Data Figs 8 and 9 (`results/ed89/ed_new.json`); outputs in `figures/out` | all figures |
| `results/` | the run records the figures and tables are drawn from: logs and result files of pilot1d, diag1d, confirm, cotravel, robust (`robust.json` the variants, `robust_exc.json` the excitatory-only variants of the count and geometric tests), the pair-pipeline agreement check, the Fig. 4 bins and ratios, the reverse-causal control, the Fig. 1 export, the descriptive breakdown (`ed89`) and the two strength series of Extended Data Table 1 (`ed_table1`) | every number |

Every kit carries a self-test (`test_*.py`), a run script (`run_*.sh`), a status script and `MANIFEST.md5`, the checksums of the
frozen files named in the pre-registration. The kits run on a single server with 32 processes; the python needs numpy, scipy,
pandas and, for the pair pipeline, caveclient.

## Reproducing the figures

```
export NATC_RESULTS=$PWD/results        # the run records in this repository
python3 figures/fig2.py; python3 figures/fig3.py; python3 figures/fig4.py; python3 figures/fig5.py
python3 figures/ed6.py; python3 figures/ed89.py; python3 figures/edtable1.py
```

`figures/fig1.py`, `rawdep.py`, `ed_new_data.py` and `edfigs.py` (Extended Data Fig. 5) also need the held-out pair table and the per-pair drives
(`pairs/node_data_new.pkl`, `pairs/edge_data_new.pkl`, `fig4/pv.npz`), which `kits/natc_pairs_kit` rebuilds from the public MICrONS release and which are available from the author on reasonable request (too large for this repository); `NATC_DATA` points to them:

```
export NATC_DATA=/path/to/the/pair/data
python3 figures/rawdep.py; python3 figures/fig1.py; python3 figures/edfigs.py; python3 figures/ed_new_data.py
```

## Order of operations

1. `natc_pairs_kit` builds the held-out pair table (after the test was fixed).
2. `natc_pilot1d_kit` and `natc_diag1d` are the exploratory work that fixed the test.
3. `natc_confirm_kit` re-establishes identifiability on the held-out table and reads the real counts once; `confirm_cotravel.py` does the same for the geometry.
4. `natc_robust_kit`, `natc_cluster_kit` and `natc_revcausal_kit` are the checks run after the confirmatory result.
5. `figures/` draws everything from `results/`.

## Licence

MIT (see LICENSE).
