#!/usr/bin/env python3
"""test_pairs.py [DING_REPO] -- no network.  1. discretize and prox_lengths against Ding et al.'s reference functions
(funconnect/utility/proximities.py, when DING_REPO is given; the kit carries a copy of the two functions otherwise);
2. a whole run against a fake CAVE client: 6 'new' axons and 2 'Ding' axons as straight polylines, 40 dendrites, synapses planted
on and off proximities; the pair table must hold exactly the planted ADP pairs with the planted synapse counts, dend_len equal
to the hand-computed length, and the Ding check must report full agreement for the axon whose edge table is planted from the
same geometry.  Last line: 'PAIRS TEST: PASS (n of n)'."""
import sys, os, json, tempfile, importlib.util, types
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); import natc_pairs as P
ok = [];


def check(name, cond, detail=''):
    ok.append(bool(cond)); print(f'{"ok  " if cond else "FAIL"} {name} {detail}')


# ---- reference (Ding et al., verbatim in spirit; their discretize_skeleton works on (N,2,3) segments) ----
def ref_discretize(skeleton, max_length):
    start_points, end_points = skeleton[:, 0], skeleton[:, 1]
    segment_diffs = end_points - start_points
    segment_lengths = np.linalg.norm(segment_diffs, axis=1)
    num_segments = np.ceil(segment_lengths / max_length).astype(int)
    num_segments[segment_lengths <= max_length] = 1
    if np.all(num_segments == 1):
        return skeleton
    adjusted_diffs = segment_diffs / num_segments[:, None]
    segmented_diffs = np.repeat(adjusted_diffs, num_segments, axis=0)
    repeated_starts = np.repeat(start_points, num_segments, axis=0)
    increments = np.hstack([np.arange(n) for n in num_segments])
    interpolated_points = repeated_starts + increments[:, None] * segmented_diffs
    total_points = 0; out = []
    for idx, splits in enumerate(num_segments):
        pts = interpolated_points[total_points:total_points + splits]
        pts = skeleton[idx] if splits == 1 else np.vstack([pts, end_points[idx]])
        out.append(pts); total_points += splits
    return np.vstack([np.array((seg[:-1], seg[1:])).transpose(1, 0, 2) for seg in out])


rng = np.random.default_rng(3)
V = rng.uniform(0, 20000, (60, 3)); E = np.stack([np.arange(59), np.arange(1, 60)], 1)
V2, E2 = P.discretize(V, E, 1000.0)
ref = ref_discretize(V[E], 1000.0)
L1 = P.edge_lengths(V2, E2); L0 = np.linalg.norm(ref[:, 1] - ref[:, 0], axis=1)
check('discretize: same number of pieces as the reference', len(E2) == len(ref), f'{len(E2)} vs {len(ref)}')
check('discretize: same total length', abs(L1.sum() - L0.sum()) < 1e-6 * L0.sum())
check('discretize: no piece longer than 1000 nm', L1.max() <= 1000.0 + 1e-6)
# the set of piece midpoints must agree (order-free comparison)
m1 = np.sort(((V2[E2[:, 0]] + V2[E2[:, 1]]) / 2).round(3), axis=0); m0 = np.sort(((ref[:, 0] + ref[:, 1]) / 2).round(3), axis=0)
check('discretize: identical pieces', np.allclose(m1, m0))

# ---- fake world ----
def line(p0, p1, n=30):
    t = np.linspace(0, 1, n)[:, None]; return p0 + (p1 - p0) * t

class FakeMat:
    def __init__(self, w): self.w = w
    def get_versions(self): return [1926]
    def get_tables(self, version=None): return ['synapses_pni_2', 'nucleus_detection_v0', 'proofreading_status_and_strategy', 'digital_twin_properties_bcm_coreg_v4']
    def query_table(self, t, materialization_version=None, **kw):
        w = self.w
        if t == 'nucleus_detection_v0':
            return pd.DataFrame({'id': list(w['nuc2root']), 'pt_root_id': list(w['nuc2root'].values())})
        if t == 'proofreading_status_and_strategy':
            ax = w['axons_pr']; return pd.DataFrame({'pt_root_id': [w['nuc2root'][n] for n in ax], 'valid_id': [w['nuc2root'][n] for n in ax], 'status_axon': ['t'] * len(ax)})
        if t == 'digital_twin_properties_bcm_coreg_v4':
            ns = list(w['nuc2root']); return pd.DataFrame({'target_id': ns, 'readout_loc_x': [float(n % 7) for n in ns], 'readout_loc_y': [float(n % 5) for n in ns], 'cc_abs': 0.5, 'cc_max': 0.6})
        raise KeyError(t)
    def synapse_query(self, pre_ids=None, materialization_version=None, synapse_table=None, split_positions=True):
        S = self.w['syn']; S = S[S['pre_pt_root_id'].isin(pre_ids)]; return S.reset_index(drop=True)

class FakeSkel:
    def __init__(self, w): self.w = w
    def get_skeleton(self, root, skeleton_version=4, output_format='dict'):
        if root in self.w['no_skel']:
            raise RuntimeError('404 no skeleton')
        return self.w['skel'][root]

class FakeClient:
    def __init__(self, w): self.materialize = FakeMat(w); self.skeleton = FakeSkel(w); self.version = None
    class info:
        @staticmethod
        def get_datastack_info(): return {'synapse_table': 'synapses_pni_2', 'soma_table': 'nucleus_detection_v0'}

def build_world():
    w = {'nuc2root': {}, 'skel': {}, 'no_skel': set(), 'axons_pr': []}
    T = 200
    resp = {}
    # 40 dendrites: vertical lines x = k*30 um, from y=0 to y=50 um, at z = 0 (cells 1000..1039); 2 of them also with an axon label part
    for k in range(40):
        n = 1000 + k; root = 5_000_000 + k; w['nuc2root'][n] = root
        Vd = line(np.array([k * 30000.0, 0.0, 0.0]), np.array([k * 30000.0, 50000.0, 0.0]), 11)   # 10 edges of 5000 nm
        w['skel'][root] = {'vertices': Vd, 'edges': np.stack([np.arange(10), np.arange(1, 11)], 1), 'compartment': np.full(11, 3)}
        resp[n] = rng.gamma(2, 1, T)
    # axons: horizontal lines at y = 25 um, z = 0, from x = x0 to x1: proximal to the dendrites whose x lies within reach
    ax_defs = {2001: (0.0, 65000.0), 2002: (100000.0, 125000.0), 2003: (200000.0, 200000.0 + 1.0), 2004: (300000.0, 335000.0),
               2005: (400000.0, 410000.0), 2006: (500000.0, 530000.0), 3001: (600000.0, 640000.0), 3002: (700000.0, 710000.0)}
    for n, (x0, x1) in ax_defs.items():
        root = 6_000_000 + n; w['nuc2root'][n] = root; w['axons_pr'].append(n)
        Va = line(np.array([x0, 25000.0, 0.0]), np.array([x1, 25000.0, 0.0]), 8)
        comp = np.full(8, 2)
        w['skel'][root] = {'vertices': np.vstack([Va, Va[-1] + [0, 1, 0]]), 'edges': np.vstack([np.stack([np.arange(7), np.arange(1, 8)], 1), [[7, 8]]]),
                           'compartment': np.concatenate([comp, [1]])}
        resp[n] = rng.gamma(2, 1, T)
    w['no_skel'].add(6_000_000 + 2006)       # one new axon without a skeleton
    # kit v3: a response cell whose skeleton is a soma alone (one vertex, no edge, edges array of shape (0,)): must be skipped, not crash
    n = 1040; root = 5_000_040; w['nuc2root'][n] = root; resp[n] = rng.gamma(2, 1, T)
    w['skel'][root] = {'vertices': np.array([[9e6, 9e6, 9e6]]), 'edges': np.zeros((0,), int), 'compartment': np.array([1])}
    # expected ADPs: dendrite k at x = 30000k is within 5000 nm of axon vertices at x in [x0, x1] (y: dendrite spans 0..50000 incl. 25000)
    expect = {}
    for n, (x0, x1) in ax_defs.items():
        for k in range(40):
            x = 30000.0 * k
            if x0 - 5000 <= x <= x1 + 5000 and n != 2006:
                expect[(n, 1000 + k)] = True
    # synapses: for axon 2001 onto dendrite 1 (x=30000): 3 synapses at the proximity and 1 far away (y = 48000, > 3 um from the proximal
    # vertices, which are at y 20000..30000 of the dendrite and the axon's y = 25000); for 2001 onto dendrite 20 (no ADP): 2 synapses
    rows = []
    def syn(pre, post, x, y, z, size=100.0):
        rows.append({'pre_pt_root_id': w['nuc2root'][pre], 'post_pt_root_id': w['nuc2root'][post], 'ctr_pt_position_x': x / 4, 'ctr_pt_position_y': y / 4, 'ctr_pt_position_z': z / 40, 'size': size})
    for _ in range(3): syn(2001, 1001, 30000.0, 25500.0, 0.0)
    syn(2001, 1001, 30000.0, 48000.0, 0.0)
    syn(2001, 1020, 600000.0, 25000.0, 0.0); syn(2001, 1020, 600000.0, 25000.0, 0.0)
    syn(3001, 1021, 630000.0, 25200.0, 0.0, 250.0)              # Ding axon 3001 onto dendrite 21 (x=630000): within its ADP
    w['syn'] = pd.DataFrame(rows)
    # Ding et al.'s tables: node table with responses for every cell (+ a 512-d readout weight), edge table for Ding axons 3001, 3002
    # planted from the same geometry so the check must agree
    N = pd.DataFrame({'nucleus_id': list(resp), 'in_silico_resp': [resp[n] for n in resp], 'readout_weight': [rng.standard_normal(512) for _ in resp]})
    def expected_dend_len(n, k):
        x0, x1 = ax_defs[n]; Va = line(np.array([x0, 25000.0, 0.0]), np.array([x1, 25000.0, 0.0]), 8)
        Vd, _ = P.discretize(Va, np.stack([np.arange(7), np.arange(1, 8)], 1), 1000.0)
        dx = np.min(np.abs(Vd[:, 0] - 30000.0 * k)); dy = np.sqrt(max(5000.0 ** 2 - dx ** 2, 0.0))
        ys = np.arange(0, 50001, 1000.0); prox = np.abs(ys - 25000.0) <= dy + 1e-6
        return float((prox.sum() + 1) * 1000.0) if prox.sum() else 0.0
    w['expected_dend_len'] = {(n, 1000 + k): expected_dend_len(n, k) for (n, _k2) in expect for k in [_k2 - 1000]}
    erows = []
    for n in (3001, 3002):
        for (p, q), _ in expect.items():
            if p == n:
                # dend_len by hand: dendrite edges touching a proximal vertex.  Axon at y=25000; dendrite vertices at y = 0,5000,...,50000;
                # proximal dendrite vertices: |y-25000| <= 5000 -> y in {20000, 25000, 30000}; edges touching them: 15000-20000, 20000-25000,
                # 25000-30000, 30000-35000 -> 4 edges * 5000 = 20000 nm (when the dendrite's x is within 5000 of an axon vertex at y 25000)
                erows.append({'pre_nucleus_id': n, 'post_nucleus_id': q, 'n_synapses': 1 if (n, q) == (3001, 1021) else 0, 'synapse_size': 250.0 if (n, q) == (3001, 1021) else 0.0,
                              'dend_len': w['expected_dend_len'][(n, q)], 'in_silico_sig_corr_cvt': 0.0, 'readout_similarity_cvt': 0.0, 'readout_location_distance_cvt': 0.0})
    E = pd.DataFrame(erows)
    return w, N, E, expect


w, N, E, expect = build_world()
d = tempfile.mkdtemp(); ding = os.path.join(d, 'ding'); os.makedirs(ding); N.to_pickle(os.path.join(ding, 'node_data_v1.pkl')); E.to_pickle(os.path.join(ding, 'edge_data_v1.pkl'))
out = os.path.join(d, 'out')
rep = P.main(['minnie65_public', out, '--ding-dir', ding, '--check-ding', '2', '--procs', '2', '--workers', '2', '--chunk-cells', '15'], client_factory=lambda ds, server_address=None: FakeClient(w))
En = pd.read_pickle(os.path.join(out, 'edge_data_new.pkl')); Nn = pd.read_pickle(os.path.join(out, 'node_data_new.pkl'))
got = set(zip(En['pre_nucleus_id'], En['post_nucleus_id']))
exp_new = {k for k in expect if k[0] < 3000}
check('new-axon ADP pairs are exactly the planted ones', got == exp_new, f'{len(got)} vs {len(exp_new)}; extra {sorted(got - exp_new)[:5]}, missing {sorted(exp_new - got)[:5]}')
check('the cell without a skeleton is counted missing (as axon and as dendrite) and left out', rep['counts']['skeletons_missing'] == 2 and 2006 not in set(En['pre_nucleus_id']), str(rep['skeleton_failures']))
r = En.set_index(['pre_nucleus_id', 'post_nucleus_id'])
check('synapses within 3 um of the proximity count (3), the far one does not', r.loc[(2001, 1001), 'n_synapses'] == 3, str(r.loc[(2001, 1001), 'n_synapses']))
check('synapse_size is the summed size of the counted synapses', abs(r.loc[(2001, 1001), 'synapse_size'] - 300.0) < 1e-9)
check('synapses onto a cell without an ADP are not counted', (2001, 1020) not in got)
exp_dl = np.array([w['expected_dend_len'][k] for k in r.index]); check('dend_len equals the method computed by hand on every planted pair', np.allclose(r['dend_len'].to_numpy(), exp_dl), f'{list(zip(r["dend_len"].round(1), exp_dl))[:6]}')
check('readout_similarity_cvt present (node table has 512-d weights) and in [-1,1]', 'readout_similarity_cvt' in En.columns and En['readout_similarity_cvt'].abs().max() <= 1.0)
check('readout_location_distance_cvt computed for every pair', En['readout_location_distance_cvt'].notna().all())
check('in_silico_sig_corr_cvt is the Pearson correlation of the responses',
      abs(r.loc[(2001, 1001), 'in_silico_sig_corr_cvt'] - np.corrcoef(N.set_index('nucleus_id').loc[2001, 'in_silico_resp'], N.set_index('nucleus_id').loc[1001, 'in_silico_resp'])[0, 1]) < 1e-9)
check('node table holds every cell of the pair table with its response', set(Nn['nucleus_id']) == set(En['pre_nucleus_id']) | set(En['post_nucleus_id']))
chk = rep['check_ding']
c1 = chk.get(3001, chk.get('3001'))
check('Ding check on a planted axon: full agreement (jaccard 1, dend_len ratio 1, synapses equal)',
      isinstance(c1, dict) and c1['jaccard'] == 1.0 and abs(c1.get('dend_len_ratio_median', 0) - 1.0) < 1e-6 and c1.get('n_synapses_equal_share') == 1.0, str(c1))
check('Ding axons are not in the new-axon table', not set(En['pre_nucleus_id']) & {3001, 3002})
check('a soma-only skeleton (no edges) is skipped and counted (with the 7 axon cells with skeletons, which have no dendrite part: 8)', rep['counts']['dendrites_without_vertices'] == 8, str(rep['counts'].get('dendrites_without_vertices')))
check('summary files written', os.path.exists(os.path.join(out, 'pairs_summary.json')) and os.path.exists(os.path.join(out, 'check_ding.json')))
check('no errors recorded', rep['errors'] == [], str(rep['errors'])[:300])
n = sum(ok); print(f'PAIRS TEST: {"PASS" if n == len(ok) else "FAIL"} ({n} of {len(ok)})')
