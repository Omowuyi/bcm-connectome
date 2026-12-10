#!/usr/bin/env python3
"""natc_pairs.py DATASTACK OUT_DIR --ding-dir DIR [--max-pre N] [--check-ding K] [--workers W] [--procs P] [--version V]

Nature candidate C, step 2: the candidate-pair table of the NEW axons (the axon-proofread cells with a digital-twin response
that are not among Ding et al. 2025's 148 presynaptic cells; the Dec 3 census counted 750), built with Ding et al.'s own
proximity method (github.com/cajal/microns-funconn-2025, methods/compute_proximities.ipynb, funconnect/utility/proximities.py):
  skeletons discretised so that no edge is longer than 1,000 nm; an axon-dendrite proximity (ADP) is a pair of vertices within
  5,000 nm (KDTree query_ball); the pair's dendritic co-travel length dend_len is the summed length of the dendritic edges that
  touch a proximal vertex (filter_edges semantics; axon_len likewise); a synapse of the pair counts when it lies within 3,000 nm
  of a proximal vertex of that pair; synapse_size is the summed 'size' of the counted synapses.
Skeletons come from the CAVE skeleton service (version 4, with compartment labels: 2 axon, 3 basal and 4 apical dendrite);
Ding et al. used their own proofread axon and NEURD dendrite skeletons, so --check-ding K recomputes K of Ding et al.'s own
axons with this pipeline and reports how its pair set and dend_len agree with their edge table: that number says how far this
table is from theirs, and it goes into the paper.
Covariates, as in Ding et al.'s edge table: in_silico_sig_corr_cvt (Pearson correlation of the two cells' digital-twin responses
in the node table), readout_location_distance_cvt (Euclidean distance of readout_loc_x/y from the digital-twin properties
tables, visual degrees), readout_similarity_cvt (cosine similarity of the 512-d readout weight vectors) ONLY if the node table
holds such vectors; otherwise the column is absent and the summary says so (the test is then pre-registered without it).
No rule predictor and no test is computed here.  Writes OUT_DIR/edge_data_new.pkl, node_data_new.pkl (the schema pilot_l1d's
loader reads), pairs_summary.json/.txt, skel/ (cached skeletons), check_ding.json.  A step that fails is recorded under
"errors"; a missing skeleton is recorded per cell and the cell is left out (counted).
Kit v2 (Dec 7): the first skeleton is fetched alone and an error stops the run; failures are logged as they happen.
Kit v3 (Dec 7 07:20): a skeleton with no edge (a soma alone, edges of shape (0,)) stopped the proximity step; edges are reshaped."""
import sys, os, json, time, argparse, traceback, math
import numpy as np, pandas as pd
from scipy.spatial import KDTree
from concurrent.futures import ThreadPoolExecutor, as_completed

ap = argparse.ArgumentParser()
ap.add_argument('datastack'); ap.add_argument('out')
ap.add_argument('--ding-dir', required=True)
ap.add_argument('--version', type=int, default=None)
ap.add_argument('--max-pre', type=int, default=0, help='0: every new axon; N: the first N (a quick look)')
ap.add_argument('--max-post', type=int, default=0, help='0: every response cell; N: the first N (test only)')
ap.add_argument('--check-ding', type=int, default=5, help="K of Ding et al.'s own axons recomputed with this pipeline (0: skip)")
ap.add_argument('--workers', type=int, default=8, help='parallel skeleton downloads')
ap.add_argument('--procs', type=int, default=16, help='processes for the proximity computation')
ap.add_argument('--chunk-cells', type=int, default=400, help='dendrites per KDTree chunk')
ap.add_argument('--server', default=None)
ap.add_argument('--radius', type=float, default=5000.0); ap.add_argument('--syn-radius', type=float, default=3000.0)
ap.add_argument('--max-edge', type=float, default=1000.0)
SERVERS = {'minnie65_public': 'https://global.daf-apis.com', 'v1dd_public': 'https://global.em.brain.allentech.org'}
if os.environ.get('NATC_SERVERS'):
    SERVERS = json.loads(os.environ['NATC_SERVERS'])
NM_PER_VX = np.array([4.0, 4.0, 40.0])
AXON, DEND = (2,), (3, 4)
TRUE = {'true', 't', '1', 'yes'}


def as_bool(s):
    return s.map(lambda x: x is True or (isinstance(x, np.bool_) and bool(x)) or str(x).strip().lower() in TRUE)


# ---- Ding et al.'s geometry (funconnect/utility/proximities.py), vectorised where their loops were slow ----
def discretize(vertices, edges, max_length):
    """Edges longer than max_length are split into equal pieces (their discretize_skeleton); returns new vertices, edges."""
    vertices = np.asarray(vertices, float).reshape(-1, 3); edges = np.asarray(edges, int).reshape(-1, 2)
    if len(edges) == 0:
        return vertices, edges
    a, b = vertices[edges[:, 0]], vertices[edges[:, 1]]
    n = np.ceil(np.linalg.norm(b - a, axis=1) / max_length).astype(int); n[n < 1] = 1
    V = [vertices]; E = []; base = len(vertices)
    for k in np.unique(n):
        sel = np.nonzero(n == k)[0]
        if k == 1:
            E.append(edges[sel]); continue
        a_, b_ = a[sel], b[sel]
        for t in range(1, k):
            V.append(a_ + (b_ - a_) * (t / k))
        # vertex index of piece t of edge sel[m]: base + (t-1)*len(sel) + m
        first = np.stack([edges[sel, 0], base + np.arange(len(sel))], 1); E.append(first)
        for t in range(1, k - 1):
            E.append(np.stack([base + (t - 1) * len(sel) + np.arange(len(sel)), base + t * len(sel) + np.arange(len(sel))], 1))
        E.append(np.stack([base + (k - 2) * len(sel) + np.arange(len(sel)), edges[sel, 1]], 1))
        base += (k - 1) * len(sel)
    return np.vstack(V), np.vstack(E)


def edge_lengths(vertices, edges):
    return np.linalg.norm(vertices[edges[:, 1]] - vertices[edges[:, 0]], axis=1)


def compartment_part(sk, labels):
    """vertices and edges of one compartment of a skeleton-service skeleton (edges with both ends in it)."""
    comp = np.asarray(sk['compartment']).ravel(); keep = np.isin(comp, labels)
    idx = np.full(len(comp), -1); idx[keep] = np.arange(keep.sum())
    E = np.asarray(sk['edges'], int).reshape(-1, 2)            # kit v3: a skeleton with no edge (a soma alone) is a (0,) array
    E = E[keep[E[:, 0]] & keep[E[:, 1]]]
    return np.asarray(sk['vertices'], float).reshape(-1, 3)[keep], idx[E]


def prox_lengths(vertices, edges, prox_idx):
    """Ding et al.'s filter_edges + compute_skeletal_length: the length of the edges touching a proximal vertex."""
    if len(prox_idx) == 0 or len(edges) == 0:
        return 0.0
    m = np.zeros(len(vertices), bool); m[prox_idx] = True
    e = edges[m[edges[:, 0]] | m[edges[:, 1]]]
    return float(edge_lengths(vertices, e).sum())


class Skel:
    """cached skeletons: OUT/skel/<root>.npz with vertices, edges, compartment"""
    def __init__(self, client, out, max_edge):
        self.c = client; self.d = os.path.join(out, 'skel'); os.makedirs(self.d, exist_ok=True); self.max_edge = max_edge

    def fetch(self, root):
        f = os.path.join(self.d, f'{root}.npz')
        if os.path.exists(f):
            return 'cached'
        last = None
        for attempt in range(4):
            try:
                sk = self.c.skeleton.get_skeleton(int(root), skeleton_version=4, output_format='dict')
                if 'compartment' not in sk:
                    return 'no compartment labels'
                np.savez_compressed(f + '.tmp.npz', vertices=np.asarray(sk['vertices'], np.float32), edges=np.asarray(sk['edges'], np.int32),
                                    compartment=np.asarray(sk['compartment'], np.int8))
                os.replace(f + '.tmp.npz', f); return 'fetched'
            except Exception as e:
                last = repr(e)[:200]; time.sleep(2 + 3 * attempt)
        return 'ERROR ' + str(last)

    def part(self, root, labels):
        z = np.load(os.path.join(self.d, f'{root}.npz'))
        V, E = compartment_part({'vertices': z['vertices'], 'edges': z['edges'], 'compartment': z['compartment']}, labels)
        return discretize(V, E, self.max_edge)


G = {}   # the dendrite chunk, shared with the worker processes by fork (not pickled per job)


def proximities_for_axon(ax_root):
    """one axon against the current dendrite chunk: returns {post: (dend_len, axon_len, proximal vertices (K,3))}"""
    axV, axE = G['axons'][ax_root]
    hits = G['tree'].query_ball_point(axV, r=G['radius'])
    ax_prox = {}; d_prox = {}
    for i, h in enumerate(hits):
        for j in h:
            o = G['own'][j]
            d_prox.setdefault(o, set()).add(j); ax_prox.setdefault(o, set()).add(i)
    out = {}
    for o, dj in d_prox.items():
        root = G['roots'][o]
        dV, dE, off = G['by_root'][root]
        dj_local = np.array(sorted(dj)) - off
        ai = np.array(sorted(ax_prox[o]))
        pv = np.unique(np.vstack([dV[dj_local], axV[ai]]).astype(np.float32), axis=0)
        out[root] = (prox_lengths(dV, dE, dj_local), prox_lengths(axV, axE, ai), pv)
    return ax_root, out


def main(argv=None, client_factory=None):
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    rep = {'datastack': a.datastack, 'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'errors': [], 'counts': {}, 'args': vars(a)}
    lines = []

    def say(m):
        print(f'[{time.strftime("%H:%M:%S")}] {m}', flush=True); lines.append(m)

    def err(step, e):
        rep['errors'].append({'step': step, 'error': repr(e)[:300], 'trace': traceback.format_exc()[-1500:]}); say(f'ERROR in {step}: {e!r}')

    def save():
        json.dump(rep, open(os.path.join(a.out, 'pairs_summary.json'), 'w'), indent=1, default=str)
        open(os.path.join(a.out, 'pairs_summary.txt'), 'w').write('\n'.join(lines) + '\n')

    # 0. Ding et al.'s tables
    Nd = pd.read_pickle(os.path.join(a.ding_dir, 'node_data_v1.pkl')); Ed = pd.read_pickle(os.path.join(a.ding_dir, 'edge_data_v1.pkl'))
    rep['ding_node_columns'] = list(Nd.columns); rep['ding_edge_columns'] = list(Ed.columns)
    say(f'Ding et al. node table: {len(Nd)} rows, columns {list(Nd.columns)}')
    say(f'Ding et al. edge table: {len(Ed)} rows, columns {list(Ed.columns)}')
    has = Nd['in_silico_resp'].map(lambda x: x is not None and np.size(x) > 0)
    Nd = Nd[has].copy(); Nd['nucleus_id'] = Nd['nucleus_id'].astype(np.int64)
    resp = {int(n): np.asarray(r, float).ravel() for n, r in zip(Nd['nucleus_id'], Nd['in_silico_resp'])}
    pre_ding = set(Ed['pre_nucleus_id'].astype(np.int64))
    wcol = None
    for c in Nd.columns:
        if c in ('nucleus_id', 'in_silico_resp'):
            continue
        v = Nd[c].iloc[0]
        if hasattr(v, '__len__') and not isinstance(v, str) and np.size(v) == 512:
            wcol = c; break
    rep['readout_weight_column'] = wcol
    say(f"readout weight vectors (512-d) in the node table: {wcol or 'NONE: readout_similarity_cvt will be absent'}")
    weights = {int(n): np.asarray(w, float).ravel() for n, w in zip(Nd['nucleus_id'], Nd[wcol])} if wcol else {}

    # 1. CAVE
    server = a.server or SERVERS.get(a.datastack); rep['server'] = server
    if client_factory is None:
        import caveclient
        from caveclient import CAVEclient
        from caveclient.auth import server_token_filename
        tok = None
        try:
            tok = json.load(open(server_token_filename(server))).get('token')
        except Exception:
            pass
        if not tok:
            print(f'no CAVE token saved for {server}; run natc_token.py'); sys.exit(1)
        client = CAVEclient(a.datastack, server_address=server, auth_token=tok, write_server_cache=False)
    else:
        client = client_factory(a.datastack, server_address=server)
    mat = client.materialize
    vers = mat.get_versions(); vers = sorted(int(v) for v in (vers.keys() if isinstance(vers, dict) else vers))
    v = a.version if a.version is not None else max(vers); client.version = v; rep['version'] = v
    tables = sorted(mat.get_tables(version=v))
    info = client.info.get_datastack_info() if hasattr(client, 'info') else {}
    syn_table = info.get('synapse_table') or next(t for t in tables if t.startswith('synapses'))
    nuc_table = info.get('soma_table') or next(t for t in tables if t.startswith('nucleus_detection'))
    say(f'datastack {a.datastack} version {v}; synapse table {syn_table}; nucleus table {nuc_table}')
    q = lambda t, **kw: mat.query_table(t, materialization_version=v, **kw)
    N = q(nuc_table)[['id', 'pt_root_id']]; N = N[N['pt_root_id'] != 0]
    one = N.groupby('pt_root_id')['id'].transform('size') == 1
    root2nuc = dict(zip(N.loc[one, 'pt_root_id'].astype(np.int64), N.loc[one, 'id'].astype(np.int64)))
    nuc2root = {n: r for r, n in root2nuc.items()}
    P = None
    for t in ('proofreading_status_and_strategy', 'proofreading_status_public_release'):
        if t in tables:
            P = q(t); break
    ax = P[as_bool(P['status_axon'])]
    if 'valid_id' in ax.columns:
        ax = ax[ax['valid_id'].astype(np.int64) == ax['pt_root_id'].astype(np.int64)]
    ax_nuc = {root2nuc[r] for r in ax['pt_root_id'].astype(np.int64) if r in root2nuc}
    new = sorted((ax_nuc - pre_ding) & set(resp))
    posts_all = sorted(set(resp) & set(nuc2root))
    if a.max_pre:
        new = new[:a.max_pre]
    if a.max_post:
        posts_all = posts_all[:a.max_post]
    rep['counts'].update(new_axons=len(new), response_cells_with_root=len(posts_all), ding_presynaptic=len(pre_ding))
    say(f'new axons (axon-proofread, response, not Ding et al.\'s): {len(new)}; candidate postsynaptic cells (every response cell with one nucleus and a root): {len(posts_all)}')

    # 2. digital-twin properties: readout location, cc_abs, cc_max
    loc = {}; cc = {}
    for t in tables:
        if 'digital_twin' not in t.lower():
            continue
        try:
            D = q(t)
            key = 'target_id' if 'target_id' in D.columns else None
            nid = D[key].astype(np.int64) if key else D['pt_root_id'].astype(np.int64).map(root2nuc)
            for n, x, y, ca, cm in zip(nid, D.get('readout_loc_x', np.nan), D.get('readout_loc_y', np.nan), D.get('cc_abs', np.nan), D.get('cc_max', np.nan)):
                if pd.isna(n) or int(n) in loc:
                    continue
                loc[int(n)] = (float(x), float(y)); cc[int(n)] = (float(ca), float(cm))
            say(f'digital-twin table {t}: {len(D)} rows; readout locations known for {len(loc)} cells so far')
        except Exception as e:
            err(f'digital-twin table {t}', e)
    rep['counts']['cells_with_readout_location'] = len(loc)

    # 3. skeletons
    S = Skel(client, a.out, a.max_edge)
    pres_check = sorted(pre_ding & set(nuc2root))[:a.check_ding] if a.check_ding else []
    need = [(n, 'axon') for n in new + pres_check] + [(n, 'dend') for n in posts_all]
    status = {}
    # kit v2: the first skeleton is fetched alone; an error there (as on Dec 7: caveclient needs cloud-volume) stops the run at
    # once instead of after 13,000 retries; every later failure is written to the log as it happens (the first 30 in full)
    n0, k0 = need[0]; r0 = S.fetch(nuc2root[n0]); status[(n0, k0)] = r0
    if r0 not in ('cached', 'fetched'):
        say(f'STOP: the first skeleton (cell {n0}, root {nuc2root[n0]}) could not be fetched: {r0}'); rep['errors'].append({'step': 'skeleton', 'error': r0}); save(); return rep
    say(f'  first skeleton fetched (cell {n0}: {r0}); downloading the rest with {a.workers} workers')
    nfail = 0
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(S.fetch, nuc2root[n]): (n, k) for n, k in need[1:]}
        done = 1
        for f in as_completed(futs):
            n, k = futs[f]; status[(n, k)] = f.result(); done += 1
            if status[(n, k)] not in ('cached', 'fetched'):
                nfail += 1
                if nfail <= 30:
                    say(f'  skeleton failure {nfail}: cell {n} ({k}): {status[(n, k)]}')
                if nfail == 50 and nfail == done - 1:
                    say('STOP: the first 50 skeletons after the first all failed; see the failures above'); rep['errors'].append({'step': 'skeleton', 'error': 'first 50 failed'}); save()
                    ex.shutdown(wait=False, cancel_futures=True); return rep
            if done % 500 == 0 or done == len(need):
                say(f'  skeletons: {done} of {len(need)} ({nfail} failed so far)')
    bad = {f'{n}:{k}': s for (n, k), s in status.items() if s not in ('cached', 'fetched')}
    rep['skeleton_failures'] = bad; rep['counts']['skeletons_missing'] = len(bad)
    say(f'skeletons: {len(need) - len(bad)} available, {len(bad)} missing (listed in pairs_summary.json)')
    new_ok = [n for n in new if status[(n, 'axon')] in ('cached', 'fetched')]
    posts_ok = [n for n in posts_all if status[(n, 'dend')] in ('cached', 'fetched')]
    save()

    # 4. proximities, dendrites in chunks
    def axon_part(n):
        V, E = S.part(nuc2root[n], AXON); return V, E
    axons = {}
    for n in new_ok + [p for p in pres_check if status.get((p, 'axon')) in ('cached', 'fetched')]:
        V, E = axon_part(n)
        if len(V) == 0:
            bad[f'{n}:axon'] = 'no axon vertices'; continue
        axons[n] = (V, E)
    rep['counts']['axons_with_vertices'] = len([n for n in new_ok if n in axons])
    pairs = {}   # (pre, post) -> [dend_len, axon_len, prox_vertices]
    empty_dend = 0
    for c0 in range(0, len(posts_ok), a.chunk_cells):
        chunk = posts_ok[c0:c0 + a.chunk_cells]
        parts = []; owner = []; roots = []; by_root = {}; off = 0
        for n in chunk:
            V, E = S.part(nuc2root[n], DEND)
            if len(V) == 0:
                empty_dend += 1; continue
            parts.append(V); owner.append(np.full(len(V), len(roots))); by_root[n] = (V, E, off); roots.append(n); off += len(V)
        if not parts:
            continue
        data = np.vstack(parts); own = np.concatenate(owner)
        G.update(axons=axons, tree=KDTree(data), own=own, roots=roots, by_root=by_root, radius=a.radius)
        if a.procs > 1:
            import multiprocessing as mp
            with mp.get_context('fork').Pool(a.procs) as pool:
                res = pool.map(proximities_for_axon, list(axons), chunksize=2)
        else:
            res = [proximities_for_axon(n) for n in axons]
        for pre, out in res:
            for post, (dl, al, pv) in out.items():
                if post == pre:
                    continue
                pairs[(pre, post)] = [dl, al, pv]
        say(f'  proximities: dendrite chunk {c0 // a.chunk_cells + 1} of {math.ceil(len(posts_ok) / a.chunk_cells)}; ADP pairs so far {len(pairs)}')
    rep['counts'].update(dendrites_without_vertices=empty_dend, adp_pairs_all=len(pairs))

    # 5. synapses of the axons; a synapse counts when within syn_radius of a proximal vertex of its pair
    syn_n = {}; syn_size = {}; tot = 0; counted = 0
    roots_all = [nuc2root[n] for n in axons]
    for i in range(0, len(roots_all), 10):
        ch = roots_all[i:i + 10]
        try:
            Sy = mat.synapse_query(pre_ids=ch, materialization_version=v, synapse_table=syn_table, split_positions=True)
        except Exception as e:
            err(f'synapse query {i}', e); continue
        tot += len(Sy)
        pre_n = Sy['pre_pt_root_id'].astype(np.int64).map(root2nuc); post_n = Sy['post_pt_root_id'].astype(np.int64).map(root2nuc)
        if 'ctr_pt_position_x' in Sy.columns:
            pos = Sy[['ctr_pt_position_x', 'ctr_pt_position_y', 'ctr_pt_position_z']].to_numpy(float) * NM_PER_VX
        else:
            pos = np.vstack([np.asarray(p, float) for p in Sy['ctr_pt_position']]) * NM_PER_VX
        size = Sy['size'].to_numpy(float) if 'size' in Sy.columns else np.ones(len(Sy))
        for k in range(len(Sy)):
            if pd.isna(pre_n.iloc[k]) or pd.isna(post_n.iloc[k]):
                continue
            key = (int(pre_n.iloc[k]), int(post_n.iloc[k]))
            if key not in pairs:
                continue
            pv = pairs[key][2]
            if np.min(np.linalg.norm(pv - pos[k], axis=1)) <= a.syn_radius:
                syn_n[key] = syn_n.get(key, 0) + 1; syn_size[key] = syn_size.get(key, 0.0) + size[k]; counted += 1
    rep['counts'].update(synapses_of_axons=tot, synapses_counted_in_adp=counted, connected_adp_pairs=len(syn_n))
    say(f'synapses of the axons: {tot}; counted within {a.syn_radius:.0f} nm of a proximity: {counted}; connected ADP pairs {len(syn_n)}')

    # 6. covariates and the tables
    def sigcorr(p, q):
        x, y = resp[p], resp[q]
        if x.std() == 0 or y.std() == 0:
            return 0.0
        return float(np.corrcoef(x, y)[0, 1])
    rows = []
    for (pre, post), (dl, al, pv) in pairs.items():
        r = {'pre_nucleus_id': pre, 'post_nucleus_id': post, 'n_synapses': syn_n.get((pre, post), 0), 'synapse_size': syn_size.get((pre, post), 0.0),
             'dend_len': dl, 'axon_len': al, 'in_silico_sig_corr_cvt': sigcorr(pre, post),
             'readout_location_distance_cvt': float(np.hypot(loc[pre][0] - loc[post][0], loc[pre][1] - loc[post][1])) if pre in loc and post in loc else np.nan}
        if wcol:
            w1, w2 = weights.get(pre), weights.get(post)
            r['readout_similarity_cvt'] = float(w1 @ w2 / (np.linalg.norm(w1) * np.linalg.norm(w2))) if w1 is not None and w2 is not None else np.nan
        if post in cc:
            r['post_cc_abs'], r['post_cc_max'] = cc[post]
        r['ding_axon'] = pre in pre_ding
        rows.append(r)
    E = pd.DataFrame(rows)
    En = E[~E['ding_axon']].drop(columns=['ding_axon']).reset_index(drop=True)
    cells = sorted(set(En['pre_nucleus_id']) | set(En['post_nucleus_id']))
    Nn = pd.DataFrame({'nucleus_id': cells, 'in_silico_resp': [resp[c] for c in cells]})
    En.to_pickle(os.path.join(a.out, 'edge_data_new.pkl')); Nn.to_pickle(os.path.join(a.out, 'node_data_new.pkl'))
    rep['counts'].update(new_pairs=len(En), new_connected=int((En['n_synapses'] > 0).sum()), new_synapses=int(En['n_synapses'].sum()),
                         new_pairs_with_location=int(En['readout_location_distance_cvt'].notna().sum()),
                         new_pairs_dend_len_positive=int((En['dend_len'] > 0).sum()), new_pre_cells=int(En['pre_nucleus_id'].nunique()),
                         new_post_cells=int(En['post_nucleus_id'].nunique()))
    say(f"new-axon table: {len(En)} ADP pairs from {En['pre_nucleus_id'].nunique()} axons onto {En['post_nucleus_id'].nunique()} cells; "
        f"connected {int((En['n_synapses'] > 0).sum())}; synapses {int(En['n_synapses'].sum())}; readout location for {int(En['readout_location_distance_cvt'].notna().sum())} pairs")
    say(f"for comparison, Ding et al.: {len(Ed)} pairs from {Ed['pre_nucleus_id'].nunique()} axons, "
        f"connected {int((Ed['n_synapses'] > 0).sum()) if 'n_synapses' in Ed.columns else '?'}")

    # 7. the check against Ding et al.'s own axons
    chk = {}
    for p in pres_check:
        if p not in axons:
            chk[int(p)] = 'no skeleton'; continue
        ours = E[(E['pre_nucleus_id'] == p)].set_index('post_nucleus_id'); theirs = Ed[Ed['pre_nucleus_id'] == p].set_index('post_nucleus_id')
        theirs = theirs[theirs.index.isin(posts_ok)]
        both = ours.index.intersection(theirs.index)
        d = {'our_pairs': int(len(ours)), 'their_pairs_in_our_post_set': int(len(theirs)), 'common': int(len(both)),
             'jaccard': float(len(both) / max(1, len(set(ours.index) | set(theirs.index))))}
        if len(both) >= 1 and 'dend_len' in theirs.columns:
            d['dend_len_ratio_median'] = float(np.median(ours.loc[both, 'dend_len'].to_numpy() / np.maximum(theirs.loc[both, 'dend_len'].to_numpy(float), 1e-9)))
            if len(both) >= 3:
                d['dend_len_spearman'] = float(pd.Series(ours.loc[both, 'dend_len'].to_numpy()).corr(pd.Series(theirs.loc[both, 'dend_len'].to_numpy(float)), method='spearman'))
        if 'n_synapses' in theirs.columns and len(both):
            d['n_synapses_equal_share'] = float((ours.loc[both, 'n_synapses'].to_numpy() == theirs.loc[both, 'n_synapses'].to_numpy()).mean())
        chk[int(p)] = d
        say(f'  check against Ding et al., axon {p}: {d}')
    rep['check_ding'] = chk
    json.dump(chk, open(os.path.join(a.out, 'check_ding.json'), 'w'), indent=1)
    rep['finished'] = time.strftime('%Y-%m-%d %H:%M:%S'); say('NATC PAIRS DONE'); save(); return rep


if __name__ == '__main__':
    main()
