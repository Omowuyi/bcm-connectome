"""fig1a_render.py -- one candidate pair of the held-out set, drawn from the cached skeletons (crisdsc3).
Usage: fig1a_render.py PAIRS_DIR OUT_DIR [PRE_NUCLEUS POST_NUCLEUS]
PAIRS_DIR holds skel/<root>.npz (natc_pairs) and edge_data_new.pkl.  The pair defaults to the first connected pair of the
table with three synapses.  Needs the CAVE token saved by natc_token.py (for the nucleus-to-root map and the synapses).
Writes OUT_DIR/fig1a.png (300 dpi), fig1a.svg, fig1a.json (the numbers drawn), and prints 'FIG1A DONE' or 'FIG1A STOP: reason'."""
import sys, os, json, numpy as np, pandas as pd
from scipy.spatial import KDTree
NM_PER_VX = np.array([4.0, 4.0, 40.0]); AXON, DEND = (2,), (3, 4); RADIUS = 5000.0; SYN_R = 3000.0; MAX_EDGE = 1000.0
SERVERS = {'minnie65_public': 'https://global.daf-apis.com'}

def part(z, labels):
    comp = np.asarray(z['compartment']).ravel(); keep = np.isin(comp, labels)
    idx = np.full(len(comp), -1); idx[keep] = np.arange(keep.sum())
    E = np.asarray(z['edges'], int).reshape(-1, 2); E = E[keep[E[:, 0]] & keep[E[:, 1]]]
    return np.asarray(z['vertices'], float).reshape(-1, 3)[keep], idx[E]

def discretize(V, E, max_length):
    if len(E) == 0: return V, E
    a, b = V[E[:, 0]], V[E[:, 1]]; n = np.ceil(np.linalg.norm(b - a, axis=1) / max_length).astype(int); n[n < 1] = 1
    Vs = [V]; Es = []; base = len(V)
    for k in np.unique(n):
        sel = np.nonzero(n == k)[0]
        if k == 1: Es.append(E[sel]); continue
        a_, b_ = a[sel], b[sel]
        for t in range(1, k): Vs.append(a_ + (b_ - a_) * (t / k))
        Es.append(np.stack([E[sel, 0], base + np.arange(len(sel))], 1))
        for t in range(1, k - 1): Es.append(np.stack([base + (t - 1) * len(sel) + np.arange(len(sel)), base + t * len(sel) + np.arange(len(sel))], 1))
        Es.append(np.stack([base + (k - 2) * len(sel) + np.arange(len(sel)), E[sel, 1]], 1)); base += (k - 1) * len(sel)
    return np.vstack(Vs), np.vstack(Es)

def main():
    D, O = sys.argv[1], sys.argv[2]; os.makedirs(O, exist_ok=True)
    Ed = pd.read_pickle(os.path.join(D, 'edge_data_new.pkl'))
    if len(sys.argv) >= 5: pre, post = int(sys.argv[3]), int(sys.argv[4])
    else:
        r = Ed[(Ed['n_synapses'] == 3) & (Ed['dend_len'] > 100000)].iloc[0]; pre, post = int(r['pre_nucleus_id']), int(r['post_nucleus_id'])
    row = Ed[(Ed['pre_nucleus_id'] == pre) & (Ed['post_nucleus_id'] == post)]
    if len(row) == 0: print(f'FIG1A STOP: pair {pre}->{post} not in the table'); return
    row = row.iloc[0]
    import json as _j
    from caveclient import CAVEclient
    from caveclient.auth import server_token_filename
    server = SERVERS['minnie65_public']
    try: tok = _j.load(open(server_token_filename(server))).get('token')
    except Exception: tok = None
    if not tok: print('FIG1A STOP: no CAVE token saved; run natc_token.py'); return
    c = CAVEclient('minnie65_public', server_address=server, auth_token=tok, write_server_cache=False); mat = c.materialize
    v = max(int(x) for x in (mat.get_versions().keys() if isinstance(mat.get_versions(), dict) else mat.get_versions())); c.version = v
    info = c.info.get_datastack_info(); syn_table = info.get('synapse_table'); nuc_table = info.get('soma_table')
    N = mat.query_table(nuc_table, materialization_version=v, filter_in_dict={'id': [pre, post]})[['id', 'pt_root_id']]
    roots = dict(zip(N['id'].astype(int), N['pt_root_id'].astype(np.int64)))
    if pre not in roots or post not in roots: print('FIG1A STOP: nucleus to root map incomplete', roots); return
    za = np.load(os.path.join(D, 'skel', f'{roots[pre]}.npz')); zd = np.load(os.path.join(D, 'skel', f'{roots[post]}.npz'))
    aV, aE = discretize(*part(za, AXON), MAX_EDGE); dV, dE = discretize(*part(zd, DEND), MAX_EDGE)
    hits = KDTree(dV).query_ball_point(aV, r=RADIUS)
    ai = np.array(sorted({i for i, h in enumerate(hits) if h})); dj = np.array(sorted({j for h in hits for j in h}))
    m = np.zeros(len(dV), bool); m[dj] = True; prox_edges = dE[m[dE[:, 0]] | m[dE[:, 1]]]
    dend_len = float(np.linalg.norm(dV[prox_edges[:, 1]] - dV[prox_edges[:, 0]], axis=1).sum())
    Sy = mat.synapse_query(pre_ids=[int(roots[pre])], post_ids=[int(roots[post])], materialization_version=v, synapse_table=syn_table, split_positions=True)
    if 'ctr_pt_position_x' in Sy.columns: pos = Sy[['ctr_pt_position_x', 'ctr_pt_position_y', 'ctr_pt_position_z']].to_numpy(float) * NM_PER_VX
    else: pos = np.vstack([np.asarray(p, float) for p in Sy['ctr_pt_position']]) * NM_PER_VX if len(Sy) else np.zeros((0, 3))
    pv = np.unique(np.vstack([dV[dj], aV[ai]]), axis=0) if len(dj) else np.zeros((0, 3))
    counted = [k for k in range(len(pos)) if len(pv) and np.min(np.linalg.norm(pv - pos[k], axis=1)) <= SYN_R]
    out = dict(pre_nucleus=pre, post_nucleus=post, pre_root=int(roots[pre]), post_root=int(roots[post]), table_n_synapses=int(row['n_synapses']),
               table_dend_len_nm=float(row['dend_len']), recomputed_dend_len_nm=dend_len, synapses_between=int(len(pos)), synapses_counted=len(counted),
               axon_vertices=int(len(aV)), dendrite_vertices=int(len(dV)), proximal_dendrite_vertices=int(len(dj)), version=v)
    json.dump(out, open(os.path.join(O, 'fig1a.json'), 'w'), indent=1); print(json.dumps(out))
    # drawing: x-y projection in micrometres, whole pair and a close-up around the synapses
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    um = 1e-3
    def segs(V, E): return [[(V[e0, 0] * um, V[e0, 1] * um), (V[e1, 0] * um, V[e1, 1] * um)] for e0, e1 in E]
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.2), gridspec_kw={'width_ratios': [1.25, 1]})
    for ax, zoom in zip(axs, (False, True)):
        ax.add_collection(LineCollection(segs(dV, dE), colors='#9aa4b2', linewidths=0.5 if not zoom else 1.2, label='dendrite'))
        ax.add_collection(LineCollection(segs(aV, aE), colors='#1f5fbf', linewidths=0.5 if not zoom else 1.2, label='axon'))
        ax.add_collection(LineCollection(segs(dV, prox_edges), colors='#e07b00', linewidths=1.8 if not zoom else 3.0, label='dendrite within 5 um of the axon'))
        if len(pos): ax.scatter(pos[:, 0] * um, pos[:, 1] * um, s=36 if not zoom else 90, c='#c0161d', zorder=5, label=f'synapses ({len(counted)} counted)')
        ax.set_aspect('equal'); ax.invert_yaxis(); ax.set_xlabel('x (um)'); ax.set_ylabel('y (um)')
        if zoom and len(pos):
            pc = pos[counted] if len(counted) else pos; cx, cy = pc[:, 0].mean() * um, pc[:, 1].mean() * um; ax.set_xlim(cx - 25, cx + 25); ax.set_ylim(cy + 25, cy - 25); ax.set_title('close-up, 50 um window')
        elif not zoom:
            allV = np.vstack([aV, dV]) * um; ax.set_xlim(allV[:, 0].min() - 20, allV[:, 0].max() + 20); ax.set_ylim(allV[:, 1].max() + 20, allV[:, 1].min() - 20)
            ax.set_title(f'presynaptic {pre} (axon, blue) and postsynaptic {post} (dendrite, grey)')
    axs[0].legend(loc='lower right', fontsize=8, frameon=False)
    fig.suptitle(f'One candidate pair: {dend_len * um:.0f} um of dendrite within reach of the axon, {len(counted)} synapses counted', fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(O, 'fig1a.png'), dpi=300); fig.savefig(os.path.join(O, 'fig1a.svg')); print('FIG1A DONE')

if __name__ == '__main__': main()
