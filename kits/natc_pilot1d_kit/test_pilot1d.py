#!/usr/bin/env python3
"""test_pilot1d.py [WORK_DIR] -- checks before the run; last line "TESTS: n passed, m failed".
 1  pilot_l1.py and mic_stage1.py are byte copies of level 1's (md5 1ce2f6ee..., 26348f28...)
 2  World1b.decide gives exactly level 1's numbers and decisions for (a), (b), (d) on candidate B's three synthetic data sets
 3  the tighter test on those sets: planted BCM GO, planted covariance NO GO, none NO GO; (e) and (f) are computed there
 4  the COVHEBB drive: unit standard deviation, positively correlated with both COV and HEBB
 5  pilot_l1d.py end to end on synthetic data (small grid): a PILOT1D line
 6  level 1d: (g) is computed wherever (a, b, d) say GO, the level-1d GO is the 1b tighter GO and (g); pilot_l1d.py differs
    from pilot_l1b.py only by the edits listed in its docstring (same generator, sizes, bar)"""
import hashlib
import os
import subprocess
import sys
import tempfile
import numpy as np
import mic_stage1 as m1
import pilot_l1 as P1
import pilot_l1d as P2

RES = []
HERE = os.path.dirname(os.path.abspath(__file__))


def ok(name, cond, info=''):
    RES.append(bool(cond))
    print('%s  %s%s' % ('PASS' if cond else 'FAIL', name, (': ' + info) if info else ''), flush=True)


def worlds(kind):
    E, Rn, i, j, R = m1.load_synthetic(kind)
    keep = E['dend_len'].to_numpy() > 0
    E = E[keep]
    i, j = i[keep], j[keep]
    pv = m1.pair_values(Rn, i, j, R)
    base = np.stack([E[c].to_numpy(float) for c in m1.BASE], 1)
    y = E['n_synapses'].to_numpy(float)
    a = (pv, base, E['dend_len'].to_numpy(float), E['pre_nucleus_id'].to_numpy(), E['post_nucleus_id'].to_numpy())
    return P1.World(*a, y_real=y), P2.World1b(*a, y_real=y), y


def main():
    work = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp()
    os.makedirs(work, exist_ok=True)
    md5 = lambda f: hashlib.md5(open(os.path.join(HERE, f), 'rb').read()).hexdigest()
    ok('1 byte copies of level 1', md5('pilot_l1.py') == '1ce2f6eef99c16c3bde8bfeec1fbe305' and md5('mic_stage1.py') == '26348f2824b0835e10d8888f759c1fc1')
    same, tight, info = True, {}, []
    for kind in ('bcm', 'cov', 'none'):
        w1, w2, y = worlds(kind)
        r1 = w1.decide(y)
        r2 = w2.decide(y, full=True)
        same = same and all(r1[k] == r2[k] for k in r1)
        tight[kind] = r2['go_tight']
        info.append('%s: abd %s, e %.3f (p %.2g), f %.3f (p %.2g), tighter %s' % (kind, 'GO' if r2['go'] else 'NO GO', r2['coef_e'], r2['p_e'],
                                                                                   r2['coef_f'], r2['p_f'], 'GO' if r2['go_tight'] else 'NO GO'))
        if kind == 'bcm':
            ch = w2.F['COVHEBB']
            c_cov = float(np.corrcoef(ch, w2.F['COV'])[0, 1]); c_h = float(np.corrcoef(ch, w2.F['HEBB'])[0, 1])
            ok('4 COVHEBB drive', abs(ch.std() - 1) < 1e-9 and c_cov > 0 and c_h > 0, 'std %.6f, corr with COV %.3f, HEBB %.3f' % (ch.std(), c_cov, c_h))
    ok('2 (a), (b), (d) exactly as level 1 on the three synthetic sets', same)
    g_ok = True
    for kind in ('bcm', 'cov', 'none'):
        _, w1c, yk = worlds(kind)
        rr = w1c.decide(yk, full=True)
        g_ok &= (rr['coef_g'] is not None) and rr['go_tight'] == (rr['go_tight_1b'] and rr['g']) and rr['go_1c'] == (rr['go'] and rr['e_1c'] and rr['f_1c'] and rr['g_1c'])
        g_ok &= w1c.Xgf.shape[1] == w1c.Xb.shape[1] + 1 + 3 * (1 + len(P2.QR)) + 1      # 1d: three rank-normal hinge blocks of 1 + 11 columns
    ok('6 level 1d: (g) computed with the rank-normal hinges (knots 1..99%), GO = 1b tighter GO and (g); the 1c test reported beside it', g_ok)
    ok('3 tighter test: planted BCM GO, covariance NO GO, none NO GO', tight == {'bcm': True, 'cov': False, 'none': False}, '; '.join(info))
    out = os.path.join(work, 'e2e')
    p = subprocess.run([sys.executable, os.path.join(HERE, 'pilot_l1d.py'), '--synthetic', out, '--procs', '2', '--reps-scale', '0.02',
                        '--npre-c', '80'], capture_output=True, text=True, timeout=3600)
    last = [l for l in open(os.path.join(out, 'pilot1d.log')).read().splitlines() if 'PILOT1D:' in l] if os.path.exists(os.path.join(out, 'pilot1d.log')) else []
    ok('5 pilot_l1d.py end to end on synthetic data', p.returncode == 0 and bool(last), last[-1][17:] if last else p.stderr[-300:])
    print('TESTS: %d passed, %d failed' % (sum(RES), len(RES) - sum(RES)), flush=True)
    return 0 if all(RES) else 1


if __name__ == '__main__':
    sys.exit(main())
