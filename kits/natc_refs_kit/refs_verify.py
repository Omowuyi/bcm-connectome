"""refs_verify.py CANDIDATES OUT_DIR -- verify candidate references against Crossref (publisher-deposited metadata).
For every line 'key | surname | year | bibliographic query' it queries api.crossref.org, takes the best hit whose first
author surname and year match (year within 1), and writes OUT_DIR/refs.json (full records), OUT_DIR/refs.txt (Nature
reference form, one per line, prefixed by the key), OUT_DIR/unverified.txt (candidates with no matching hit).  Nothing
is accepted from memory: a reference is written only if Crossref returned it.  Polite: one query at a time, ~0.3 s apart."""
import json, os, sys, time, urllib.parse, urllib.request, unicodedata

cands, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
UA = 'natc-refs/1.0 (mailto:oolajide@ucsd.edu)'

def norm(s):
    return ''.join(c for c in unicodedata.normalize('NFKD', s) if not unicodedata.combining(c)).lower().replace('-', ' ').strip()

def query(q, rows=5):
    url = 'https://api.crossref.org/works?rows=%d&query.bibliographic=%s&select=DOI,title,container-title,short-container-title,volume,issue,page,issued,author,type,publisher' % (rows, urllib.parse.quote(q))
    req = urllib.request.Request(url, headers={'User-Agent': UA})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=60) as r: return json.load(r)['message']['items']
        except Exception as e:
            err = e; time.sleep(2 + 3 * attempt)
    print('  query failed:', q[:60], err); return []

def year(it):
    for k in ('published-print', 'published-online', 'issued', 'created'):
        p = it.get(k, {}).get('date-parts', [[None]])
        if p and p[0] and p[0][0]: return int(p[0][0])
    return None

def fmt(it):
    au = it.get('author', [])
    def one(a):
        fam = a.get('family', a.get('name', '')); giv = a.get('given', '')
        ini = ' '.join(w[0] + '.' if not w.endswith('.') else w for w in giv.replace('-', ' -').split() if w.strip('-')) if giv else ''
        ini = ini.replace(' -', '-')
        return (fam + ', ' + ini).strip(', ')
    if len(au) > 5: names = one(au[0]) + ' et al.'
    elif len(au) >= 2: names = ', '.join(one(a) for a in au[:-1]) + ' & ' + one(au[-1])
    elif au: names = one(au[0])
    else: names = ''
    title = (it.get('title') or [''])[0].rstrip('.')
    jn = (it.get('short-container-title') or it.get('container-title') or [''])[0]
    vol = it.get('volume', ''); page = it.get('page', '').replace('-', '–'); yr = year(it)
    if it.get('type') in ('book', 'monograph'):
        return '%s %s (%s, %s).' % (names, title, it.get('publisher', ''), yr)
    s = '%s %s. %s' % (names, title, jn)
    if vol: s += ' %s' % vol
    if page: s += ', %s' % page
    return s + ' (%s).' % yr

recs, lines, bad = {}, [], []
for raw in open(cands, encoding='utf-8'):
    raw = raw.strip()
    if not raw or raw.startswith('#'): continue
    key, surname, yr, q = [x.strip() for x in raw.split('|', 3)]
    items = query(q); hit = None
    for it in items:
        au = it.get('author', [])
        fam = norm(au[0].get('family', au[0].get('name', ''))) if au else ''
        y = year(it)
        if fam and norm(surname) in fam and y and abs(y - int(yr)) <= 1: hit = it; break
    if hit is None and items:
        # consortium / editor-only records: accept a title match on the query's distinctive words
        it = items[0]; t = norm((it.get('title') or [''])[0]); words = [w for w in norm(q).split() if len(w) > 6]
        if sum(w in t for w in words) >= max(3, len(words) // 2) and year(it) and abs(year(it) - int(yr)) <= 1: hit = it
    if hit is None:
        bad.append('%s | %s | %s | %s' % (key, surname, yr, q)); print('UNVERIFIED', key); continue
    recs[key] = {'doi': hit.get('DOI'), 'title': (hit.get('title') or [''])[0], 'journal': (hit.get('container-title') or [''])[0],
                 'short': (hit.get('short-container-title') or [''])[0], 'volume': hit.get('volume'), 'page': hit.get('page'),
                 'year': year(hit), 'authors': [(a.get('family', a.get('name', '')), a.get('given', '')) for a in hit.get('author', [])],
                 'type': hit.get('type'), 'formatted': fmt(hit)}
    lines.append('%s\t%s\thttps://doi.org/%s' % (key, recs[key]['formatted'], hit.get('DOI'))); print('OK', key, recs[key]['formatted'][:90])
    time.sleep(0.3)
json.dump(recs, open(os.path.join(out, 'refs.json'), 'w'), indent=1)
open(os.path.join(out, 'refs.txt'), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
open(os.path.join(out, 'unverified.txt'), 'w', encoding='utf-8').write('\n'.join(bad) + '\n')
print('NATC REFS DONE: %d verified, %d unverified' % (len(recs), len(bad)))
