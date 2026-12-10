#!/usr/bin/env python3
"""natc_token.py                      check the saved CAVE tokens of both servers; for each failure, print what to do
natc_token.py --only DATASTACK     check one datastack only (minnie65_public or v1dd_public)
natc_token.py --save TOKEN         save TOKEN for MICrONS (global.daf-apis.com), then check both
natc_token.py --save-v1dd TOKEN    save TOKEN for the V1 Deep Dive (global.em.brain.allentech.org), then check both

The two datasets are on two separate CAVE servers (Allen Institute SWDB 2025 setup page):
  minnie65_public  https://global.daf-apis.com
  v1dd_public      https://global.em.brain.allentech.org
Each server has its own token, made on that server's page after a Google sign-in, and kept in its own file
(~/.cloudvolume/secrets/<server>-cave-secret.json).  A token is only ever sent to the server it was saved for: a missing
V1DD token is reported as missing, and the MICrONS token is never tried on the V1DD server.
Caution from caveclient: on a given server, creating a NEW token invalidates the previous one on that server.
Kit v2 (Dec 3): v1 asked the MICrONS server for v1dd_public, which does not hold it."""
import sys, os, re, json
from caveclient import CAVEclient
from caveclient.auth import server_token_filename

SERVERS = {'minnie65_public': 'https://global.daf-apis.com', 'v1dd_public': 'https://global.em.brain.allentech.org'}
if os.environ.get('NATC_SERVERS'):                       # for the workspace test only
    SERVERS = json.loads(os.environ['NATC_SERVERS'])
NAME = {'minnie65_public': 'MICrONS', 'v1dd_public': 'V1 Deep Dive'}


def saved_token(server):
    f = server_token_filename(server)
    try:
        return json.load(open(f)).get('token') or None
    except Exception:
        return None


def advice(ds, server, e):
    s = str(e)
    if 'missing_tos' in s:
        urls = []
        try:                                             # the server's own answer names the terms page
            urls = [e.response.json()['data']['tos_form_url']]
        except Exception:
            urls = sorted(set(re.findall(r'https?://[^\s\'"\\,)]*tos[^\s\'"\\,)]*', s)))
        print(f'  WHAT TO DO ({NAME[ds]}): the token is accepted but the dataset\'s terms of service are not yet accepted for '
              f'your account.  Open this page in a browser signed in with the same Google account, read and accept the terms, '
              f'then run natc_token.py again:')
        for u in urls or [server + '/sticky_auth/settings/tokens (the terms page was not named in the error)']:
            print(f'    {u}')
    elif re.search(r'\b401\b|nauthori[sz]ed|invalid token|token.*(expired|not valid)', s, re.I):
        print(f'  WHAT TO DO ({NAME[ds]}): this server did not accept the saved token.  Tokens you already have on this server: '
              f'{server}/sticky_auth/settings/tokens ; save one with natc_token.py {"--save" if ds == "minnie65_public" else "--save-v1dd"} TOKEN')
    else:
        print(f'  WHAT TO DO ({NAME[ds]}): not a token problem I can name; send me this output.')


def check(only=None):
    ok = True
    for ds, server in SERVERS.items():
        if only and ds != only:
            continue
        tok = saved_token(server)
        if not tok:
            ok = False
            flag = '--save' if ds == 'minnie65_public' else '--save-v1dd'
            print(f'TOKEN MISSING for {ds}: no token saved for {server} ({server_token_filename(server)})')
            print(f'  WHAT TO DO ({NAME[ds]}): sign in with Google at {server}/sticky_auth/settings/tokens ; if a token is listed, '
                  f'copy it; if none is listed, make one at {server}/auth/api/v1/create_token .  Then run: natc_token.py {flag} TOKEN')
            continue
        try:
            c = CAVEclient(ds, server_address=server, auth_token=tok, write_server_cache=False)
            v = c.materialize.most_recent_version()
            print(f'TOKEN OK for {ds} on {server}: most recent version {v}')
        except Exception as e:
            ok = False
            print(f'TOKEN CHECK FAILED for {ds} on {server}: {e!r}')
            advice(ds, server, e)
    return ok


a = sys.argv[1:]
if len(a) == 2 and a[0] in ('--save', '--save-v1dd'):
    ds = 'minnie65_public' if a[0] == '--save' else 'v1dd_public'
    server, tok = SERVERS[ds], a[1].strip()
    if not re.fullmatch(r'[A-Za-z0-9_.-]{16,256}', tok) or re.search(r'paste|token|here', tok, re.I):
        print(f'not saved: "{tok[:6]}..." does not look like a CAVE token (one string of letters and digits, no spaces)'); sys.exit(2)
    f = server_token_filename(server)
    os.makedirs(os.path.dirname(f), exist_ok=True)
    d = {}
    if os.path.exists(f):
        try:
            d = json.load(open(f))
        except Exception:
            d = {}
    d['token'] = tok
    json.dump(d, open(f, 'w')); os.chmod(f, 0o600)
    print(f'token saved for {ds} ({server}) in {f}')
    sys.exit(0 if check() else 1)
if len(a) == 2 and a[0] == '--only' and a[1] in SERVERS:
    sys.exit(0 if check(a[1]) else 1)
if a:
    print(__doc__); sys.exit(2)
sys.exit(0 if check() else 1)
