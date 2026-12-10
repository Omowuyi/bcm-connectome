"""fetch_celltypes.py OUT_CSV -- crisdsc3 (census environment, saved token): the MICrONS cell-type table
aibs_metamodel_celltypes_v661 at materialization 1926 -> nucleus id, classification_system, cell_type.  Small, seconds."""
import json, sys, pandas as pd
from caveclient import CAVEclient
from caveclient.auth import server_token_filename
tok = json.load(open(server_token_filename('https://global.daf-apis.com')))['token']
c = CAVEclient('minnie65_public', server_address='https://global.daf-apis.com', auth_token=tok, write_server_cache=False); c.version = 1926
T = c.materialize.query_table('aibs_metamodel_celltypes_v661', materialization_version=1926)
key = 'target_id' if 'target_id' in T.columns else 'id'
out = T[[key, 'classification_system', 'cell_type']].rename(columns={key: 'nucleus_id'})
out.to_csv(sys.argv[1], index=False)
print('cell types:', len(out), 'rows;', out['classification_system'].value_counts().to_dict(), '; excitatory types:', sorted(out[out['classification_system'].str.contains('excit', case=False)]['cell_type'].unique()))
