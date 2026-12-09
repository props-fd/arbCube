"""Summarize policy successes and paired uncertainty without mixing board panels."""
import json
from pathlib import Path
import argparse
import numpy as np
from compare import interval
def run(root):
    summary={}
    for part in ['rollout','harder','confirmation','two_end_rollout','two_end_harder','two_end_confirmation','gated','hard_gated','anytime_big']:
        folder=root/part
        if not folder.exists():continue
        groups={}
        for p in sorted(folder.glob('*.npz')):
            try:
                with np.load(p) as z:
                    groups[p.stem]={k:z[k] for k in ('board','grammar','depth','length','decisions')}
            except (OSError,ValueError):continue
        rows={};refs=['wide_graph','big_graph','depth_graph','sym_graph','select_graph','residual_graph','big_graph_16','big_graph_32']
        for m,g in groups.items():
            rows[m]=dict(count=len(g['length']),shortest=int((g['length']==g['depth']).sum()),solved=int((g['length']>=0).sum()),queries=float(g['decisions'].mean()))
        difference={}
        for ref in refs:
            if ref not in groups:continue
            x=groups[ref]
            suffix='_'+ref.split('_')[-1] if part=='anytime_big' else ''
            comp=[k for k in (('ceil_six'+suffix),'wide_shared','wide_rewired','wide_boost','big_shared','big_rewired','big_boost_reg','big_boost','big_hand','depth_hand','depth_shared','depth_boost','sym_classical','sym_shared','sym_rewired','select_shared','residual_shared') if k in groups and k!=ref]
            difference[ref]={}
            for m in comp:
                other=groups[m]
                assert all(np.array_equal(x[k],other[k]) for k in ('board','grammar','depth'))
                delta=((x['length']==x['depth']).astype(int)-(other['length']==other['depth']).astype(int))
                difference[ref][m]=interval(delta)
        summary[part]=dict(table=rows,differences_pp=difference)
    (root/'all_panels.json').write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',nargs='?',type=Path,default=Path(__file__).resolve().parent)
    run(ap.parse_args().root)
