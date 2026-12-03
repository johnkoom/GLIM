import core
import json,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;c=core.old

def main():
    start=time.perf_counter();lock=json.loads((HERE/'LOCK.json').read_text());assert all(c.old.sha(Path(e['path']))==e['sha256'] for e in lock['files'])
    old=json.loads((ROOT/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());data,words,meta=c.old.dataset();assert meta==old['metadata'];prefixes=core.prefix_strings(data,meta);(HERE/'PREFIXES.json').write_text(json.dumps(prefixes),encoding='utf8')
    tr=np.flatnonzero(np.isin(data['doc'],old['inner_fit_doc_indices']));vr=np.flatnonzero(np.isin(data['doc'],old['inner_select_doc_indices']));ta=tr[data['q'][tr]>=0];va=vr[data['q'][vr]>=0]
    archive=np.load(ROOT/'_glim_joint_forks_b42_20261001/TABLES_INNER.npz',allow_pickle=False);tables={}
    for name in ('U','c1','c2','u','RECENT'):
        t=c.old.Table.__new__(c.old.Table)
        for field in ('address','total','key','count'):setattr(t,field,archive[name+'_'+field])
        tables[name]=t
    parent=c.PrefixParent(tables,c.codec_load());R=c.relations(data,ta,parent,old['output_pool']);V=c.relations(data,va,parent,old['output_pool']);books=c.old.codebooks();scans={};defs={};common={};peak_views=0
    for name in core.NAMES:
        variant=name if name in books or name=='CURRENT' else 'TRUE';F=core.views(data,ta,words,prefixes,books,variant);VV=core.views(data,va,words,prefixes,books,variant)
        peak_views=max(peak_views,sum(v.nbytes for view in (F,VV) for part in view[:3] for v in part.values()));scan,arr=core.scan(name,F,VV,R,V);path=HERE/('SCAN_'+name+'.npz');np.savez(path,**arr);scan.update(archive=path.name,sha256=c.old.sha(path),archive_bytes=path.stat().st_size);scans[name]=scan;defs[name]=[list(d) for d in F[3]]
        print(json.dumps(dict(completed=name,elapsed=time.perf_counter()-start,best=scan['best_raw'],eligible=scan['exact_select_rules'])),flush=True)
        del F,VV,arr
    truth=scans['TRUE'];status='NATURAL_FIXED_RULE_SIGNAL_EXPLORATORY' if truth['selected'] is not None else 'NO_GAIN_IN_SCOPE'
    costs=dict(codec_archive_bytes=(ROOT/'_glim_legal_fork_b34_20261001/CODEC.npz').stat().st_size,parent_archive_bytes=(ROOT/'_glim_joint_forks_b42_20261001/TABLES_INNER.npz').stat().st_size,parent_arrays_bytes=sum(getattr(t,k).nbytes for t in tables.values() for k in ('address','total','key','count')),prefix_text_utf8_payload_bytes=sum(len(p.encode('utf8')) for p in prefixes),prefix_archive_bytes=(HERE/'PREFIXES.json').stat().st_size,codebook_integer_payload_bytes={k:len(v)*(((68 if k=='JAMO' else 58)+7)//8) for k,v in books.items()},word_state_payload_bytes={k:sum(4+(len(w)*(68 if k=='JAMO' else 58)+7)//8 for w in words) for k in books},prefix_state_payload_bytes={k:sum(4+(len(w)*(68 if k=='JAMO' else 58)+7)//8 for w in prefixes) for k in books},relations_arrays_bytes=sum(v.nbytes for rel in (R,V) for e in rel['info'] for v in e.values()),peak_input_view_arrays_bytes=peak_views,scan_archives_bytes=sum(s['archive_bytes'] for s in scans.values()))
    result=dict(status=status,scans=scans,definitions=defs,fit_active=len(ta),select_active=len(va),output_pool=old['output_pool'],metadata=meta,prefix_archive_sha256=c.old.sha(HERE/'PREFIXES.json'),original_model_sha256=c.old.sha(ROOT/'_glim_joint_forks_b42_20261001/MODEL.json'),original_result_sha256=c.old.sha(ROOT/'_glim_joint_forks_b42_20261001/RESULT.json'),costs=costs,elapsed_seconds=time.perf_counter()-start,claim='Full fixed registry natural residual/selection-cost diagnostic on exposed SELECT. No CAL/DEV deployment/BPC/heldout/efficiency/GLIM uniqueness claim.')
    (HERE/'RESULT.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(dict(status=status,costs=costs)))
if __name__=='__main__':main()
