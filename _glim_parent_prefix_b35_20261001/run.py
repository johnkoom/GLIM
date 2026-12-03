"""Frozen natural parent integration; no training or quality scoring."""
import hashlib,json,math
from pathlib import Path
import core
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
GLYPHS=[0,112,385,770,1540,3852,7704,11171]; NONHAN=[32,33,65,0x110000]
MAPS={'ZERO':{},'NESTED':{0:.2,1:-.3,2638:.4}}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    lock=json.loads((HERE/'LOCK.json').read_text(encoding='utf8')); assert all(sha(Path(x['path']))==x['sha256'] for x in lock['files'])
    codec,tables=core.load(); parent=core.Parent(codec,tables); data,words,meta=core.old.dataset(); selected=core.samples(data,meta,tables)
    (HERE/'SAMPLES.json').write_text(json.dumps(selected,ensure_ascii=False,indent=2),encoding='utf8')
    index_arrays={}
    for n,i in parent.index.items(): index_arrays[n+'_key']=i.key; index_arrays[n+'_prefix']=i.prefix
    np.savez(HERE/'INDEX.npz',**index_arrays)
    checks=[]; saved={}; integer_counts=[]
    lo,hi=codec.nodes[:,0],codec.nodes[:,1]
    for si,s in enumerate(selected):
        original=core.original_parent(tables,s,np.arange(0xac00,0xd7a4,dtype=np.uint64))
        allmass=parent.mass(s,lo,hi); expected_mass=codec.masses(original)
        error=float(np.max(np.abs(allmass/expected_mass-1))); assert error<=1e-10
        counts=np.stack([parent.counts(n,s,lo,hi)[0] for n in core.NAMES]); integer_counts.append(counts)
        outside=(core.old.UNIFORM*(core.fork.LEGAL-11172))
        for name,alpha in zip(core.NAMES,core.ALPHA):
            if name in ('u','RECENT') and not s['active']: continue
            han,n=parent.counts(name,s,0,11172); outside=(n-int(han)+alpha*outside)/(n+alpha)
        assert abs(float(allmass[0])+outside-1)<1e-12 and outside>0
        nonhan=core.original_parent(tables,s,NONHAN).tolist(); saved[f'p{si}']=original; saved[f'm{si}']=allmass
        modes={}
        for mode,maps in MAPS.items():
            transformed,incoming,_=codec.read(original,maps); assert np.all(transformed>0)
            assert abs(float(transformed.sum())+outside-1)<1e-12
            assert abs(float(transformed.sum())-float(original.sum()))<1e-12
            if mode=='ZERO': assert np.max(np.abs(transformed/original-1))<=1e-10
            nonhan_read=[parent.read_probability(y,s,maps) for y in NONHAN]
            assert nonhan_read==nonhan
            points=[]
            for g in GLYPHS:
                get,cache=parent.getter(s); point=codec.point_from_getter(g,get,maps)
                assert abs(point/transformed[g]-1)<=1e-10
                assert abs(parent.read_probability(0xac00+g,s,maps)/point-1)<=1e-10
                points.append(dict(glyph=g,probability=point,prefix_queries=len(cache)))
            saved[f'r{si}_{mode}']=transformed; modes[mode]=points
        observed=None
        if s['row'] is not None:
            row=s['row']; p=np.asarray([core.old.UNIFORM]); y=np.asarray([s['y']],dtype=np.uint64)
            for name,alpha in zip(core.NAMES,core.ALPHA):
                if name in ('u','RECENT') and not s['active']: continue
                addr=np.asarray([s['addresses'][name]],dtype=np.uint64); p=tables[name].p(addr,y,p,alpha)
            observed=float(p[0]); rebuilt=float(parent.mass(s,int(codec.rank[s['y']-0xac00]),int(codec.rank[s['y']-0xac00])+1)) if 0xac00<=s['y']<=0xd7a3 else float(core.original_parent(tables,s,[s['y']])[0])
            assert abs(rebuilt/observed-1)<=1e-10
        checks.append(dict(sample=si,max_prefix_mass_relative_error=error,outside=outside,nonHan_original=nonhan,nonHan_read=nonhan_read,modes=modes,observed_parent_probability=observed))
    np.savez(HERE/'READS.npz',**saved); np.savez(HERE/'COUNTS.npz',counts=np.asarray(integer_counts))
    tablebytes={n:sum(getattr(t,k).nbytes for k in ('address','total','key','count')) for n,t in tables.items()}
    result=dict(status='PASS_ORIGINAL_PARENT_PREFIX_COMPONENT',natural_GROW_contexts=8,artificial_missing_contexts=1,output_modes=2,codec_nodes=len(codec.nodes),Han_glyphs=11172,checks=checks,
        costs=dict(original_table_logical_bytes=tablebytes,original_tables_archive_bytes=(ROOT/'_glim_bit_mask_tree_b26_20261001/TABLES.npz').stat().st_size,
            codec_archive_bytes=(ROOT/'_glim_legal_fork_b34_20261001/CODEC.npz').stat().st_size,index_logical_bytes={n:i.logical_bytes() for n,i in parent.index.items()},index_archive_bytes=(HERE/'INDEX.npz').stat().st_size,
            validation_reads_archive_bytes=(HERE/'READS.npz').stat().st_size,validation_counts_archive_bytes=(HERE/'COUNTS.npz').stat().st_size),
        maps=MAPS,glyph_samples=GLYPHS,nonHan_samples=NONHAN,no_training=True,no_new_quality_score=True,hashes={n:sha(HERE/n) for n in ('SAMPLES.json','INDEX.npz','READS.npz','COUNTS.npz')})
    (HERE/'RESULT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('checks','hashes')},ensure_ascii=False))
if __name__=='__main__': main()
