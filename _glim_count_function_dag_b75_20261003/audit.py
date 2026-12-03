import core as k
import numpy as np,time
start=time.perf_counter();k.verify();r=k.load('RESULT.json');assert r['complete'];src,frag,shuffle,frequency=k.source();observed=roots_checked=dense_checked=illegal_checked=0
def scalar(pool,root,code):
    while root<k.FLAG:
        b=int(pool['bit'][root]);root=int(pool['high'][root] if (code>>b)&1 else pool['low'][root])
    return int(pool['values'][root-k.FLAG])
def masses(pool,width):
    mass=[];top=pool['bit'];values=pool['values'];assert np.all(values>=0)
    for i,b0 in enumerate(top):
        b=int(b0);assert 0<=b<width;total=0
        for name in ('low','high'):
            child=int(pool[name][i])
            if child>=k.FLAG:assert child-k.FLAG<len(values);cb=-1;cm=int(values[child-k.FLAG])
            else:assert 0<=child<i;cb=int(top[child]);cm=mass[child]
            assert cb<b;total+=cm*(1<<(b-1-cb))
        assert pool['low'][i]!=pool['high'][i];mass.append(total)
    signatures=list(zip(map(int,pool['bit']),map(int,pool['low']),map(int,pool['high'])));assert len(set(signatures))==len(signatures) and len(set(map(int,values)))==len(values)
    return mass
def dense(pool,root,codes):
    out=np.zeros(len(codes),np.uint64)
    def visit(handle,index):
        if handle>=k.FLAG:out[index]=pool['values'][handle-k.FLAG];return
        bit=int(pool['bit'][handle]);take=((codes[index]>>np.uint64(bit))&1).astype(bool)
        if np.any(~take):visit(int(pool['low'][handle]),index[~take])
        if np.any(take):visit(int(pool['high'][handle]),index[take])
    visit(root,np.arange(len(codes)));return out
for family in k.FAMILIES:
    pool,tables,stored_frag,stored_shuffle=k.load_state(family);width=r['families'][family]['width'];allcodes=k.encode(np.arange(11172),family,stored_frag,stored_shuffle);assert len(set(map(int,allcodes)))==11172
    if family=='TRUE':raw=np.asarray([int(k.encoder.encode_syllable(chr(0xac00+i)),2) for i in range(11172)],np.uint64);assert np.array_equal(allcodes,raw)
    if family=='JAMO':assert np.array_equal(allcodes,np.asarray([((i//588)<<10)|((i//28%21)<<5)|(i%28) for i in range(11172)],np.uint64))
    if family=='TOKEN':assert np.array_equal(allcodes,np.arange(11172,dtype=np.uint64))
    if family=='SHUFFLE':assert np.array_equal(allcodes,shuffle)
    mass=masses(pool,width);legal=set(map(int,allcodes));invalid=[i for i in range(256) if i not in legal][:32]
    if len(invalid)<32:invalid.extend(i for i in range((1<<width)-256,(1<<width)) if i not in legal and i not in invalid);invalid=invalid[:32]
    for name,t in src.items():
        target=t['y'];idx=t['idx'];counts=t['count'];table=tables[name];assert np.array_equal(table['address'],t['address']) and np.array_equal(table['total'],t['total']);expected=[{} for _ in table['roots']];other=[{} for _ in table['roots']]
        for row,y,c in zip(idx,target,counts):
            row=int(row);y=int(y);c=int(c)
            if 0xac00<=y<=0xd7a3:
                expected[row][y-0xac00]=c;assert scalar(pool,int(table['roots'][row]),int(allcodes[y-0xac00]))==c;observed+=1
            else:other[row][y]=c
        for row,root0 in enumerate(table['roots']):
            root=int(root0);top=-1 if root>=k.FLAG else int(pool['bit'][root]);m=int(pool['values'][root-k.FLAG]) if root>=k.FLAG else mass[root];assert m*(1<<(width-1-top))==sum(expected[row].values());roots_checked+=1
            side=table['other'];lo,hi=map(int,side['offset'][row:row+2]);actual=dict(zip(map(int,side['target'][lo:hi]),map(int,side['count'][lo:hi])));assert actual==other[row] and len(actual)==hi-lo
            assert sum(actual.values())+sum(expected[row].values())==int(table['total'][row])
        largest=max(range(len(expected)),key=lambda j:len(expected[j]));selected=sorted({0,len(expected)-1,largest})
        for row in selected:
            reference=np.zeros(11172,np.uint64)
            for glyph,count in expected[row].items():reference[glyph]=count
            assert np.array_equal(dense(pool,int(table['roots'][row]),allcodes),reference);dense_checked+=1
            for code in invalid:assert scalar(pool,int(table['roots'][row]),code)==0;illegal_checked+=1
        qaddr=t['address'][idx];shift=target.copy();shift[t['han']]=0xac00+(target[t['han']]-0xac00+1)%11172;direct=k.make_direct(t)
        for y in (target,shift):assert np.array_equal(k.dag_read(table,pool,qaddr,y,family,stored_frag,stored_shuffle),k.direct_read(direct,qaddr,y))
        unknown=np.uint64(int(t['address'].max())+1);assert k.dag_read(table,pool,np.asarray([unknown]),np.asarray([0xac00]),family,stored_frag,stored_shuffle)[0]==0
    print(family,'observed/root mass/fullHan/invalid/sidecars PASS',flush=True)
    assert (k.H/(family+'_STATE.npz')).stat().st_size==r['families'][family]['disk_bytes']
    ratio=r['families'][family]['resident_object_bytes']/r['baseline']['resident_object_bytes'];assert ratio==r['families'][family]['resident_ratio'];assert r['families'][family]['gates']['resident_reduction_10pct']==(ratio<=.9)
    rows=k.load('TIMINGS.json')[family];csr95=float(np.percentile([v['CSR_seconds'] for v in rows],95));dag95=float(np.percentile([v['DAG_seconds'] for v in rows],95));assert r['families'][family]['gates']['query_p95_safety_10pct']==(dag95/csr95<=1.10)
k.verify();k.write('AUDIT.json',dict(status='PASS',observed_Han_count_checks=observed,all_root_full_binary_mass_checks=roots_checked,selected_full_Han_distributions=dense_checked,sampled_invalid_code_checks=illegal_checked,all_unregistered_and_invalid_zero_proved=True,scope='all frozenHan functions via observed equality/nonnegative full-domain mass; selected fullHan DFS; all nonHan/EOS sidecars and totals preserved; no natural transfer claim',result_sha256=k.sha(k.H/'RESULT.json'),runtime_seconds=time.perf_counter()-start));print(k.load('AUDIT.json'))
