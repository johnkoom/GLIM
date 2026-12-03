"""Learn disjoint count-sharing membership and what each group shares."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import hashlib,importlib.util,json,math
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent
sp=importlib.util.spec_from_file_location('b131_fixed_helpers',ROOT/'_glim_parent_excluded_credit_b128_20261007'/'core.py')
old=importlib.util.module_from_spec(sp);sp.loader.exec_module(old)
chain=old.chain;parent=old.parent;load=old.load;sha=old.sha;PROP=old.PROP;CONF=old.CONF
KINDS=['TRUE','SHUFFLE','JAMO'];MODES=['COUPLED','FACTORED'];OPS={'MEAN':0,'SIZE':1,'BOTH':2}
NAMES=load(ROOT/'_glim_parent_excluded_credit_b128_20261007'/'RESULT.json')['models']+[m+'_'+k for k in KINDS for m in MODES]
PRIMARY=44;REFS=[i for i in range(49) if i not in (15,44,47,48)]
def save(n,x):
    p=H/n;assert not p.exists();p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def verify():
    for x in load(H/'LOCK.json')['files']:assert sha(x['path'])==x['sha256'],x['path']
def members(mask):return [s for s in range(28) if mask>>s&1]
def tables(d):
    return np.bincount((d['doc']*28+d['src'])*19+d['c'],minlength=len(d['docs'])*28*19).reshape(len(d['docs']),28,19)
def prepare(d,tab,pool,loo=False):
    out=dict(d);out['pool']=pool
    total=tab.sum(axis=0);view=total[None]-tab if loo else total[None]
    out['view']=view;dd=d['doc'] if loo else np.zeros(len(d['y']),dtype=np.int64);out['view_doc']=dd
    r,h,rc,rcv=d['base'].T;out['r']=r;out['h']=h;out['prior']=rc/h;out['tail']=pool[:,1]*pool[:,2]
    out['source_n']=view.sum(axis=2)[dd,d['src']];out['source_count']=view[dd,d['src'],d['c']]
    n=out['source_n'];out['sep_pc']=np.where(n>0,(out['source_count']+64*out['prior'])/(n+64),pool[:,0])
    out['sep_q']=(r+h*out['sep_pc']*out['tail'])/2
    assert np.all(view>=0) and np.all((out['sep_q']>0)&(out['sep_q']<=1))
    return out
def node_q(d,mask,op,idx):
    assert op in (0,1,2)
    t=d['view'][:,members(mask),:].sum(axis=1);dd=d['view_doc'][idx]
    gn=t.sum(axis=1)[dd];gc=t[dd,d['c'][idx]];n=d['source_n'][idx]
    es=d['source_count'][idx]/np.maximum(n,1);eg=gc/np.maximum(gn,1)
    E=es if op==1 else eg;N=n if op==0 else gn
    pc=(N*E+64*d['prior'][idx])/(N+64)
    pc=np.where((n>0)&(gn>0),pc,d['sep_pc'][idx])
    return (d['r'][idx]+d['h'][idx]*pc*d['tail'][idx])/2
def program_q(d,nodes):
    q=d['sep_q'].copy();used=0
    for mask,op in nodes:
        assert not used&mask;used|=mask
        ix=np.flatnonzero(np.array([bool(mask>>int(s)&1) for s in d['src']]))
        q[ix]=node_q(d,mask,op,ix)
    return q
def fit(d,mode):
    ops=[2] if mode=='COUPLED' else [0,1,2];seen=sorted(set(map(int,d['src'])))
    blocks={1<<s:2 for s in seen};ids={1<<s:np.flatnonzero(d['src']==s) for s in seen}
    baseline=np.log2(d['sep_q']);logs=baseline.copy();cache={};ev=[];actions=[];states=[]
    def state():
        nodes=sorted((m,o) for m,o in blocks.items() if m.bit_count()>1)
        states.append({'nodes':[list(n) for n in nodes],'score_bits':float(logs.sum()),'gain_vs_separated_bits':float((logs-baseline).sum())})
    def calc(a,b,op):
        ix=np.concatenate((ids[a],ids[b]));new=np.log2(node_q(d,a|b,op,ix));gain=float((new-logs[ix]).sum())
        key=a,b,op;cache[key]=gain
        ev.append({'left':a,'right':b,'opcode':op,'raw_gain_bits':gain,'created_at_action':len(actions),'events':len(ix)})
    state();ks=sorted(blocks)
    for i,a in enumerate(ks):
        for b in ks[i+1:]:
            for op in ops:calc(a,b,op)
    while cache:
        key=min(cache,key=lambda k:(-round(cache[k],7),k));gain=cache[key]
        if round(gain,7)<=0:break
        a,b,op=key;m=a|b;ix=np.concatenate((ids[a],ids[b]));prior=logs.copy()
        logs[ix]=np.log2(node_q(d,m,op,ix));unchanged=np.ones(len(logs),dtype=bool);unchanged[ix]=False
        assert np.array_equal(logs[unchanged],prior[unchanged])
        del blocks[a],blocks[b],ids[a],ids[b];blocks[m]=op;ids[m]=ix
        cache={k:v for k,v in cache.items() if k[0] not in (a,b) and k[1] not in (a,b)}
        actions.append({'left':a,'right':b,'merged':m,'opcode':op,'raw_gain_bits':gain});state()
        for other in sorted(blocks):
            if other!=m:
                x,y=sorted((other,m))
                for opcode in ops:calc(x,y,opcode)
    assert len(ev)<=len(ops)*729 and len(actions)<=27
    return {'mode':mode,'seen_sources':seen,'states':states,'evaluations':ev,'actions':actions,
        'remaining_best_raw_gain_bits':max(cache.values(),default=None)}
def description(nodes):return 7+30*len(nodes) if nodes else 0
def confirm(g,c,birth):
    bank=[s['nodes'] for s in birth['states']];nodes=sorted({tuple(n) for path in bank for n in path});book={};records=[]
    for mask,op in nodes:
        gi=np.flatnonzero(np.array([bool(mask>>int(s)&1) for s in g['src']]))
        ci=np.flatnonzero(np.array([bool(mask>>int(s)&1) for s in c['src']]))
        gain=np.log2(node_q(c,mask,op,ci)/c['sep_q'][ci]);db=np.bincount(c['doc'][ci],weights=gain,minlength=len(c['docs'])).tolist()
        total=float(gain.sum());penalty=30+math.log2(len(nodes)+1);reasons=[]
        if len(gi)<16:reasons.append('PROP_GROUP_SUPPORT')
        if len(ci)<16:reasons.append('CONF_GROUP_SUPPORT')
        if total<=penalty:reasons.append('NODE_GAIN_BELOW_PENALTY')
        if sum(x>0 for x in db)<4:reasons.append('DOCUMENT_SIGN_GATE')
        row={'mask':mask,'opcode':op,'support_propose':len(gi),'support_confirm':len(ci),'gain_bits':total,
            'doc_gain_bits':db,'penalty_bits':penalty,'accepted':not reasons,'rejection_reasons':reasons}
        book[mask,op]=row;records.append(row)
    paths=[]
    for proposed in bank:
        ns=[book[tuple(n)] for n in proposed if book[tuple(n)]['accepted']];selected=[[n['mask'],n['opcode']] for n in ns]
        total=math.fsum(n['gain_bits'] for n in ns);db=[math.fsum(n['doc_gain_bits'][i] for n in ns) for i in range(len(c['docs']))]
        penalty=description(selected)+math.log2(len(bank)+1);reasons=[]
        if not selected:reasons.append('NONE')
        if selected and total<=penalty:reasons.append('GAIN_BELOW_PENALTY')
        if selected and sum(x>0 for x in db)<4:reasons.append('DOCUMENT_SIGN_GATE')
        paths.append({'proposed_nodes':proposed,'nodes':selected,'gain_bits':total,'doc_gain_bits':db,
            'description_bits':description(selected),'penalty_bits':penalty,'score':total-penalty,'accepted':not reasons,'rejection_reasons':reasons})
    good=[p for p in paths if p['accepted']];selected=min(good,key=lambda p:(-round(p['score'],7),p['nodes']))['nodes'] if good else []
    return selected,{'node_bank':records,'path_bank':paths,'node_count':len(nodes),'path_count':len(bank)}
def pack(nodes):
    assert len(nodes)<=28;used=0;value=len(nodes)<<2
    for i,(mask,op) in enumerate(nodes):
        assert 0<mask<(1<<28) and op in (0,1,2) and not used&mask;used|=mask
        value|=(int(mask)|(op<<28))<<(7+30*i)
    return value.to_bytes((7+30*len(nodes)+7)//8,'little')
def unpack(blob):
    v=int.from_bytes(blob,'little');k=(v>>2)&31;assert v&3==0 and k<=28 and len(blob)==(7+30*k+7)//8 and v>>(7+30*k)==0
    out=[[(v>>(7+30*i))&((1<<28)-1),(v>>(35+30*i))&3] for i in range(k)]
    assert pack(out)==blob;return out
def sparse(tab):return [[[int(c),int(n)] for c,n in enumerate(row) if n] for row in tab]
def dense(hist):
    a=np.zeros((len(hist),19),dtype=np.int64)
    for i,row in enumerate(hist):
        for c,n in row:a[i,c]=n
    return a
def summarize(q,rows):
    loss=-np.log2(q);docs=np.array([r[0] for r in rows]);ids=sorted(chain.B)
    db=np.array([loss[docs==d].sum(axis=0) for d in ids]);bpc=loss.sum(axis=0)/len(rows)
    draw=np.random.default_rng(13101).integers(0,len(ids),(2000,len(ids)));sample=db[draw].sum(axis=1)
    ci=np.quantile((sample[:,REFS]-sample[:,PRIMARY,None]).min(axis=1),[.025,.975]).tolist()
    passed=bool(all(bpc[i]-bpc[PRIMARY]>=.002 for i in REFS) and ci[0]>0)
    return {'status':'LIMITED_FACTORED_RELATION_WRITE_GAIN' if passed else 'NO_GAIN_IN_FACTORED_RELATION_WRITE_SCOPE',
        'models':NAMES,'bits':loss.sum(axis=0).tolist(),'bpc':bpc.tolist(),'doc_bits':db.tolist(),'doc_ids':ids,'symbols':len(rows),
        'primary':PRIMARY,'references':REFS,'equivalent_JAMO_references_excluded':[15,47,48],'strongest_doc_ci':ci,'quality_gate':passed,
        'new_parent_fits':0,'independent_final_test':False,'native_exclusive_quality_proven':False,'full_OOF':False,
        'stage2_percent':83,'ultimate_goal_percent':0,'whole_goal_status':'active'}
def fixture_dataset(mode):
    rows=[]
    for doc in range(6):
        for s in range(4):
            for i in range(128 if mode=='STABLE' else 19*8):
                c=int(i%8==0) if s<2 else int(i%8!=0)
                if mode=='NULL':c=i%19
                rows.append((doc,s,c))
    x=np.array(rows,dtype=np.int64);n=len(x)
    d={'doc':x[:,0],'src':x[:,1],'c':x[:,2],'cv':x[:,2]*21,'y':x[:,2]*588,'docs':list(range(6)),
        'base':np.tile([.9/11172,.9,.9/19,.9/399],(n,1))}
    pool=old.pooled_parts(d,old.glyph_tables(d,True),True)
    return prepare(d,tables(d),pool,True)
def fixtures():
    out={}
    for label in ('STABLE','NULL'):
        d=fixture_dataset(label)
        for mode in MODES:
            birth=fit(d,mode)
            if label=='NULL':assert not birth['actions']
            elif mode=='FACTORED':assert birth['states'][-1]['nodes']==[[15,1]]
            else:assert birth['states'][-1]['nodes']==[[3,2],[12,2]]
            out[label+'_'+mode]=birth
    # Exercise the actual production fallback with a missing source and nonempty/empty group.
    d=fixture_dataset('NULL');d['view'][:,0,:]=0
    d['source_n'][d['src']==0]=0;d['source_count'][d['src']==0]=0;d['sep_pc'][d['src']==0]=d['pool'][d['src']==0,0]
    d['sep_q']=(d['r']+d['h']*d['sep_pc']*d['tail'])/2
    ix=np.flatnonzero(d['src']==0)
    for mask in (3,1):
        for op in range(3):assert np.array_equal(node_q(d,mask,op,ix),d['sep_q'][ix])
    mixed=program_q(d,[[3,0],[12,1]]);assert np.array_equal(mixed[ix],d['sep_q'][ix])
    for mask,op in ((3,0),(12,1)):
        idx=np.flatnonzero(np.array([bool(mask>>int(s)&1) for s in d['src']]))
        assert np.array_equal(mixed[idx],node_q(d,mask,op,idx))
    out['production_empty_and_mixed_opcode']={'checks':6,'passed':True}
    return out
