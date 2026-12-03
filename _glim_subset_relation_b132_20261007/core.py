"""Fixed native-bit rectangles with source-preserving subset probability mass."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,math
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent
sp=importlib.util.spec_from_file_location('b132_frozen_helpers',ROOT/'_glim_factored_relation_write_b131_20261007'/'core.py')
legacy=importlib.util.module_from_spec(sp);sp.loader.exec_module(legacy)
old=legacy.old;chain=legacy.chain;parent=legacy.parent;load=legacy.load;sha=legacy.sha
PROP=legacy.PROP;CONF=legacy.CONF;ALLC=(1<<19)-1
PATHS=[('PART','TRUE'),('WHOLE','TRUE'),('PART','SHUFFLE'),('PART','JAMO')]
NAMES=load(ROOT/'_glim_factored_relation_write_b131_20261007'/'RESULT.json')['models']+[m+'_'+k for m,k in PATHS]
PRIMARY=49;REFS=[i for i in range(53) if i not in (15,47,48,49,52)]
BANK=None
def save(name,value):
    p=H/name;assert not p.exists(),p
    p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def verify():
    for x in load(H/'LOCK.json')['files']:assert sha(x['path'])==x['sha256'],x['path']
def members(mask,size):return [i for i in range(size) if mask>>i&1]
def bank(codec):
    def field(words,width,allow_all):
        out={(1<<len(words))-1:[]} if allow_all else {}
        for pos in range(width):
            for val in (0,1):
                m=sum(1<<i for i,w in enumerate(words) if (w>>pos&1)==val)
                if m.bit_count()<2 or not allow_all and m.bit_count()==len(words):continue
                literals=[[pos,val]]
                if m not in out or (len(literals),literals)<(len(out[m]),out[m]):out[m]=literals
        return {str(m):out[m] for m in sorted(out)}
    g=field(codec['jong_values'],23,True);s=field(codec['cho_values'],21,False)
    assert len(g)==39 and len(s)==28
    return {'G':g,'S':s,'G_count':39,'S_count':28,'PART_candidates':1092,'WHOLE_candidates':39,'all_paths_candidates':3315}
def body(node):
    g,s=node;return 4+6*(len(BANK['G'][str(g)])+len([] if s==ALLC else BANK['S'][str(s)]))
def description(nodes):return 5+sum(body(n) for n in nodes) if nodes else 0
def conflicts(a,b):return bool(a[0]&b[0] and a[1]&b[1])
def prior_c(rows,projected):
    """Forward full C projection, cached by the actually used parent keys."""
    result=np.empty((len(rows),19));cache={};cm={}
    for name,groups in projected.items():
        cm[name]={key:np.array([C.get(c,0) for c,v,t in chain.FIELDS[::588]],dtype=float) for key,(_,N,nh,C,CV) in groups.items()}
    for i,row in enumerate(rows):
        state=row[4];enabled=chain.parent.state_active(state)
        keys=tuple((name,chain.parent.state_key(state,name)) for name,tau in chain.parent.LAYERS if name not in ('u','RECENT') or enabled)
        if keys not in cache:
            C=np.full(19,588*chain.parent.UNIFORM);han=11172*chain.parent.UNIFORM
            for name,tau in chain.parent.LAYERS:
                if name in ('u','RECENT') and not enabled:continue
                key=chain.parent.state_key(state,name);value=projected[name].get(key)
                N,nh=(value[1],value[2]) if value else (0,0)
                C=(cm[name].get(key,np.zeros(19))+tau*C)/(N+tau);han=(nh+tau*han)/(N+tau)
            cache[keys]=C/han
        result[i]=cache[keys]
    assert np.max(np.abs(result.sum(axis=1)-1))<1e-12 and np.all(result>0)
    return result
def full_prior_check(rows,base,pc):
    ix=[i for i,r in enumerate(rows) if chain.han(r[2])]
    out=np.array([chain.FIELDS[rows[i][2]-0xac00][0] for i in ix])
    assert np.max(np.abs(pc[ix,out]-base[ix,2]/base[ix,1]))<1e-12
def tables(d):return legacy.tables(d)
def prepare(d,tab,pool,priorC,loo=False):
    out=legacy.prepare(d,tab,pool,loo);out['priorC']=priorC
    assert np.max(np.abs(priorC[np.arange(len(d['y'])),d['c']]-out['prior']))<1e-12
    out['groups']={};out['gids']={};out['subsets']={}
    for gm in map(int,BANK['G']):
        out['groups'][gm]=out['view'][:,members(gm,28),:].sum(axis=1)
        out['gids'][gm]=np.array([bool(gm>>int(s)&1) for s in d['src']])
    count=out['view'][out['view_doc'],d['src']]
    for sm in list(map(int,BANK['S']))+[ALLC]:
        selected=members(sm,19)
        rsum=priorC[:,selected].sum(axis=1) if sm!=ALLC else np.ones(len(d['y']))
        out['subsets'][sm]=(rsum,count[:,selected].sum(axis=1),np.array([bool(sm>>int(c)&1) for c in d['c']]))
    return out
def indices(d,node):return np.flatnonzero(d['gids'][node[0]]&d['subsets'][node[1]][2])
def node_q(d,node,ix):
    gm,sm=node;group=d['groups'][gm];vd=d['view_doc'][ix];sel=members(sm,19)
    gn=group[:,sel].sum(axis=1)[vd];gc=group[vd,d['c'][ix]]
    rp,sn,within=d['subsets'][sm];rp=rp[ix];sn=sn[ix];n=d['source_n'][ix]
    mass=(sn+64*rp)/(n+64)
    pc=mass*(gc+64*d['prior'][ix])/(gn+64*rp)
    pc=np.where((n>0)&(gn>0),pc,d['sep_pc'][ix])
    return (d['r'][ix]+d['h'][ix]*pc*d['tail'][ix])/2
def program_q(d,nodes):
    out=d['sep_q'].copy()
    for j,node in enumerate(nodes):
        assert all(not conflicts(node,n) for n in nodes[:j])
        ix=indices(d,node);out[ix]=node_q(d,node,ix)
    return out
def candidates(mode):return [(gm,sm) for gm in map(int,BANK['G']) for sm in ([ALLC] if mode=='WHOLE' else map(int,BANK['S']))]
def fit(d,mode):
    ev=[]
    for node in candidates(mode):
        ix=indices(d,node);gain=float(np.log2(node_q(d,node,ix)/d['sep_q'][ix]).sum())
        ev.append({'node':list(node),'events':len(ix),'raw_gain_bits':gain})
    selected=[];states=[{'nodes':[],'gain_bits':0.}]
    for row in sorted(ev,key=lambda r:(-round(r['raw_gain_bits'],7),r['node'])):
        if round(row['raw_gain_bits'],7)<=0:break
        if any(conflicts(row['node'],n) for n in selected):continue
        selected.append(row['node'])
        score=float(np.log2(program_q(d,selected)/d['sep_q']).sum())
        states.append({'nodes':[n[:] for n in selected],'gain_bits':score})
        if len(selected)==4:break
    return {'mode':mode,'evaluations':ev,'states':states,'candidate_count':len(ev)}
def confirm(g,c,birth):
    nodes=sorted({tuple(n) for state in birth['states'] for n in state['nodes']});records=[];book={}
    for node in nodes:
        gi=indices(g,node);ci=indices(c,node);gain=np.log2(node_q(c,node,ci)/c['sep_q'][ci])
        db=np.bincount(c['doc'][ci],weights=gain,minlength=len(c['docs'])).tolist();total=float(gain.sum())
        penalty=body(node)+math.log2(birth['candidate_count']+1);reasons=[]
        if len(gi)<16:reasons.append('PROP_RECTANGLE_SUPPORT')
        if len(ci)<16:reasons.append('CONF_RECTANGLE_SUPPORT')
        if total<=penalty:reasons.append('NODE_GAIN_BELOW_PENALTY')
        if sum(v>0 for v in db)<4:reasons.append('DOCUMENT_SIGN_GATE')
        record={'node':list(node),'support_propose':len(gi),'support_confirm':len(ci),'gain_bits':total,'doc_gain_bits':db,
            'body_bits':body(node),'penalty_bits':penalty,'accepted':not reasons,'rejection_reasons':reasons}
        records.append(record);book[node]=record
    paths=[]
    for state in birth['states']:
        accepted=[book[tuple(n)] for n in state['nodes'] if book[tuple(n)]['accepted']];selected=[r['node'] for r in accepted]
        gain=math.fsum(r['gain_bits'] for r in accepted);db=[math.fsum(r['doc_gain_bits'][i] for r in accepted) for i in range(len(c['docs']))]
        penalty=description(selected)+math.log2(len(birth['states'])+1);reasons=[]
        if not selected:reasons.append('NONE')
        if selected and gain<=penalty:reasons.append('GAIN_BELOW_PENALTY')
        if selected and sum(v>0 for v in db)<4:reasons.append('DOCUMENT_SIGN_GATE')
        paths.append({'proposed_nodes':state['nodes'],'nodes':selected,'gain_bits':gain,'doc_gain_bits':db,'description_bits':description(selected),
            'penalty_bits':penalty,'score':gain-penalty,'accepted':not reasons,'rejection_reasons':reasons})
    good=[p for p in paths if p['accepted']]
    selected=min(good,key=lambda p:(-round(p['score'],7),p['nodes']))['nodes'] if good else []
    return selected,{'node_bank':records,'path_bank':paths,'node_count':len(nodes),'path_count':len(paths)}
def pack(nodes):
    assert len(nodes)<=4;value=0;cursor=0
    def put(n,bits):
        nonlocal value,cursor
        assert 0<=n<1<<bits;value|=n<<cursor;cursor+=bits
    put(0,2);put(len(nodes),3)
    for j,(g,s) in enumerate(nodes):
        assert all(not conflicts((g,s),n) for n in nodes[:j])
        for desc in (BANK['G'][str(g)],[] if s==ALLC else BANK['S'][str(s)]):
            put(len(desc),2)
            for pos,val in desc:put(pos,5);put(val,1)
    return value.to_bytes((cursor+7)//8,'little')
def unpack(blob,codec):
    value=int.from_bytes(blob,'little');cursor=0
    def take(bits):
        nonlocal cursor
        out=(value>>cursor)&((1<<bits)-1);cursor+=bits;return out
    assert take(2)==0;k=take(3);assert k<=4;out=[]
    for j in range(k):
        node=[]
        for words,width,key in ((codec['jong_values'],23,'G'),(codec['cho_values'],21,'S')):
            length=take(2);assert length<=1;desc=[]
            for _ in range(length):
                pos=take(5);val=take(1);assert pos<width;desc.append([pos,val])
            mask=sum(1<<i for i,w in enumerate(words) if all((w>>p&1)==v for p,v in desc))
            assert desc==([] if key=='S' and mask==ALLC else BANK[key][str(mask)])
            node.append(mask)
        assert all(not conflicts(node,n) for n in out);out.append(node)
    assert len(blob)==(cursor+7)//8 and value>>cursor==0 and pack(out)==blob
    return out
def synthetic():
    # Every event has the same source-independent prior; no fixture uses natural rows.
    view=np.zeros((1,28,19),dtype=np.int64);view[0,0,:4]=[80,20,10,10];view[0,1,:4]=[16,4,70,10]
    view[0,2,4]=5;initial_view=view.copy()
    src=np.repeat(np.arange(4),19);c=np.tile(np.arange(19),4);n=len(c);prior=np.full((n,19),1/19)
    base=np.column_stack((np.full(n,.9/11172),np.full(n,.9),np.full(n,.9/19),np.full(n,.9/399)))
    data={'src':src,'c':c,'y':c*588,'doc':np.zeros(n,dtype=np.int64),'docs':[0],'base':base}
    saved=BANK['G'].copy(),BANK['S'].copy()
    for g in (3,12):BANK['G'][str(g)]=[]
    for s in (3,12):BANK['S'][str(s)]=[]
    pool=np.tile([1/19,1/21,1/28],(n,1));d=prepare(data,view,pool,prior)
    nodes=[[3,3],[3,12],[12,3]];out=program_q(d,nodes);reverse=program_q(d,list(reversed(nodes)))
    assert np.array_equal(out,reverse)
    pc=(2*out-d['r'])/(d['h']*d['tail']);sep=d['sep_pc']
    masserr=outsideerr=0.
    for s in range(4):
        ix=np.flatnonzero(src==s);assert np.all(pc[ix]>0) and abs(float(pc[ix].sum())-1)<1e-12
        for mask in (3,12):
            choose=np.array([bool(mask>>int(v)&1) for v in c[ix]])
            masserr=max(masserr,abs(float(pc[ix][choose].sum()-sep[ix][choose].sum())))
        outside=c[ix]>=4;outsideerr=max(outsideerr,float(np.max(np.abs(pc[ix][outside]-sep[ix][outside]))))
    assert masserr<1e-12 and outsideerr<1e-12
    assert abs(float(pc[0]/pc[1]-pc[19]/pc[20]))<1e-12
    assert np.array_equal(out[src>=2],d['sep_q'][src>=2])
    whole=program_q(d,[[3,ALLC]])
    assert np.max(np.abs(whole-out))>1e-8
    # Group S has zero count while another disjoint S of the same G has count.
    d['view'][0,2,0]=2;d['view'][0,2,4]=5;d['view'][0,3,0]=6
    d=prepare(data,d['view'],pool,prior);mixed=program_q(d,[[12,3],[12,12]])
    assert np.array_equal(mixed[(src>=2)&(c>=2)],d['sep_q'][(src>=2)&(c>=2)])
    assert np.any(mixed[(src>=2)&(c<2)]!=d['sep_q'][(src>=2)&(c<2)])
    # Equal original conditional ratios: empirical counts and prior both have 4:1.
    weights=np.ones(19);weights[0]=4;weights/=weights.sum();equal_prior=np.tile(weights,(n,1))
    equal_base=np.column_stack((.9*weights[c]/21/28,np.full(n,.9),.9*weights[c],.9*weights[c]/21))
    equal_data=dict(data);equal_data['base']=equal_base
    equal_pool=np.column_stack((weights[c],np.full(n,1/21),np.full(n,1/28)))
    equal_d=prepare(equal_data,initial_view,equal_pool,equal_prior)
    equal_out=program_q(equal_d,[[3,3]])
    equalerr=float(np.max(np.abs(np.log2(equal_out/equal_d['sep_q']))));assert equalerr<1e-12
    equal_mass0=float(equal_d['sep_pc'][:2].sum());equal_mass1=float(equal_d['sep_pc'][19:21].sum())
    assert abs(equal_mass0-equal_mass1)>1e-8
    BANK['G'],BANK['S']=saved
    return {'priorC':prior.tolist(),'initial_view':initial_view.tolist(),'mixed_view':d['view'].tolist(),'src':src.tolist(),'c':c.tolist(),'base':base.tolist(),
        'initial_nodes':nodes,'initial_q':out.tolist(),'whole_q':whole.tolist(),'mixed_nodes':[[12,3],[12,12]],'mixed_q':mixed.tolist(),
        'max_mass_error':masserr,'max_outside_error':outsideerr,'order_independent':True,'positive_C_and_normalized':True,
        'equal_original_ratio':{'weights':weights.tolist(),'nodes':[[3,3]],'view':initial_view.tolist(),'q':equal_out.tolist(),
            'sep_q':equal_d['sep_q'].tolist(),'subset_mass_source0':equal_mass0,'subset_mass_source1':equal_mass1,'max_log2_error':equalerr}}
def summarize(q,rows):
    loss=-np.log2(q);did=np.array([r[0] for r in rows]);ids=sorted(chain.B)
    db=np.array([loss[did==d].sum(axis=0) for d in ids]);bpc=loss.sum(axis=0)/len(rows)
    draw=np.random.default_rng(13201).integers(0,len(ids),(2000,len(ids)));sample=db[draw].sum(axis=1)
    ci=np.quantile((sample[:,REFS]-sample[:,PRIMARY,None]).min(axis=1),[.025,.975]).tolist()
    gate=bool(all(bpc[i]-bpc[PRIMARY]>=.002 for i in REFS) and ci[0]>0)
    return {'status':'LIMITED_SUBSET_RELATION_GAIN' if gate else 'NO_GAIN_IN_SUBSET_RELATION_SCOPE','models':NAMES,'primary':PRIMARY,'references':REFS,
        'bits':loss.sum(axis=0).tolist(),'bpc':bpc.tolist(),'doc_bits':db.tolist(),'doc_ids':ids,'symbols':len(rows),'strongest_doc_ci':ci,'quality_gate':gate,
        'quality_gate_is_exposed_development_only':True,'new_parent_fits':0,'full_OOF':False,'independent_final_test':False,
        'native_exclusive_quality_proven':False,'stage2_percent':83,'ultimate_goal_percent':0,'whole_goal_status':'active'}
