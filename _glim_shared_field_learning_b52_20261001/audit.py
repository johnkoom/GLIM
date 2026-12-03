import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,math,hashlib
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent
s=importlib.util.spec_from_file_location('historic_independent',ROOT/'_glim_source_query_natural_b47_20261001/audit.py');a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
FIELDS={'CHO':(37,58),'JUNG':(23,37),'JONG':(0,23),'FULL':(0,58)}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def charge(M):return 5+math.log2(M)+max(math.log2(3*67390),math.log2(67390)/2)+1

def source_strings(data,rows,words,book,axes):
    out={};position={b:i for i,b in enumerate(axes)}
    for who in ('B','A'):
        ids=data[who.lower()][rows].astype(np.int64)
        for kind in ('FIRST','LAST','INNER2'):
            bits=[];valid=[]
            for word in words:
                ch=word[0] if kind=='FIRST' and word else word[-1] if kind=='LAST' and word else word[-2] if kind=='INNER2' and len(word)>=3 else None;string=book[ord(ch)-0xac00] if ch else '0'*58;bits.append([int(string[-1-b]) for b in axes]);valid.append(ch is not None)
            out[who+'.'+kind]=(np.asarray(bits,dtype=np.int8)[ids],np.asarray(valid,dtype=bool)[ids])
    return out,position

def blocks(program,R,S,axis,q,nodes,pool):
    role=program['role'];gate=program['gate'];enabled=np.full(len(q),True) if gate=='ALL' else q==0 if gate=='EMPTY' else q>0;out=[]
    if role!='ROOT':bits,valid=S[role];enabled=enabled&valid
    for j in program['queries']:
        e=R['info'][j];members=e['rows'];keep=enabled[members];ids=members[keep];phi=np.ones(len(ids),dtype=np.int8) if role=='ROOT' else np.where(bits[ids,axis[int(nodes[pool[j],6])]]==1,1,-1);out.append(dict(rows=ids,phi=phi,b=e['b'][keep],t=e['t'][keep]))
    return out

def stats(B,half=None):
    G=H=0.;parts=np.zeros((2,3));members=[]
    for e in B:
        f=e['phi'];b=e['b'];t=e['t'];G+=float(np.sum(f*t)-np.sum(f*b));H+=float(np.sum(b)-np.sum(b*b));members.append(e['rows'])
        if half is not None:
            for side in (0,1):
                k=half[e['rows']]==side;parts[side,0]+=k.sum();parts[side,1]+=np.sum(f[k]*t[k])-np.sum(f[k]*b[k]);parts[side,2]+=np.sum(b[k])-np.sum(b[k]*b[k])
    return G,H,sum(len(e['rows']) for e in B),np.unique(np.concatenate(members)),parts

def likelihood(B,v):
    L=d=0.
    for e in B:
        f=e['phi'];b=e['b'];t=e['t'];mult=np.exp(f*v);normal=1-b+b*mult;L+=float(np.sum(np.log(np.where(t,mult,1)/normal)))/math.log(2);d+=float(np.sum(f*(t-b*mult/normal)))
    return L,d

def bound(B):
    G=K=0.
    for e in B:
        f=e['phi'];b=e['b'];t=e['t'];odds=b/(1-b);lo=odds/math.e;hi=odds*math.e;G+=float(np.sum(f*t)-np.sum(f*b));K+=float(np.sum(np.minimum(lo/(1+lo)**2,hi/(1+hi)**2)))
    v=max(-1,min(1,G/K)) if K else float(np.sign(G));return G,K,(G*v-K*v*v/2)/math.log(2)+1e-6

def optimum(B):
    if likelihood(B,-1)[1]<=0:v=-1.
    elif likelihood(B,1)[1]>=0:v=1.
    else:
        lo=-1.;hi=1.
        for _ in range(60):
            mid=(lo+hi)/2
            if likelihood(B,mid)[1]>0:lo=mid
            else:hi=mid
        v=(lo+hi)/2
    L,d=likelihood(B,v);return dict(v=v,gain_bits=L,derivative=d,tangent_upper_bits=L+max(d*(-1-v),d*(1-v),0)/math.log(2)+1e-6)

def dense_parent(data,row,tables):
    y=np.arange(0xac00,0xd7a4);p=np.full(11172,a.ref.ref.UNIFORM);outside=(0x110000-2048+1-11172)*a.ref.ref.UNIFORM;nonhan=np.full(3,a.ref.ref.UNIFORM)
    for name,alpha in zip(a.ref.NAMES,a.ref.ALPHA):
        c,n=tables[name];address=0 if name=='U' else int(a.ref.ref.address(data,name)[row]);total=n.get(address,0);han=np.asarray([c.get((address,int(t)),0) for t in y]);outside=(total-int(han.sum())+alpha*outside)/(total+alpha);p=(han+alpha*p)/(total+alpha);z=np.asarray([c.get((address,t),0) for t in (32,65,0x110000)]);nonhan=(z+alpha*nonhan)/(total+alpha)
    return p,outside,nonhan

def dense_read(p,program,S,axis,q,index,v,nodes,order,pool):
    role=program['role'];enabled=program['gate']=='ALL' or program['gate']=='EMPTY' and q[index]==0 or program['gate']=='NONEMPTY' and q[index]>0
    if role!='ROOT':enabled=enabled and bool(S[role][1][index])
    expectedtheta={};out=p.copy()
    for j in program['queries']:
        ni=pool[j];bit=int(nodes[ni,6]);phi=1 if role=='ROOT' else 1 if S[role][0][index,axis[bit]] else -1;value=v*phi if enabled else 0.;expectedtheta[str(ni)]=value;lo,hi,mid=map(int,nodes[ni,:3]);left,right=order[lo:mid],order[mid:hi];b=p[right].sum()/(p[left].sum()+p[right].sum());z=1-b+b*math.exp(value);out[left]/=z;out[right]*=math.exp(value)/z
    return out,expectedtheta

def main():
    lock=json.loads((H/'LOCK.json').read_text());assert all(sha(Path(e['path']))==e['sha256'] for e in lock['files']);r=json.loads((H/'RESULT.json').read_text());inp=json.loads((ROOT/'_glim_field_relation_input_b51_20261001/RESULT.json').read_text());assert r['input_B51_sha256']==sha(ROOT/'_glim_field_relation_input_b51_20261001/RESULT.json');prior=json.loads((ROOT/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());data,words,meta=a.ref.ref.reconstruct();assert meta==r['metadata']==prior['metadata'];tr=np.flatnonzero(np.isin(data['doc'],prior['inner_fit_doc_indices']));vr=np.flatnonzero(np.isin(data['doc'],prior['inner_select_doc_indices']));ta=tr[data['q'][tr]>=0];va=vr[data['q'][vr]>=0];assert len(ta)==r['fit_active']==67390 and len(va)==r['select_active']==17785;codec=np.load(ROOT/'_glim_legal_fork_b34_20261001/CODEC.npz',allow_pickle=False);nodes,rank,order=codec['nodes'],codec['rank'],codec['order'];pool=prior['output_pool'];assert pool==r['output_pool'];tables=a.ref.reference.build(data,tr);archive=np.load(ROOT/'_glim_joint_forks_b42_20261001/TABLES_INNER.npz',allow_pickle=False)
    for name,(counts,totals) in tables.items():a.ref.ref.verify_table(counts,archive,name)
    proj=a.ref.projections(tables,nodes,pool,rank);R=a.ref.relations(data,ta,proj,nodes,pool,rank);V=a.ref.relations(data,va,proj,nodes,pool,rank);book=a.ref.ref.books()['TRUE'];axes=sorted({int(nodes[ni,6]) for ni in pool});F,axis=source_strings(data,ta,words,book,axes);SV,_=source_strings(data,va,words,book,axes);half=data['doc'][ta]%2;trace=np.load(ROOT/'_glim_field_relation_input_b51_20261001/TRACES.npz',allow_pickle=False);candidates=[p for p in inp['programs'] if p['eligible']];assert len(candidates)==len(r['entries'])==59;verified={}
    for p,e in zip(candidates,r['entries']):
        assert p==e['program'] and p['key']==e['key'];Bf=blocks(p,R,F,axis,data['q'][ta],nodes,pool);Bv=blocks(p,V,SV,axis,data['q'][va],nodes,pool);G,Hh,n,unique,parts=stats(Bf,half);mom=e['moments'];assert abs(G-mom['G'])<1e-8 and abs(Hh-mom['H'])<1e-8 and n==mom['path_terms']==p['branch_visits'] and len(unique)==mom['unique_symbols']==p['corrected_unique_symbols'];assert np.array_equal(unique,trace[p['key']]) and np.allclose(parts,mom['half'],atol=1e-8,rtol=0);v=max(-1,min(1,G/(1+Hh)));gain,_=likelihood(Bv,v);assert abs(v-e['v'])<1e-10 and abs(gain-e['select_gain_bits'])<1e-6;Gv,Kv,U=bound(Bv);assert abs(Gv-e['capacity']['G'])<1e-8 and abs(Kv-e['capacity']['K'])<1e-8 and abs(U-e['capacity']['upper_bits'])<1e-6;Ms=[12] if p['role']=='ROOT' else [36,72] if p['role'].startswith('B.') else [72];needs=any(U>=charge(M) for M in Ms);assert (e['oracle'] is not None)==needs
        if needs:
            opt=optimum(Bv)
            for key,val in opt.items():assert abs(val-e['oracle'][key])<1e-6
        verified[p['key']]=dict(v=v,gain=gain,U=U)
    for name,saved in r['models'].items():
        relevant=[e for e in r['entries'] if e['program']['role']=='ROOT'] if name=='ROOT' else [e for e in r['entries'] if e['program']['role'].startswith('B.')] if name=='CURRENT' else [e for e in r['entries'] if e['program']['role']!='ROOT'];M=12 if name=='ROOT' else 36 if name=='CURRENT' else 72;cost=charge(M);assert saved['registry_count']==M and saved['eligible_count']==len(relevant) and abs(saved['penalty_bits']-cost)<1e-10;best=max(relevant,key=lambda e:e['select_gain_bits']);assert saved['best_key']==best['key'] and abs(saved['best_gain_bits']-verified[best['key']]['gain'])<1e-6;positive=sum(e['select_gain_bits']>cost+1e-9 for e in relevant);assert saved['positive_rules']==positive and saved['selected']==(best['key'] if positive else None);assert abs(saved['best_net_bits']-(best['select_gain_bits']-cost))<1e-6 and abs(saved['best_net_if_pool_new']-(best['select_gain_bits']-cost-240))<1e-6;assert saved['oracle_positive_rules']==sum(e['oracle'] is not None and e['oracle']['gain_bits']>cost+1e-9 for e in relevant);assert abs(saved['net_upper_max']-max((e['oracle']['tangent_upper_bits'] if e['oracle'] else e['capacity']['upper_bits'])-cost for e in relevant))<1e-6
    assert sha(H/'LEGAL_PROBABILITIES.npz')==r['legal_archive_sha256'];prob=np.load(H/'LEGAL_PROBABILITIES.npz',allow_pickle=False);assert len(r['checks'])==108;normalmax=0.
    for e in r['checks']:
        row,index=e['row'],e['select_index'];assert int(va[index])==row;program=e['program'];lo,hi=FIELDS[program['field']];assert program['queries']==[j for j,ni in enumerate(pool) if lo<=int(nodes[ni,6])<hi];p,outside,nonhan=dense_parent(data,row,tables);group=e['key'].split('_')[0];assert np.max(np.abs(p-prob['parent_'+group]))<1e-15 and np.max(np.abs(prob['zero_'+group]-p))<1e-15;expected,theta=dense_read(p,program,SV,axis,data['q'][va],index,e['v'],nodes,order,pool);assert theta==e['theta'];err=float(np.max(np.abs(expected-prob[e['key']])));normalmax=max(normalmax,err);assert err<1e-12 and np.all(expected>0) and abs(expected.sum()+outside-1)<1e-12 and abs(outside-e['outside_mass'])<1e-12;assert np.allclose(nonhan,e['nonhan_parent'],atol=1e-15,rtol=0) and e['nonhan_targets']==[32,65,0x110000]
    learned=r['learned_dense_case'];entry=next(e for e in r['entries'] if e['key']==learned['key']);index=learned['select_index'];assert entry['v']==learned['v'];p,outside,_=dense_parent(data,int(va[index]),tables);expected,theta=dense_read(p,entry['program'],SV,axis,data['q'][va],index,entry['v'],nodes,order,pool);assert np.max(np.abs(expected-prob['learned']))<1e-12 and theta==learned['theta'];costs=r['costs'];assert costs['selected_parameter_float_bytes']==8 and costs['common_pool_ID_bytes']==64 and costs['common_pool_description_bits']==240;assert costs['parent_array_bytes']==sum(16*(len(tables[n][0])+len(tables[n][1])) for n in a.ref.NAMES);assert costs['frame_arrays_bytes']==6*(len(ta)+len(va))*9;assert costs['legal_probability_archive_bytes']==(H/'LEGAL_PROBABILITIES.npz').stat().st_size;assert costs['relation_arrays_bytes']==sum(sum(e[k].nbytes for k in ('rows','b','t'))+2*e['b'].nbytes for RR in (R,V) for e in RR['info']);assert costs['parent_prefix_index_bytes']==sum(16*sum(0xac00<=y<=0xd7a3 for (addr,y) in tables[n][0])+8 for n in a.ref.NAMES)
    true=r['models']['TRUE'];status='FIELD_RESIDUAL_SIGNAL_EXPLORATORY' if true['selected'] is not None else 'ORACLE_CAPACITY_REMAINS' if true['oracle_positive_rules'] else 'FIELD_LAW_COST_CEILING' if true['net_upper_max']<0 else 'INCONCLUSIVE_BOUND';assert status==r['status'];assert r['original_B47_result_sha256']==sha(ROOT/'_glim_source_query_natural_b47_20261001/RESULT.json');out=dict(status='PASS',all_59scalar_laws_and_fixed_parent_Compose=True,Counter_parent_and_string_axis=True,all_models_costs_selection_and_bounds=True,full_joint_cases=108,full_joint_max_error=normalmax,zero_invalid_and_gateoff_parent=True,nonhan_EOS_parent_preserved=True,actual_learned_Read=True,costs_checked=True,result_sha256=sha(H/'RESULT.json'));(H/'AUDIT.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
if __name__=='__main__':main()
