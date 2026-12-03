"""Independent raw-count reconstruction and saved-model probability arithmetic."""
import time
START=time.perf_counter()
import sys,json,pickle,gzip,hashlib,math,statistics,importlib.util,random
from pathlib import Path
from collections import Counter
import numpy as np
HERE=Path(__file__).resolve().parent;OUT=HERE/'output'
sys.path.insert(0,str(HERE))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    c=json.loads((HERE/'CONTRACT.json').read_text(encoding='utf-8'))
    assert all(sha(Path(p))==h for p,h in c['inputs'].items())
    assert all(sha(HERE/p)==h for p,h in c['sources'].items())
    watch=json.loads((OUT/'WATCH.json').read_text(encoding='utf-8'));assert watch['status']=='COMPLETE'
    raw=[json.loads(s) for s in Path(c['documents']).read_text(encoding='utf-8').splitlines()]
    assert Counter(d['partition'] for d in raw)=={'TRAIN':128,'DEV':24,'CONF':64}
    assert len({d['pageid'] for d in raw})==216
    spec=importlib.util.spec_from_file_location('independent_reference',c['reference_engine'])
    ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
    enc=ref.Encoding('INTEGER')
    train=[(d['pageid'],[enc.encode(ord(v)) for v in d['text']]+[enc.encode(ref.EOS)]) for d in raw if d['partition']=='TRAIN']
    evaluation=[(d['pageid'],[enc.encode(ord(v)) for v in d['text']]+[enc.encode(ref.EOS)]) for d in raw if d['partition']!='TRAIN']
    book=json.loads(Path(c['codec']).read_text(encoding='utf-8'));native=book['native58'];inverse={v:i for i,v in enumerate(native)}
    all_results=[];audits=[];reference_cache={}
    for stage in (16,48,128):
        parents={};routes={i:Counter() for i in range(28)}
        for identity,values in train[:stage]:
            state=(enc.encode(ref.START),enc.encode(ref.START),(),())
            for y in values:
                for key in enc.keys(state):parents.setdefault(key,Counter())[y]+=1
                if y>=0 and state[2] and state[1]>=0:routes[enc.fields(state[1])[2]][y]+=1
                state=enc.advance(state,y)
        base=ref.FrozenLM(enc,[(n,k,tuple(row.items())) for (n,k),row in parents.items()],list(routes.items()))
        expected_base=base.predict(evaluation);baseprob=[p for identity,ps in expected_base for p in ps]
        assert len(baseprob)==106147
        stage_error=0.;comparisons=0
        for record in c['order']:
            if record[0]!=stage:continue
            label='_'.join(map(str,record));folder=OUT/label
            r=json.loads((folder/'RESULT.json').read_text(encoding='utf-8'))
            w=json.loads((OUT/(label+'.watch.json')).read_text(encoding='utf-8'))
            r['work_wall_seconds']=r['work_finished_perf_counter']-w['started_perf_counter']
            assert 0<r['work_wall_seconds']<=w['wall_seconds']
            with gzip.open(folder/'MODEL.pkl.gz','rb') as f:m=pickle.load(f)
            with gzip.open(folder/'PROBABILITIES.pkl.gz','rb') as f:saved=pickle.load(f)
            payload=m.codec.payload;mask=(1<<payload)-1
            def canonical(x):
                if x>>payload==0:
                    if m.kind=='GLIM':return inverse[x]
                    if m.kind=='INTEGER':return x
                    return (x>>10)*588+((x>>5)&31)*28+(x&31)
                if x==3<<payload:return enc.encode(ref.EOS)
                if x==(3<<payload)|1:return enc.encode(ref.START)
                return -(x&mask)-1
            def keyconvert(x):return tuple(keyconvert(t) for t in x) if isinstance(x,tuple) else canonical(x)
            assert len(m.base.parent)==len(parents)
            for (name,key),row in m.base.parent.items():
                expected=parents[name,keyconvert(key)]
                assert row.total==sum(expected.values())
                assert {canonical(k):v for k,v in row.items()}==expected
            for j in range(64):
                assert sum(r['training']['branch_observations'][j])==r['training']['selected'][j]
                for b in range(4):assert sum(m.counts[j][b].values())==m.totals[j][b]==r['training']['branch_observations'][j][b]
            assert r['training']['actual_updates']==r['training']['hh_events']*(0 if m.policy=='BASE' else 64 if m.policy=='FULL' else 8)
            scores=[];winners=[]
            for g in range(4):
                row=[]
                for j in range(64):
                    age=max(0,m.clock-m.last[g][j]) if m.last[g][j]>=0 else 0
                    decay=2**(-age/4096)
                    row.append(m.reward[g][j]*decay/(16+m.weight[g][j]*decay))
                best=min(range(8) if m.policy=='FROZEN' else range(64),key=lambda j:(-row[j],j))
                winners.append(best if row[best]>0 else -1);scores.append(row)
            positions=m.features.positions
            table=[sum(((code>>bit)&1)<<k for k,bit in enumerate(positions)) for code in native]
            if m.features.shuffle:random.Random(m.seed+99991).shuffle(table)
            assert table==m.features.table
            conversion={canonical(k):k for j in range(64) for b in range(4) for k in m.counts[j][b]}
            index=0;newrows=[];maxerror=0.
            assert len(r['documents'])==len(evaluation)==88
            for row,(identity,values) in zip(r['documents'],evaluation):
                assert row['id']==identity and row['events']==len(values)
                older=last=enc.encode(ref.START);ps=[]
                for y in values:
                    p=baseprob[index]
                    if older>=0 and last>=0 and m.policy!='BASE':
                        first,second=table[older],table[last];g=((first&1)<<1)|((second>>1)&1);j=winners[g]
                        if j>=0:
                            b=(((first>>(j//8))&1)<<1)|((second>>(j%8))&1)
                            count=m.counts[j][b].get(conversion.get(y,-999999),0)
                            q=(count+32*p)/(m.totals[j][b]+32)
                            p=(p+q)/2
                    maxerror=max(maxerror,abs(p-saved[index]));ps.append(p);index+=1;older,last=last,y
                bits=math.fsum(-math.log2(p) for p in ps)
                assert abs(bits-row['bits'])<1e-8
                newrows.append(bits)
            assert index==len(saved)==106147 and maxerror<=1e-12
            comparisons+=index;stage_error=max(stage_error,maxerror)
            # Same predicate information, policy and seed must give the same learned predictions.
            if not m.features.shuffle:
                k=(stage,m.policy,m.seed)
                if k in reference_cache:assert np.max(np.abs(np.asarray(saved)-reference_cache[k]))<=1e-12
                else:reference_cache[k]=np.asarray(saved)
            r['verified_bits']=newrows;all_results.append(r)
        audits.append({'stage':stage,'probability_comparisons':comparisons,'max_error':stage_error})
    def mean_docs(rows):return np.mean([r['verified_bits'] for r in rows],axis=0)
    groups={}
    for policy in ('FULL','ADAPTIVE','UNIFORM','FROZEN'):
        rows=[r for r in all_results if r['stage']==128 and r['kind']=='GLIM' and r['policy']==policy and not r['shuffle']]
        assert len(rows)==2
        groups[policy]=mean_docs(rows)
    groups['SHUFFLE_ADAPTIVE']=mean_docs([r for r in all_results if r['shuffle']])
    groups['BASE']=mean_docs([r for r in all_results if r['stage']==128 and r['policy']=='BASE'])
    identities=[identity for identity,values in evaluation];events=np.asarray([len(values) for identity,values in evaluation])
    for name,path in c['strong_quality_controls'].items():
        scored=json.loads(Path(path).read_text(encoding='utf-8'))['scores']
        byid={row['doc']:row for split in ('DEV','CONF') for row in scored[split]}
        assert set(byid)==set(identities)
        assert all(byid[i]['events']==n for i,n in zip(identities,events))
        groups[name]=np.asarray([byid[i]['raw_bits'] for i in identities])
    bpcs={name:float(values.sum()/events.sum()) for name,values in groups.items()}
    others=[k for k in groups if k!='ADAPTIVE'];strongest=min(others,key=lambda k:bpcs[k])
    rng=np.random.default_rng(20261020);draws=rng.integers(0,88,size=(1000,88))
    improvement=np.min(np.stack([(groups[name]-groups['ADAPTIVE'])[draws].sum(axis=1)/events[draws].sum(axis=1) for name in others]),axis=0)
    ci=np.quantile(improvement,[.025,.975]).tolist();point=bpcs[strongest]-bpcs['ADAPTIVE']
    costs={}
    for kind in ('GLIM','PACKED','INTEGER'):
        for policy in ('FULL','ADAPTIVE','UNIFORM','FROZEN'):
            rows=[r for r in all_results if r['stage']==128 and r['kind']==kind and r['policy']==policy and not r['shuffle']]
            costs[kind+'_'+policy]={'wall':statistics.median(r['work_wall_seconds'] for r in rows),'cpu':statistics.median(r['work_cpu_seconds'] for r in rows)}
    fastest_full=min((k for k in costs if k.endswith('_FULL')),key=lambda k:costs[k]['wall'])
    wallratio=costs['GLIM_ADAPTIVE']['wall']/costs[fastest_full]['wall']
    budget_names=('UNIFORM','FROZEN','SHUFFLE_ADAPTIVE')
    budget_gain=min(bpcs[n]-bpcs['ADAPTIVE'] for n in budget_names)
    deterioration=(groups['ADAPTIVE']-groups['FULL'])[draws].sum(axis=1)/events[draws].sum(axis=1)
    deterioration_upper=float(np.quantile(deterioration,.975))
    quality=point>=.02 and ci[0]>0
    cpu_ratio=costs['GLIM_ADAPTIVE']['cpu']/costs[fastest_full]['cpu']
    efficiency=wallratio<=.8 and cpu_ratio<=1.1 and deterioration_upper<=.002 and -ci[0]<=.002 and bpcs['BASE']-bpcs['ADAPTIVE']>=.01 and budget_gain>=.005
    signal=bool(quality or efficiency)
    verdict='DEVELOPMENT_SIGNAL_REQUIRES_UNSEEN_CONFIRMATION' if signal else 'NO_GAIN_IN_SELECTIVE_UPDATE_DEVELOPMENT_SCOPE'
    result={'verdict':verdict,'independent_probability_audit':audits,'bpc':bpcs,'strongest_quality_control':strongest,
            'point_gain_against_strongest':point,'paired_document_bootstrap_gain_ci95':ci,
            'costs':costs,'fastest_full_control':fastest_full,'adaptive_to_fastest_full_wall_ratio':wallratio,
            'adaptive_to_fastest_full_cpu_ratio':cpu_ratio,
            'budget_control_minimum_gain':budget_gain,'adaptive_minus_full_bpc_upper95':deterioration_upper,
            'quality_development_gate':bool(quality),'efficiency_development_gate':bool(efficiency),
            'independent_confirmation':False,'breakthrough':False,'jobs':len(all_results),'scope':'exposed development; seed-averaged paired documents, not independent corpus',
            'cases':all_results,'audit_wall_seconds':time.perf_counter()-START,'cpu_self_seconds':time.process_time()}
    with (OUT/'AUDIT_RESULT.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    lines=['# 선택적 관계 갱신 개발 캠페인','',verdict,'','| 비교 | 전체 원문 BPC |','|---|---:|']
    lines += [f'| {name} | {value:.9f} |' for name,value in bpcs.items()]
    lines += ['',f'최강 품질 대조: {strongest}. 추가 이득 {point:.9f} BPC, 문서 bootstrap95%구간 {ci}.',
              f'GLIM ADAPTIVE / 가장 빠른 FULL 전체처리 경과비 {wallratio:.4f}.',
              '기존216문서·평가88문서106147사건의 개발 판별이다. 두 seed는 자료 독립 반복이 아니다. 동정보codec 일치는 학습 효과의 공통성을 뜻하며 native 고유 우위를 입증하지 않는다.',
              '새로운 업데이트 배분 학습이며 FULL의 확률·학습을 정확 보존하는 최적화가 아니다. 전체 비용에는 입력·조건·정책·학습·저장·재로딩·예측이 포함된다. 감사/감독·준비 비용은 별도 합산해야 한다.',
              '이 판의 양성은 미노출 문서 확인·재현 전까지 획기적 결과가 아니다. 상시 연구GOAL은 실험 묶음 종료만으로 완료하지 않는다.',
              '사후 루미·전략레드팀 검토 대기.','',
              '| 단계 | 상태 |','|---|---|','| ① | 기존 완료 판정 |','| ② | 구현2/2·효과0/2 |','| ③ | 대기 |','| ④ | 대기 |','| ⑤ | 대기 |','| ⑥ | 대기 |',
              '전체 달성률 산정불가.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'verdict':verdict,'point_gain':point,'wall_ratio':wallratio}))
if __name__=='__main__':main()
