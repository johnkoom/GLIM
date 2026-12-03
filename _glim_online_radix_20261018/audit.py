"""Independent raw Counter and original prediction engine audit, then fixed decision."""
import time
START=time.perf_counter()
import json,sys,math,gzip,pickle,hashlib,statistics,importlib.util
from pathlib import Path
from collections import Counter
HERE=Path(__file__).resolve().parent;OUT=HERE/'output'

def digest(value):return hashlib.sha256(json.dumps(value,separators=(',',':')).encode()).hexdigest()
def main():
    c=json.loads((HERE/'CONTRACT.json').read_text(encoding='utf-8'))
    for path,h in c['inputs'].items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h
    for name,h in c['sources'].items():assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==h
    watch=json.loads((OUT/'WATCH.json').read_text(encoding='utf-8'));assert watch['status']=='COMPLETE'
    spec=importlib.util.spec_from_file_location('independent_reference',Path(c['reference_engine']))
    ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
    docs=[json.loads(line) for line in Path(c['documents']).read_text(encoding='utf-8').splitlines()]
    assert len(docs)==216 and len({d['pageid'] for d in docs})==216
    assert Counter(d['partition'] for d in docs)=={'TRAIN':128,'DEV':24,'CONF':64}
    enc=ref.Encoding('INTEGER')
    train=[(d['pageid'],[enc.encode(ord(ch)) for ch in d['text']]+[enc.encode(ref.EOS)]) for d in docs if d['partition']=='TRAIN']
    evaluation=[(d['pageid'],[enc.encode(ord(ch)) for ch in d['text']]+[enc.encode(ref.EOS)]) for d in docs if d['partition']!='TRAIN']
    def raw(x):return tuple(raw(v) for v in x) if isinstance(x,tuple) else 0xAC00+x if x>=0 else -x-1
    results=[];checks=[]
    for stage in (16,48,128):
        assert len(train[:stage])==stage and len(evaluation)==88
        parents={};routes={i:Counter() for i in range(28)}
        for identity,values in train[:stage]:
            state=(enc.encode(ref.START),enc.encode(ref.START),(),())
            for y in values:
                for key in enc.keys(state):parents.setdefault(key,Counter())[y]+=1
                if y>=0 and state[2] and state[1]>=0:routes[enc.fields(state[1])[2]][y]+=1
                state=enc.advance(state,y)
        normalized=[(name,raw(key),sorted((raw(y),n) for y,n in counts.items())) for (name,key),counts in parents.items()]
        normalized += [('ROUTE',(source,),sorted((raw(y),n) for y,n in counts.items())) for source,counts in routes.items() if counts]
        normalized.sort(key=lambda x:repr(x[:2]));expected_hash=digest(normalized);del normalized
        reference=ref.FrozenLM(enc,[(name,key,tuple(counts.items())) for (name,key),counts in parents.items()],list(routes.items()))
        expected_docs=reference.predict(evaluation)
        expected=[p for doc,ps in expected_docs for p in ps]
        expected_rows=[(doc,len(ps),math.fsum(-math.log2(p) for p in ps)) for doc,ps in expected_docs]
        max_error=0.;count=0
        for registered in c['order']:
            if registered[0]!=stage:continue
            label='_'.join(map(str,registered));folder=OUT/label
            result=json.loads((folder/'RESULT.json').read_text(encoding='utf-8'))
            job=json.loads((OUT/(label+'.watch.json')).read_text(encoding='utf-8'))
            result['measured_work_seconds']=result['work_finished_perf_counter']-job['started_perf_counter']
            assert 0<result['measured_work_seconds']<=job['wall_seconds']
            assert result['audit']['count_digest']==expected_hash,'independent count digest'
            with gzip.open(folder/'probabilities.pkl.gz','rb') as f:actual=pickle.load(f)
            assert len(actual)==len(expected)==result['evaluation_events']
            err=max(abs(a-b) for a,b in zip(actual,expected));max_error=max(max_error,err)
            assert err<=1e-12,'probability equivalence'
            assert len(result['documents'])==len(expected_rows)
            for row,(identity,events,bits) in zip(result['documents'],expected_rows):
                assert row['doc']==identity and row['events']==events and abs(row['bits']-bits)<=1e-8
            bpc=math.fsum(r['bits'] for r in result['documents'])/len(expected)
            assert abs(bpc-math.fsum(bits for identity,events,bits in expected_rows)/len(expected))<=1e-10
            result['bpc']=bpc;results.append(result);count+=len(actual)
        checks.append({'stage':stage,'count_digest':expected_hash,'probabilities_checked':count,'max_error':max_error})
    medians={}
    for kind in ('GLIM','PACKED','INTEGER'):
        for backend in ('DICT','CSR','RADIX'):
            rows=[r for r in results if r['stage']==128 and r['kind']==kind and r['backend']==backend]
            assert len(rows)==3
            medians[kind+'_'+backend]={'wall':statistics.median(r['measured_work_seconds'] for r in rows),
                                     'cpu':statistics.median(r['work_cpu_seconds'] for r in rows),
                                     'model_bytes':statistics.median(r['model_bytes'] for r in rows),
                                     'bpc':rows[0]['bpc']}
    others={k:v for k,v in medians.items() if k!='GLIM_RADIX'}
    best=min(others,key=lambda k:others[k]['wall']);native=medians['GLIM_RADIX'];control=others[best]
    passed=native['wall']<=.8*control['wall'] and native['cpu']<=1.1*control['cpu']
    verdict='LIMITED_MATCHED_WORK_COST_SIGNAL' if passed else 'NO_GAIN_IN_REGISTERED_TOTAL_COST_SCOPE'
    value={'status':'PASS_INDEPENDENT_COUNTS_AND_FULL_RAW_PROBABILITIES','verdict':verdict,'checks':checks,
           'primary_medians':medians,'strongest_control':best,'native_to_control_wall_ratio':native['wall']/control['wall'],
           'native_to_control_cpu_ratio':native['cpu']/control['cpu'],'scale_results':results,
           'quality_scope':'exposed development exact equivalence, not independent quality or sample efficiency',
           'audit_wall_seconds':time.perf_counter()-START,'audit_cpu_self_seconds':time.process_time()}
    with (OUT/'AUDIT_RESULT.json').open('x',encoding='utf-8') as f:json.dump(value,f,indent=2)
    lines=['# 온라인 압축 경로 공유 통합 결과','',f'판정: {verdict}.','',
           '모든 결과는 기존 노출 자료의 정확 동치 비용 범위다. 자료 효율·새 관계 학습·독립 품질 향상·Transformer 승리를 주장하지 않는다.','',
           '| 최대128문서, 기술3반복 중앙값 | 전체 측정 작업 초 | CPU 초 | 저장 바이트 | BPC |','|---|---:|---:|---:|---:|']
    for name,r in medians.items():lines.append(f"| {name} | {r['wall']:.3f} | {r['cpu']:.3f} | {r['model_bytes']:.0f} | {r['bpc']:.9f} |")
    lines+=['',f'가장 빠른 대조: {best}. Native RADIX/대조 경과비 {value["native_to_control_wall_ratio"]:.4f}.',
            '측정 작업에는 입력·직접 인코딩·온라인 학습·필요한 CSR변환·저장·해제·재로딩·전체 예측이 포함된다. 검산용 Unicode 복원과 저장된 예측 감사는 그 뒤이며 별도 비용으로 기록했다. 감독기 총시간은 이 검산까지 포함한다.',
            '공정한 직접 코드 대조를 사용했다. 실행 순서/공유 OS캐시/단일 기기/Python 구현에 한정하며 전력이나 보편적 하드웨어 우위는 미측정이다. 각 모델 파일은 온라인 갱신용 장부와 해시색인을 포함하며 최소 배포 압축이라고 하지 않는다.',
            '사후 전략 레드팀 검토는 아직 별도 완료해야 한다.','',
            '| 단계 | ① | ②현재 | ③ | ④ | ⑤ | ⑥ |','|---|---|---|---|---|---|---|',
            '| 상태 | 기존 완료 판정 | 구현2/2·효과0/2 | 대기 | 대기 | 대기 | 대기 |',
            '기능과 효과 관문을 합산하지 않으며 전체 달성률은 산정하지 않는다. 이번 비용 검사는 단계④ 완료로 세지 않는다.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'verdict':verdict,'best':best,'wall_ratio':value['native_to_control_wall_ratio']}))
if __name__=='__main__':main()
