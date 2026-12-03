"""One integrated synthetic preflight of only the new campaign boundaries."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
import time,json,gzip,pickle,math,ast,gc,importlib.util
from pathlib import Path
import numpy as np
from runtime import Stream,MODES
from independent import document
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
spec=importlib.util.spec_from_file_location('likelihood_campaign',HERE/'campaign.py')
campaign_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(campaign_module)
choose_rates=campaign_module.choose_rates


def main():
    start=time.perf_counter();cpu=time.process_time()
    for name in ('runtime.py','independent.py','campaign.py','watch_campaign.py'):ast.parse((HERE/name).read_text())
    book=json.loads((ROOT/'_glim_field_compiled_natural_prepared_20261012/CODEC_INPUT.json').read_text(encoding='utf-8'))
    with gzip.open(ROOT/'_glim_field_credit_campaign_20261014/output/stage_128/JAMO_SPARSE/MODEL.bin.gz','rb') as f:saved=pickle.load(f)
    text=' A가나 가라 나다! 각값 힣 🙂\n A가!';eta={m:r for m,r in zip(MODES,[.01,.1,1.,.1,.01,1.,.1])};lam=.3088954008395925
    reference,weights=document(book,saved,text,MODES,eta,lam);maximum=0.;weight_error=0.;codec_error=0.
    for codec in ('GLIM','PACKED','INTEGER'):
        stream=Stream(book,saved,MODES,eta,lam,codec);actual=stream.document(text)
        maximum=max(maximum,max(abs(a[m]-b[m]) for a,b in zip(actual,reference) for m in a))
        weight_error=max(weight_error,max(float(np.max(np.abs(stream.weights[m]-weights[m]))) for m in MODES))
        model=json.loads(json.dumps(stream.model()));replay=Stream(book,saved,model['modes'],model['eta'],model['cache_lambda'],model['codec'])
        restored=replay.document(text)
        codec_error=max(codec_error,max(abs(a[m]-b[m]) for a,b in zip(restored,reference) for m in a))
        assert model==replay.model()
        del stream,replay;gc.collect()
    assert maximum<1e-12 and weight_error<1e-10 and codec_error<1e-12
    c={'positive_eta_grid':[.01,.1,1.],'eta_tie_bpc':1e-12};fits=[]
    for r in c['positive_eta_grid']:
        fits.append({'eta':r,'events':181760,'rows':[{'id':1,'fold':0,'events':181760}],
                     'total_bits':{'BASE':1817600.,'CACHE':908800.,**{m:908800. for m in MODES}}})
    chosen,_=choose_rates(c,fits);assert all(x==0 for x in chosen.values())
    fits[1]['total_bits']['NATIVE']-=181760*.1
    chosen,_=choose_rates(c,fits);assert chosen['NATIVE']==.1 and chosen['JAMO']==0
    # Eta zero must preserve cache exactly up to normal floating-point rounding.
    stream=Stream(book,saved,MODES,0.,lam);zero=stream.document(text)
    zero_error=max(abs(row[m]-row['CACHE']) for row in zero for m in MODES);assert zero_error<1e-12
    result={'status':'INTEGRATED_CAMPAIGN_BOUNDARIES_PASS','synthetic_events':len(text)+1,'independent_probability_max_error':maximum,
        'independent_weight_max_error':weight_error,'three_codec_replay_max_error':codec_error,'eta_zero_cache_error':zero_error,
        'per_mode_rate_selection_checked':True,'tie_smallest_eta_checked':True,'natural_documents_scored':0,
        'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu}
    with (HERE/'PREFLIGHT_CAMPAIGN.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps(result))


if __name__=='__main__':main()
