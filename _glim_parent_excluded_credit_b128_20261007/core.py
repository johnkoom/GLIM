"""Reuse fixed sparse relation learning with document-excluded parent priors."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,time
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent
sp=importlib.util.spec_from_file_location('b128_fixed_relation_helpers',ROOT/'_glim_sparse_relation_write_b127_20261007'/'core.py')
old=importlib.util.module_from_spec(sp);sp.loader.exec_module(old)
for k in ['parent','chain','load','sha','PROP','CONF','data','source','field_data','pooled_parts','glyph_tables','fit','confirm','stage_tables','dense','sparse','probability','pack','unpack','description','fixtures','KINDS','FIELDS','MODES']:
    globals()[k]=getattr(old,k)
OLD=ROOT/'_glim_witness_conditions_b119_20261007';LABELS=['RLOO_'+x for x in old.LABELS]
NAMES=old.NAMES+[label+'_'+kind for kind in KINDS for label in LABELS];PRIMARY=34;REFS=[i for i in range(43) if i not in (34,42)]
def save(n,o):
    p=H/n;assert not p.exists(),p;p.write_text(json.dumps(o,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def verify():
    for r in load(H/'LOCK.json')['files']:assert sha(r['path'])==r['sha256'],r['path']
def credit_parents(docs,g,included,confbase,conf):
    out=np.empty_like(included);manifest=[]
    for held in PROP:
        tick=time.perf_counter();ids=[d for d in PROP if d!=held];assert held not in ids and len(ids)==5
        raw=chain.parent.parent_fit(docs,set(ids));name='PARENT_EXCLUDE_'+str(held)+'.json';p=H/name;assert not p.exists()
        p.write_text(json.dumps(chain.parent.parent_json(raw),ensure_ascii=False,separators=(',',':'))+'\n',encoding='utf-8')
        restored=chain.parent.parent_unjson(load(p));projected=chain.prepare_parent(restored);rows=np.array([i for i,r in enumerate(g) if r[0]==held],dtype=np.int64)
        out[rows]=parent.base_prob([g[i] for i in rows],projected)
        manifest.append({'heldout_doc':held,'fit_doc_ids':ids,'fit_symbols':sum(len(docs[d]) for d in ids),'scored_doc_ids':[held],
            'scored_rows':len(rows),'parent_file':name,'parent_sha256':sha(p),'parent_json_bytes':p.stat().st_size,'seconds':time.perf_counter()-tick})
        del raw,restored,projected
    assert np.all(np.isfinite(out)) and np.all(out>0)
    np.savez_compressed(H/'CREDIT_PRIORS.npz',included=included,excluded=out,confirm=confbase,
        rows_g=np.array([[r[0],r[1],r[2],len(r[3])==2,r[5]] for r in g]),rows_conf=np.array([[r[0],r[1],r[2],len(r[3])==2,r[5]] for r in conf]))
    save('CREDIT_PARENT_FITS.json',manifest);return out
def summarize(q,records):
    loss=-np.log2(q);did=np.array([r[0] for r in records]);ids=sorted(chain.B);db=np.array([loss[did==d].sum(axis=0) for d in ids]);bpc=loss.sum(axis=0)/len(records)
    draw=np.random.default_rng(12801).integers(0,len(ids),(2000,len(ids)));sample=db[draw].sum(axis=1);ci=np.quantile((sample[:,REFS]-sample[:,PRIMARY,None]).min(axis=1),[.025,.975]).tolist()
    gate=bool(all(bpc[i]-bpc[PRIMARY]>=.002 for i in REFS) and ci[0]>0)
    return {'status':'LIMITED_PARENT_EXCLUDED_CREDIT_GAIN' if gate else 'NO_GAIN_IN_PARENT_EXCLUDED_CREDIT_SCOPE','models':NAMES,'bpc':bpc.tolist(),
        'bits':loss.sum(axis=0).tolist(),'doc_bits':db.tolist(),'doc_ids':ids,'symbols':len(records),'primary':PRIMARY,'references':REFS,
        'equivalent_JAMO_reference_excluded':42,'strongest_doc_ci':ci,'quality_gate':gate,'independent_final_test':False,
        'native_exclusive_quality_proven':False,'Credit_parent_R_doc_excluded':True,'source_alphabet_doc_excluded':False,
        'new_credit_parent_fits':6,'new_deployment_parent_fits':0,'full_OOF':False,'stage2_percent':83,'goal_percent':0}
