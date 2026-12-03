import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'_glim_indexed_relations_natural_development_20261012_encoding_repair'

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def fields(y):
    x=y-0xAC00
    return x//588,x//28%21,x%28

def worker():
    paths=[SOURCE/name for name in ['SCORES.json','FIT_NATIVE.json','FIT_HAN.json']]
    hashes={str(p):sha(p) for p in paths}
    data,native,han=[json.loads(p.read_text(encoding='utf-8-sig')) for p in paths]
    theta=native['theta']; beta=han['theta'][0]
    assert all(v==0 for v in han['theta'][1:]) and abs(beta)>1e-6
    prefix=[];last_doc=None;count=0;inactive=0;mass=[];inside=[];full=[];fixed=[];ranges=[];errors=[]
    documents={}
    for row in data['rows']:
        if row['doc']!=last_doc:
            prefix=[];last_doc=row['doc'];expected_pos=0
        assert row['position']==expected_pos
        expected_pos+=1
        source=prefix[-4:] if all(0xAC00<=y<=0xD7A3 for y in prefix) else []
        y=row['y'];bits=row['bits'];is_han=0xAC00<=y<=0xD7A3
        if is_han:
            gain=bits['R']-bits['NATIVE'];fg=bits['R']-bits['FIXED']
            if source:
                target=fields(y)
                a=math.fsum(theta[3*d+f] for d,s in enumerate(reversed(source)) for f in range(3) if fields(s)[f]==target[f])
                logzn=a-gain*math.log(2)
                logzh=beta-(bits['R']-bits['HAN'])*math.log(2)
                m=math.expm1(logzh)/math.expm1(beta)
                assert 0<m<1, (m,row['doc'],row['position'])
                n=-math.expm1(math.log1p(-m)-logzn)
                assert 0<n<1, (n,row['doc'],row['position'])
                mg=math.log(n/m,2);ig=gain-mg
                ranges.append((m,n));count+=1
            else:
                assert abs(gain)<1e-9 and abs(bits['R']-bits['HAN'])<1e-9
                mg=ig=0.;inactive+=1
            errors.append(abs(gain-(mg+ig)))
            mass.append(mg);inside.append(ig);full.append(gain);fixed.append(fg)
            doc=documents.setdefault(str(row['doc']),{'mass_gain_bits':0.,'internal_gain_vs_R_bits':0.,'internal_gain_vs_FIXED_bits':0.})
            doc['mass_gain_bits']+=mg;doc['internal_gain_vs_R_bits']+=ig;doc['internal_gain_vs_FIXED_bits']+=ig-fg
        if y==0x110000 or chr(y).isspace(): prefix=[]
        else: prefix.append(y)
    total=math.fsum(full)
    assert abs(total-139.3501839283996)<1e-7
    assert max(errors)<1e-7
    assert all(sha(p)==hashes[str(p)] for p in paths)
    result={'verdict':'PASS_STORED_CONDITIONAL_DECOMPOSITION','scope':'posthoc exposed stored model analysis',
        'input_sha256':hashes,'active_han_events':count,'inactive_han_events':inactive,'han_events':len(full),
        'han_total_gain_vs_R_bits':total,'mass_gain_on_han_events_bits':math.fsum(mass),
        'internal_gain_vs_R_bits':math.fsum(inside),'internal_gain_vs_FIXED_bits':math.fsum(inside)-math.fsum(fixed),
        'fixed_internal_gain_vs_R_bits':math.fsum(fixed),'max_recombination_error_bits':max(errors),
        'R_han_mass_range':[min(x[0] for x in ranges),max(x[0] for x in ranges)],
        'native_han_mass_range':[min(x[1] for x in ranges),max(x[1] for x in ranges)],'documents':documents,
        'new_fit':False,'new_score':False,'causal_structure_effect_measured':False}
    (HERE/'RESULT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':
    if '--worker' in sys.argv: worker()
    else:
        path=HERE.parent/'_glim_saved_loss_decomposition_20261012'/'analyze.py'
        spec=importlib.util.spec_from_file_location('saved_loss_watch',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        module.HERE=HERE;module.__file__=str(Path(__file__).resolve())
        module.supervise()
