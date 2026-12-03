import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import sys,importlib.util,json,math,pickle,time,hashlib,gc
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.optimize import minimize

H=Path(__file__).resolve().parent;ROOT=H.parent;B90=ROOT/'_glim_dynamic_word_learning_b90_20261004'
spec=importlib.util.spec_from_file_location('b91_base',B90/'core.py');b=importlib.util.module_from_spec(spec);sys.modules[spec.name]=b;spec.loader.exec_module(b)
B89=b.B89;B77=b.B77;B71=b.B71;p=b.p;EOS=p.EOS
def load(path):return json.loads(Path(path).read_text(encoding='utf8'))
def save(name,value):(H/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def verify():
    lock=load(H/'LOCK.json');assert sha(H/'CONTRACT.md')==lock['contract_sha256']
    for e in lock['inputs']:assert sha(e['path'])==e['sha256'],e['path']
    for n,d in lock['code'].items():assert sha(H/n)==d,n
    for directory in (B90,B89):
        for e in load(directory/'CLOSURE.json')['artifacts']:assert sha(e['path'])==e['sha256'],e['path']
def pos(word,where):return 0 if where=='FIRST' else len(word)-1
def eligible_word(w):return 1<=len(w)<=16 and b.han(w)
def copied_value(sources,prog,donor=None):
    kind,a,bb,*args=prog;donor=bb if donor is None else donor;word=sources[donor]
    if kind=='FIELD':
        ap,bp,mask=args;v=b.values(word[pos(word,bp)])
        return json.dumps([v[k] for k in range(3) if mask&(1<<k)],separators=(',',':'))
    remove,take=args;return word[-take:]
def valid(sources,prog,donor=None):
    kind,a,bb,*args=prog;donor=bb if donor is None else donor
    if len(sources)<3 or a>=len(sources) or bb>=len(sources) or donor>=len(sources) or donor==a:return False
    if not eligible_word(sources[a]) or not eligible_word(sources[bb]) or not eligible_word(sources[donor]):return False
    if kind=='SPLICE':
        remove,take=args
        return len(sources[a])>remove and len(sources[donor])>=take
    return True
def swap_donor(sources,prog):
    bb=prog[2];available=[j for j in range(len(sources)) if valid(sources,prog,j)]
    assert bb in available
    return available[(available.index(bb)+1)%len(available)]
def execute(sources,prog,swap=False):
    if not valid(sources,prog):return None
    kind,a,bb,*args=prog;donor=swap_donor(sources,prog) if swap else bb
    left=b.native(sources[a]);right=b.native(sources[donor])
    if kind=='FIELD':
        ap,bp,mask=args;i=pos(left,ap);j=pos(right,bp);bitmask=0
        for k,field in enumerate(('CHO','JUNG','JONG')):
            if mask&(1<<k):bitmask|=b.patch(field,0)[0]
        out=list(left);out[i]=(left[i]&~bitmask)|(right[j]&bitmask)
        return p.tilt.literal(tuple(out))
    remove,take=args;prefix=left[:-remove] if remove else left
    return p.tilt.literal(prefix+right[-take:])
def reference_execute(sources,prog,swap=False):
    if not valid(sources,prog):return None
    kind,a,bb,*args=prog;donor=swap_donor(sources,prog) if swap else bb;left,right=sources[a],sources[donor]
    if kind=='SPLICE':
        remove,take=args;return (left[:-remove] if remove else left)+right[-take:]
    ap,bp,mask=args;i=pos(left,ap);v=list(b.values(left[i]));u=b.values(right[pos(right,bp)])
    for k in range(3):
        if mask&(1<<k):v[k]=u[k]
    return left[:i]+chr(0xac00+588*v[0]+28*v[1]+v[2])+left[i+1:]

def actual_changes(template,target,prog):
    if prog[0]=='FIELD':
        i=pos(template,prog[3]);old,new=b.values(template[i]),b.values(target[i])
        return {str(k):new[k] for k in range(3) if old[k]!=new[k]}
    prefix=0
    while prefix<min(len(template),len(target)) and template[prefix]==target[prefix]:prefix+=1
    suffix=0
    while suffix<min(len(template)-prefix,len(target)-prefix) and template[-1-suffix]==target[-1-suffix]:suffix+=1
    old=template[prefix:len(template)-suffix if suffix else len(template)];new=target[prefix:len(target)-suffix if suffix else len(target)]
    changes={}
    for i,glyph in enumerate(new):
        v=b.values(glyph);u=b.values(old[i]) if i<len(old) else (None,None,None)
        for k in range(3):
            if v[k]!=u[k]:changes[f'{i}:{k}']=v[k]
    return changes

def discover(records):
    book={}
    def observe(prog,sources,r):
        key=tuple(prog);entry=book.setdefault(key,{'count':0,'templates':set(),'donors':set(),'docs':set(),'copied':set(),'changes':defaultdict(set),'by_template':defaultdict(set),'pairs':set(),'examples':[]})
        left,right=sources[prog[1]],sources[prog[2]];entry['count']+=1;entry['templates'].add(left);entry['donors'].add(right);entry['docs'].add(r['doc']);entry['copied'].add(copied_value(sources,prog));entry['by_template'][left].add(r['w']);entry['pairs'].add((left,right))
        for coord,value in actual_changes(left,r['w'],prog).items():entry['changes'][coord].add(value)
        if len(entry['examples'])<8:entry['examples'].append({'doc':r['doc'],'pos':r['pos'],'template':left,'donor':right,'target':r['w']})
    for r in records:
        sources=r['sources'];target=r['w']
        if len(sources)<3 or not b.han(target) or target in sources:continue
        for a,left in enumerate(sources):
            if not eligible_word(left):continue
            if len(left)==len(target):
                diff=[i for i in range(len(left)) if left[i]!=target[i]]
                if len(diff)==1 and diff[0] in (0,len(left)-1):
                    i=diff[0];v,t=b.values(left[i]),b.values(target[i]);required=sum(1<<k for k in range(3) if v[k]!=t[k])
                    for ap in ('FIRST','LAST'):
                        if pos(left,ap)!=i:continue
                        for donor,right in enumerate(sources):
                            if donor==a or not eligible_word(right):continue
                            for bp in ('FIRST','LAST'):
                                u=b.values(right[pos(right,bp)])
                                for mask in range(1,8):
                                    if mask&required!=required:continue
                                    if all(u[k]==t[k] for k in range(3) if mask&(1<<k)):observe(['FIELD',a,donor,ap,bp,mask],sources,r)
            for remove in (0,1,2):
                if len(left)<=remove:continue
                prefix=left[:-remove] if remove else left;take=len(target)-len(prefix)
                if not 1<=take<=3 or not target.startswith(prefix):continue
                for donor,right in enumerate(sources):
                    if donor==a or not eligible_word(right) or len(right)<take:continue
                    if right[-take:]==target[len(prefix):]:observe(['SPLICE',a,donor,remove,take],sources,r)
    eligible=[key for key,e in book.items() if e['count']>=2 and len(e['templates'])>=2 and len(e['donors'])>=2 and len(e['docs'])>=2 and len(e['copied'])>=2 and any(len(v)>=2 for v in e['changes'].values())]
    programs={};summary={}
    for arm in ('TRUE','TOKEN_PROGRAM'):
        possible=eligible if arm=='TRUE' else [k for k in eligible if k[0]=='SPLICE' or k[-1]==7]
        selected=sorted(possible,key=lambda k:(-book[k]['count'],k))[:24];programs[arm]=[list(k) for k in selected]
        rows=[]
        for key in selected:
            e=book[key];rows.append({'descriptor':list(key),'count':e['count'],'templates':sorted(e['templates']),'donors':sorted(e['donors']),'docs':sorted(e['docs']),'copied_values':sorted(e['copied']),'changed_values':{k:sorted(v) for k,v in sorted(e['changes'].items())},'same_template_multiple_output_groups':sum(len(v)>1 for v in e['by_template'].values()),'positive_pairs':[list(pair) for pair in sorted(e['pairs'])],'examples':e['examples']})
        summary[arm]={'grammar_candidates':2072 if arm=='TRUE' else 728,'raw_observed_candidates':sum(arm=='TRUE' or k[0]=='SPLICE' or k[-1]==7 for k in book),'eligible_candidates':len(possible),'selected':rows}
    summary['rejected_copied_diverse_but_changed_constant']=sum(len(e['copied'])>=2 and not any(len(v)>=2 for v in e['changes'].values()) for e in book.values())
    return programs,summary

def training_pairs(records,known):
    words=sorted(known);ids={w:j+1 for j,w in enumerate(words)};radix=len(ids)+1;pairs=set()
    for r in records:
        source=r['sources']
        if len(source)<3:continue
        for a,left in enumerate(source):
            if not eligible_word(left):continue
            for bb,right in enumerate(source):
                if bb!=a and eligible_word(right):pairs.add(ids[left]*radix+ids[right])
    return words,radix,pairs
def novel_pair(a,b,ids,radix,pairs):
    return a not in ids or b not in ids or ids[a]*radix+ids[b] not in pairs

def cache(split,programs,parent,model,lookup,D,known,fold,ids,radix,pairs,discovery):
    start=time.perf_counter();records=load(B77/(split+'_RECORDS.json'));ctx,symbols=b.contexts(split)
    ntrue=len(programs['TRUE']);ntoken=len(programs['TOKEN_PROGRAM']);K=8+2*ntrue+ntoken
    rows=[];logmass=[];words=[];entry=[];feature=[];match=[];rest=[];base=[];doc=[];layers={k:[] for k in ('newsource','newpair','noncopy','generated','newgenerated')};hittemplates=set();hitdocs=set();examples=[]
    active=np.zeros(K,dtype=np.int64);swapstats={'active':0,'alternative_donor':0,'copied_value_changed':0,'output_changed':0,'no_alternative_kept_original':0}
    novelcopied=0;novelcopiedhit=0;copy_outputs=defaultdict(int);maxreplay=0.;minrest=1.;familyhits=defaultdict(int)
    for row,r in enumerate(records):
        sources=r['sources'];state=ctx[(r['doc'],r['pos'])];assert list(reversed(state.copy_history))==sources
        mode=1-fold[r['doc']] if split=='TRAIN' else 'CHAR_MIX';outputs=[sources[j] if j<len(sources) else None for j in range(8)];true=[]
        for kind in ('TRUE','TOKEN_PROGRAM','SWAPPED_VALUE'):
            plist=programs['TRUE'] if kind=='SWAPPED_VALUE' else programs[kind]
            for pi,prog in enumerate(plist):
                out=execute(sources,prog,kind=='SWAPPED_VALUE');assert out==reference_execute(sources,prog,kind=='SWAPPED_VALUE');outputs.append(out)
                if out is not None and out in sources:copy_outputs[kind]+=1
                if kind=='TRUE':true.append(out)
                if kind=='SWAPPED_VALUE' and out is not None:
                    swapstats['active']+=1;j=swap_donor(sources,prog);swapstats['alternative_donor']+=int(j!=prog[2]);swapstats['no_alternative_kept_original']+=int(j==prog[2]);swapstats['copied_value_changed']+=int(copied_value(sources,prog,j)!=copied_value(sources,prog));swapstats['output_changed']+=int(out!=true[pi])
                if kind=='TRUE' and out is not None and copied_value(sources,prog) not in discovery['TRUE']['selected'][pi]['copied_values']:
                    novelcopied+=1;novelcopiedhit+=int(out==r['w'] and r['w'] not in sources)
        selected=sorted({w for w in outputs if w is not None});query=parent.query(state,selected,mode);none,copies=b.weight_parts(model,lookup,state)
        end,lp=parent.prefix(state,r['w'],mode);actual=lp+math.log(parent.scalar(end,int(r['d']),mode));maxreplay=max(maxreplay,abs(actual-r['lp']));assert abs(actual-r['lp'])<1e-10
        copied=copies.get(r['w'],0.);ref=float(np.logaddexp(math.log(none)+actual,math.log(copied)+math.log(D[int(r['d'])]) if copied else -math.inf));base.append(ref);doc.append(r['doc']);noncopy=r['w'] not in sources
        newpair=len(sources)>=3 and any(novel_pair(left,right,ids,radix,pairs) for a,left in enumerate(sources) if eligible_word(left) for j,right in enumerate(sources) if j!=a and eligible_word(right))
        generated=noncopy and any(out==r['w'] for out in true);novelhits=[]
        for prog,out in zip(programs['TRUE'],true):
            if out!=r['w'] or not noncopy:continue
            familyhits[prog[0]]+=1;left,right=sources[prog[1]],sources[prog[2]]
            if novel_pair(left,right,ids,radix,pairs):novelhits.append((left,right));hittemplates.add(left);hitdocs.add(r['doc'])
        if novelhits:examples.append({'row':row,'doc':r['doc'],'target':r['w'],'pairs':[list(pair) for pair in novelhits]})
        for k,value in (('newsource',any(s not in known for s in sources)),('newpair',newpair),('noncopy',noncopy),('generated',generated),('newgenerated',bool(novelhits))):layers[k].append(value)
        outside0=math.fsum([1.,*[-math.exp(query[w]) for w in selected]]);assert outside0>1e-12
        outside=none*outside0+math.fsum(v for w,v in copies.items() if w not in query);rest.append(outside);minrest=min(minrest,outside);ix={}
        for word in selected:
            ix[word]=len(rows);rows.append(row);words.append(word);match.append(word==r['w']);logmass.append(float(np.logaddexp(math.log(none)+query[word],math.log(copies[word]) if copies.get(word,0)>0 else -math.inf)))
        for f,out in enumerate(outputs):
            if out is not None:entry.append(ix[out]);feature.append(f);active[f]+=1
    data={'row':np.asarray(rows,dtype=np.int32),'logmass':np.asarray(logmass),'word':np.asarray(words,dtype=str),'entry':np.asarray(entry,dtype=np.int32),'feature':np.asarray(feature,dtype=np.int16),'match':np.asarray(match,dtype=bool),'rest':np.asarray(rest),'base':np.asarray(base),'doc':np.asarray(doc,dtype=np.int32),'K':np.asarray(K),**{k:np.asarray(v,dtype=bool) for k,v in layers.items()}}
    normalization=data['rest']+np.bincount(data['row'],weights=np.exp(data['logmass']),minlength=len(records));error=float(np.max(np.abs(normalization-1)));assert error<1e-12
    summary={'chunks':len(records),'symbols':symbols,'entries':len(rows),'incidences':len(entry),'active_counts':active.tolist(),'base_joint_max_error':maxreplay,'min_rest':minrest,'theta_zero_normalization_error':error,'layer_counts':{k:int(v.sum()) for k,v in data.items() if k in layers},'unseen_generated_template_words':sorted(hittemplates),'unseen_generated_docs':sorted(hitdocs),'unseen_generated_examples':examples,'family_generated_feature_hits':dict(familyhits),'swap':swapstats,'program_outputs_already_in_copy_pool':dict(copy_outputs),'new_copied_value_activations':novelcopied,'new_copied_value_noncopy_hits':novelcopiedhit,'internal_seconds':time.perf_counter()-start}
    return data,summary

def columns(programs):
    nt=len(programs['TRUE']);nk=len(programs['TOKEN_PROGRAM']);off=8+nt+nk
    return {'TRUE':list(range(8+nt)),'TOKEN_PROGRAM':list(range(8))+list(range(8+nt,off)),'SWAPPED_VALUE':list(range(8))+list(range(off,off+nt))}
def fit(data,programs):
    models={}
    for name,cols in columns(programs).items():
        obj=b.Objective(data,cols);result=minimize(obj.fun,np.zeros(len(cols)),jac=True,method='L-BFGS-B',options={'maxiter':200,'maxfun':1000,'ftol':1e-14,'gtol':1e-6})
        loss,grad,delta,z,posterior=obj.evaluate(result.x);gap=float(grad@grad/2)
        entry={'theta':result.x.tolist(),'columns':cols,'objective':loss,'gradient':grad.tolist(),'gap_bound_nat':gap,'iterations':int(result.nit),'calls':obj.calls,'success':bool(result.success),'message':str(result.message)};save('FIT_'+name+'.json',entry);assert gap<=.01,'Checkpoint saved; optimizer uncertified';models[name]=entry
    return models
def scores(data,models):
    copy=load(B90/'MODEL.json')['COPY_TILT'];out={'REF':data['base'],'COPY_TILT':data['base']+b.Objective(data,list(range(8))).evaluate(np.asarray(copy['theta']))[2]}
    for name,m in models.items():out[name]=data['base']+b.Objective(data,m['columns']).evaluate(np.asarray(m['theta']))[2]
    return out
def ci(data,preds,mask=None):
    docs=sorted(set(map(int,data['doc'])));mask=np.ones(len(data['doc']),dtype=bool) if mask is None else mask
    gains=np.asarray([[float(((preds['TRUE']-preds[n])/math.log(2))[mask&(data['doc']==d)].sum()) for d in docs] for n in ('REF','COPY_TILT','TOKEN_PROGRAM','SWAPPED_VALUE')]);rng=np.random.default_rng(9101);ix=rng.integers(0,len(docs),(2000,len(docs)));boot=gains[:,ix].sum(axis=2).min(axis=0)
    return np.quantile(boot,[.025,.975]).tolist()
def results(data,preds,summary,programs):
    scores={}
    for name,lp in preds.items():
        gain=(lp-preds['REF'])/math.log(2);score={'loss_bits':float(-lp.sum()/math.log(2)),'BPC':float(-lp.sum()/math.log(2)/summary['symbols']),'gain_vs_REF_bits':float(gain.sum())}
        for key in ('newsource','newpair','noncopy','generated','newgenerated'):score[key+'_gain_bits']=float(gain[data[key]].sum())
        scores[name]=score
    fullci=ci(data,preds);pairci=ci(data,preds,data['newpair']);sample=len(summary['unseen_generated_template_words'])>=20 and len(summary['unseen_generated_docs'])>=8
    gates={'sample':sample,'overall':all(scores['TRUE']['loss_bits']<scores[n]['loss_bits'] for n in ('REF','COPY_TILT','TOKEN_PROGRAM','SWAPPED_VALUE')),'past_only_newpair':all(scores['TRUE']['newpair_gain_bits']>scores[n]['newpair_gain_bits'] for n in ('REF','COPY_TILT','TOKEN_PROGRAM','SWAPPED_VALUE')),'overall_CI':fullci[0]>0,'newpair_CI':pairci[0]>0,'unseen_generated_gain':scores['TRUE']['newgenerated_gain_bits']>scores['COPY_TILT']['newgenerated_gain_bits']}
    status='NO_SUPPORTED_VARIABLE_PROGRAM_IN_SCOPE' if not programs['TRUE'] else 'INCONCLUSIVE_VARIABLE_TRANSFER_SAMPLE' if not sample else 'LIMITED_VARIABLE_BINDING_SIGNAL' if all(gates.values()) else 'NO_GAIN_IN_VARIABLE_BINDING_SCOPE'
    return {'status':status,'gates':gates,'scores':scores,'overall_strongest_doc_CI_bits':fullci,'newpair_strongest_doc_CI_bits':pairci,'EVAL':summary,'stage2_checklist_percent':83,'goal_percent':0,'scope':'Exposed development variable-source word program diagnostic; grammar supplied, no semantic roles or GLIM ownership/total-cost/Transformer claim'}
def credit(data,model):
    obj=b.Objective(data,model['columns']);t=np.asarray(model['theta']);zero=t.copy();zero[8:]=0;pos=t.copy();pos[8:]=np.maximum(pos[8:],0)
    full=obj.evaluate(t)[2];without=obj.evaluate(zero)[2];positive=obj.evaluate(pos)[2];plus=(positive-without)/math.log(2);minus=(full-positive)/math.log(2)
    return {'program_theta':t[8:].tolist(),'scope':'Fixed TRUE COPY theta, positive additions then negative; order dependent, no new fit','layers':{k:{'positions':int(mask.sum()),'positive_addition_bits':float(plus[mask].sum()),'negative_addition_bits':float(minus[mask].sum()),'total_program_increment_bits':float((plus+minus)[mask].sum())} for k,mask in {'all':np.ones(len(full),dtype=bool),'noncopy':data['noncopy'],'generated':data['generated'],'newgenerated':data['newgenerated']}.items()}}
