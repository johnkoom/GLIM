"""Fixed positive, interaction and negative fixture check of the new learner."""
import importlib.util,math
import numpy as np
import core as c

def run():
    spec=importlib.util.spec_from_file_location('b109_fixture_source',c.ROOT/'_glim_conditional_relation_b109_20261006'/'fixtures.py')
    f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)
    fs=f.fixtures()
    fs['CONFLICT_REVERSED']={s:[{**r,'target':'라' if r['target']=='다' else '다'} for r in rows] for s,rows in fs['CONFLICT'].items()}
    c.save('SYNTHETIC_FIXTURES.json',fs)
    models={};summary={};states={}
    def rows(rs):
        return [{'doc':r['doc'],'w':r['target'],'d':r['boundary'],
                 'native_h':(c.word(r['context']),c.word(r['source'])),
                 'y':c.atom(r['target'],r['boundary'])} for r in rs]
    for name,splits in fs.items():
        fit,probe=rows(splits['FIT']),rows(splits['PROBE'])
        base,yi,rp=c.base_fit(fit);fit_lp=np.full(len(fit),-math.log(6));probe_lp=np.full(len(probe),-math.log(6))
        ms={kind:c.train_tree(fit,fit_lp,base,yi,rp,kind) for kind in ['LEXICAL','ABSOLUTE','RELATIVE']}
        exact={kind:c.exact_fit(fit,yi,kind) for kind in ['SOURCE','CONTEXT','PAIR']}
        p,_=c.score_models(base,{**exact,**ms},probe,probe_lp)
        summary[name]={kind:float((p[kind]-p['ROOT']).sum()/c.LN2) for kind in ms}
        states[name]={'base':base,'models':ms}
    c.save('SYNTHETIC_MODELS.json',states)
    alias=[{'doc':0,'w':target,'d':boundary,'native_h':(c.word('가'),c.word(source)),
            'y':c.atom(target,boundary)} for source,target in [('가','다'),('나','라')]
           for boundary in [32,10] for repeat in range(8)]
    ab,ayi,arp=c.base_fit(alias)
    am=c.train_tree(alias,np.full(len(alias),-math.log(6)),ab,ayi,arp,'RELATIVE')
    root=(1<<len(alias))-1
    rootcs=next(x['candidates'] for x in am['candidate_trace'] if int(x['mask'],16)==root)
    equal_alias_rel=[pi for pi,p in enumerate(am['conditions']) if p[0]=='RELATION' and p[3]=='CHO']
    c.save('SYNTHETIC_ALIAS.json',{'base':ab,'model':am,'fit_rows':[{**r,'native_h':r['native_h']} for r in alias],'eligible_relation_ids':equal_alias_rel})
    gates={'positive_relative_gain':summary['POSITIVE']['RELATIVE']>0,
           'conflict_relative_gain':summary['CONFLICT']['RELATIVE']>0,
           'conflict_relative_above_absolute':summary['CONFLICT']['RELATIVE']>summary['CONFLICT']['ABSOLUTE']+1e-8,
           'reversed_conflict_relative_gain':summary['CONFLICT_REVERSED']['RELATIVE']>0,
           'relation_alias_candidates_preserved':len(equal_alias_rel)==4 and all(pi in rootcs for pi in equal_alias_rel),
           'negative_no_splits':all(not m['trace'] for m in states['NEGATIVE']['models'].values())}
    return {'gates':gates,'probe_gain_vs_root_bits':summary,'finite_uniform_parent_atoms':6,
            'scope':'Synthetic three-fixture preservation only; no natural or ownership claim'}
