import core as c
import time
c.verify()
tick=time.perf_counter()
book=c.load(c.H/'ADDRESS_BOOK.json')
train=c.load(c.H/'TRAIN.json')
families={}
for name,kind,absolute in [('ABSOLUTE_ROLE_JOINT','JOINT',True),('RELATIVE_ROLE_JOINT','JOINT',False),('ADDITIVE_OFFSET','ADDITIVE',False)]:
    families[name]=[c.fit(train,book,kind,z,u,absolute) for z in c.PARTS for u in c.PARTS]
families['SOURCE_OFFSET']=[c.fit(train,book,'SOURCE',z,[0]*4) for z in c.PARTS]
families['CONTEXT_OFFSET']=[c.fit(train,book,'CONTEXT',[0]*4,u) for u in c.PARTS]
families['GLOBAL_OFFSET']=[c.fit(train,book,'GLOBAL',[0]*4,[0]*4)]
absolute=c.best(families['ABSOLUTE_ROLE_JOINT'])
families['FROZEN_ABS_ROLE_OFFSET']=[c.fit(train,book,'JOINT',absolute['z'],absolute['u'])]
assert sum(map(len,families.values()))==210
models={name:c.best(rows) for name,rows in families.items()}
c.save('FIT_RECORDS.json',families)
runtime_checks=[]
for name,m in models.items():
    for source in book['sources']:
        runtime_checks.append({'model':name,'zero':False,'source':source['key'],'context':'UNKNOWN',
                               'probability':c.probability(book,m,source['key'],'UNKNOWN')})
    for context in book['contexts']:
        runtime_checks.append({'model':name,'zero':False,'source':'UNKNOWN','context':context['key'],
                               'probability':c.probability(book,m,'UNKNOWN',context['key'])})
    runtime_checks.append({'model':name,'zero':False,'source':'UNKNOWN','context':'UNKNOWN',
                           'probability':c.probability(book,m,'UNKNOWN','UNKNOWN')})
    if not m['absolute']:
        zero=dict(m,coefficients=[0.]*len(m['coefficients']))
        for source in book['sources']:
            for context in book['contexts']:
                runtime_checks.append({'model':name,'zero':True,'source':source['key'],'context':context['key'],
                                       'probability':c.probability(book,zero,source['key'],context['key'])})
c.save('RUNTIME_CHECKS.json',runtime_checks)
c.save('MODEL.json',{'models':models,'address_book_sha256':c.sha(c.H/'ADDRESS_BOOK.json'),
                     'FIT_sha256':c.sha(c.H/'TRAIN.json'),'hidden_outputs_used_in_fit':False,
                     'natural_model':False,'unseen_input_role_router_learned':False})
c.save('MODEL_FREEZE.json',{'sha256':c.sha(c.H/'MODEL.json'),'FIT_RECORDS_sha256':c.sha(c.H/'FIT_RECORDS.json'),
                            'hidden_loaded_before_freeze':False})
# Only after freezing the predictor do we load the withheld outputs.
hidden=c.load(c.H/'HIDDEN.json')
names=['BASE','GLOBAL_OFFSET','SOURCE_OFFSET','CONTEXT_OFFSET','ADDITIVE_OFFSET','ABSOLUTE_ROLE_JOINT','FROZEN_ABS_ROLE_OFFSET','RELATIVE_ROLE_JOINT']
predictions=[]
for row in hidden:
    predictions.append({ 'source':row['source'],'context':row['context'],
        'output0_probability':[c.probability(book,models.get(name),row['source'],row['context']) for name in names] })
loss=[]
for i in range(len(names)):
    loss.append(sum(-r['output0']*c.np.log2(p['output0_probability'][i])-(r['n']-r['output0'])*c.np.log2(1-p['output0_probability'][i]) for r,p in zip(hidden,predictions)))
N=sum(r['n'] for r in hidden)
gains=[float(loss[i]-loss[7]) for i in range(7)]
passed=all(g>=.002*N for g in gains)
c.save('PREDICTIONS.json',{'models':names,'rows':predictions,'target_blind_probability_signature':True})
c.save('RESULT.json',{'status':'PRODUCTION_RESULT_AUDIT_PENDING','proposed_verdict':'PASS_RELATIVE_ROLE_LEARNING_IN_FIXED_PARENT_SYNTHETIC_SCOPE' if passed else 'NO_GAIN_IN_REGISTERED_SYNTHETIC_SCOPE',
                     'models':names,'hidden_loss_bits':list(map(float,loss)),'hidden_outputs':N,
                     'primary':7,'references':list(range(7)),'gain_vs_references_bits':gains,
                     'effect_gate':passed,'minimum_gain_bits_per_output':.002,
                     'FIT_cells':len(train),'hidden_cells':len(hidden),'fits':210,
                     'fixed_parent_provided':True,'unseen_words_tested':False,'natural_quality_scored':False,
                     'native_exclusive_quality_proven':False,'structure_predicates_used':False,
                     'seconds_internal':time.perf_counter()-tick})
c.verify()
print(c.json.dumps({'verdict':c.load(c.H/'RESULT.json')['proposed_verdict'],'hidden_loss_bits':dict(zip(names,loss)),
                   'primary_roles':{'source':models[names[7]]['z'],'context':models[names[7]]['u']},
                   'absolute_roles':{'source':absolute['z'],'context':absolute['u']},'fits':210,'seconds':time.perf_counter()-tick}))
