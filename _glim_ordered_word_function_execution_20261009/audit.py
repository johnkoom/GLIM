"""Prepared independent selected-model/raw-parent replay; no predictor imports."""
import io_contract as io

def main():
    io.verify();io.claim_phase('audit')
    import math
    import json
    import time
    import hashlib
    import numpy as np
    import scalar_oracle as oracle
    start=time.perf_counter()
    for freeze in ('PROPOSAL_FREEZE.json','CONFIRMATION_FREEZE.json','MODEL_FREEZE.json'):
        io.verify_freeze(freeze)
    book=io.load(io.ROOT/'_glim_conditional_fields_b114_20261006'/'CODEC.json')
    permutation=io.load(io.ROOT/'_glim_witness_conditions_b119_20261007'/'PERMUTATION.json')
    assert sorted(permutation)==list(range(11172))
    for z in range(11172):
        expected=(book['cho_values'][z//588]*2**37+book['jung_values'][z//28%21]*2**23+book['jong_values'][z%28])
        assert expected==book['native58'][z]
        assert book['legal_fields'][z]==[z//588,z//28%21,z%28]
    proposals=io.load(io.H/'PROPOSALS.json');models=io.load(io.H/'MODELS.json')
    decisions=io.load(io.H/'CONFIRMATION.json');pending=io.load(io.H/'RESULT_PENDING_AUDIT.json')
    phases={phase:io.load(io.H/(phase+'_ROWS.json')) for phase in ('PROP','CONF','A','B')}
    ids={phase:[doc[0]['doc'] for doc in documents] for phase,documents in phases.items()}
    assert ids['PROP']==[0,9,13,24,28,32]
    assert ids['CONF']==[38,49,53,69,80,84,88]
    assert ids['A']==sorted(ids['PROP']+ids['CONF'])
    assert ids['B']==[2,11,22,26,30,34,47,51,55,78,82,86,90]
    with np.load(io.ROOT/'_glim_natural_transport_b71_20261003'/'TRAIN_ROWS.npz') as z:
        original_doc=z['doc'];original_y=z['y']
        for phase,documents in phases.items():
            for document in documents:
                doc=document[0]['doc'];expected=list(map(int,original_y[original_doc==doc]))
                assert [r['y'] for r in document]==expected
                assert expected[-1]==oracle.EOS and expected.count(oracle.EOS)==1
    counts={phase:oracle.inherited_counts(phases[phase]) for phase in ('PROP','A')}
    for phase,(pool,source,words) in counts.items():
        manifest=io.load(io.H/(phase+'_COUNT_PROVENANCE.json'))
        assert manifest['train_doc_ids']==ids[phase]
        assert manifest['artifact_sha256']==io.sha(io.H/(phase+'_INHERITED_COUNTS.npz'))
        with np.load(io.H/(phase+'_INHERITED_COUNTS.npz')) as z:
            assert z['pool'].tolist()==[[doc.get(y,0) for y in range(11172)] for doc in pool]
            assert z['source'].tolist()==source and z['words'].tolist()==words
            for name in ('pool','source','words'):
                array=z[name]
                header=json.dumps({'shape':list(array.shape),'dtype':str(array.dtype)},sort_keys=True).encode('ascii')
                assert hashlib.sha256(header+b'\0'+array.tobytes(order='C')).hexdigest()==manifest['arrays'][name]['sha256']
    raw_rows=0;worst_root=0.;worst_prior=0.;states_by_phase={};views_by_phase={}
    for phase,documents in phases.items():
        sources=io.load(io.H/(phase+'_PARENT_SOURCES.json'))
        train='PROP' if phase in ('PROP','CONF') else 'A'
        states_by_phase[phase]=[];views_by_phase[phase]=[]
        shared=None
        if phase!='PROP':shared=oracle.project_parent(io.load(sources[0]['path']))
        for d,document in enumerate(documents):
            record=sources[d] if phase=='PROP' else sources[0]
            assert io.sha(record['path'])==record['sha256']
            expected=(io.ROOT/'_glim_parent_excluded_credit_b128_20261007'/('PARENT_EXCLUDE_'+str(ids[phase][d])+'.json')
                if phase=='PROP' else io.ROOT/'_glim_witness_conditions_b119_20261007'/'PROPOSE_PARENT.json'
                if phase=='CONF' else io.ROOT/'_glim_conditional_fields_b114_20261006'/'PARENT.json')
            assert str(expected)==record['path']
            projected=oracle.project_parent(io.load(record['path'])) if phase=='PROP' else shared
            view=oracle.count_view(counts[train],d if phase=='PROP' else None)
            context=[]
            for row,state,recent,active,eligible in oracle.records(document):
                assert (row['c']>=0)==bool(eligible)
                base,vector=oracle.prior(projected,state,row['y'],book)
                root,tail=oracle.root_read(row,state,recent,active,eligible,base,view)
                worst_root=max(worst_root,abs(math.log2(root/row['fixed_probability'])))
                assert worst_root<1e-11,'INDEPENDENT_INHERITED_ROOT_MISMATCH'
                if eligible:
                    assert row['c']==(row['y']-44032)//588
                    assert abs(row['tail']-tail)<1e-12
                    assert abs(row['lexical_probability']-base[0])<1e-12
                    assert abs(row['han_mass']-base[1])<1e-12
                    worst_prior=max(worst_prior,max(abs(a-b) for a,b in zip(vector,row['prior_c_vector'])))
                    assert abs(row['prior_c']-vector[row['c']])<1e-12 and worst_prior<1e-12
                context.append((state,recent,active,eligible));raw_rows+=1
            states_by_phase[phase].append(context);views_by_phase[phase].append(view)
        del projected,shared
    # Selected count credit only; intermediate flat candidates are not rescored.
    for name,model in proposals.items():
        kind=name.split('_')[0]
        if model['type']=='COUNT':
            values,bits,visits,total,bydoc,_=oracle.replay(model,phases['PROP'],kind,book,permutation,True)
            assert total==model['counts'] and bydoc==model['counts_by_document']
            assert abs(math.fsum(bits)-model['credit_loss'])<1e-7
        else:
            credit=io.load(io.H/('CREDIT_'+name+'.json'))['credit']
            groups,_=oracle.classes(phases['PROP'],model['descriptor'],kind,book,permutation)
            hist,bydoc=oracle.grouped(phases['PROP'],groups,16)
            global_c=[sum(group[c] for group in hist) for c in range(19)]
            assert global_c==model['counts']
            for d,fold in enumerate(credit['fold_models']):
                expected=[global_c[c]-sum(group[c] for group in bydoc[d]) for c in range(19)]
                assert fold['counts']==expected
                value=math.fsum(-math.log2(oracle.read(r,q,dict(fold,type='ADDITIVE'))) for r,q in zip(phases['PROP'][d],groups[d]))
                assert abs(value-credit['doc_bits'][d])<1e-7
            assert abs(math.fsum(credit['doc_bits'])-credit['loss_bits'])<1e-7
    conf_archive=io.load(io.H/'CONF_SCORES.json')
    for name,model in proposals.items():
        values,bits,_,_,_,_=oracle.replay(model,phases['CONF'],name.split('_')[0],book,permutation)
        assert max(abs(math.log2(a/b)) for a,b in zip(values,conf_archive[name]['probability']))<1e-11
        assert max(abs(a-b) for a,b in zip(bits,conf_archive[name]['doc_bits']))<1e-7
    for kind in ('TRUE','JAMO','SHUFFLE'):
        primary=proposals[kind+'_ORDERED_COMPOSE'];baseline=conf_archive[kind+'_VALID_CONST']
        scores=conf_archive[kind+'_ORDERED_COMPOSE'];root=[math.fsum(-math.log2(r['fixed_probability']) for r in doc) for doc in phases['CONF']]
        gains=[min(a,b)-p for a,b,p in zip(baseline['doc_bits'],root,scores['doc_bits'])]
        desc=primary['descriptor'];description=(0 if desc['projection']=='VALID_CONST' else
            2*math.ceil(math.log2(desc['payload_width']))+3+3+2*oracle.SIZES[desc['projection']])
        penalty=description+math.log2(primary['candidate_evaluations']+1)
        accepted=bool(primary.get('adopted',False) and math.fsum(gains)/10026>=.002
            and math.fsum(gains)>penalty and sum(x>1e-8 for x in gains)>=4)
        assert accepted==decisions[kind]['accepted']
        assert abs(math.fsum(gains)-decisions[kind]['gain_bits'])<1e-7
    names=pending['names'];docbits=[];worst=0.;diagnostics={}
    with np.load(io.H/'PREDICTIONS.npz') as z:pred=z['probability'];metadata=z['rows']
    expected_metadata=np.asarray([[r['doc'],r['position'],r['y'],len(recent)==2,not state[2]]
        for document in phases['B'] for r,state,recent,active,eligible in oracle.records(document)])
    assert np.array_equal(metadata,expected_metadata),'INDEPENDENT_RAW_METADATA_MISMATCH'
    with np.load(io.H/'B_STATES.npz') as z:saved_states=z['state']
    replay_states={}
    for column,name in enumerate(names):
        model=models[name];kind=model['kind']
        if model['type']!='ROOT':
            _,_,_,total,bydoc,_=oracle.replay(model,phases['A'],kind,book,permutation)
            if model['type']=='COUNT':assert total==model['counts'] and bydoc==model['counts_by_document']
            else:
                # ADDITIVE counts are global over strict valid histories.
                q,_=oracle.classes(phases['A'],model['descriptor'],kind,book,permutation)
                totals,_=oracle.grouped(phases['A'],q,16)
                assert [sum(group[c] for group in totals) for c in range(19)]==model['counts']
        values,bits,visits,_,_,diagnostic=oracle.replay(model,phases['B'],kind,book,permutation)
        q=[-1 if value is None else value for doc in visits for value in doc]
        assert np.array_equal(np.asarray(q,dtype=np.int8),saved_states[:,column])
        replay_states[name]=q;diagnostics[name]=diagnostic
        worst=max(worst,max(abs(math.log2(a/b)) for a,b in zip(values,pred[:,column])))
        assert worst<1e-11;docbits.append(bits)
    # Full Han alphabet plus four unchanged non-Han/EOS queries at two contexts.
    projected=oracle.project_parent(io.load(io.ROOT/'_glim_conditional_fields_b114_20261006'/'PARENT.json'))
    with np.load(io.H/'DENSE_CHECKS.npz') as dense:
        for k,(raw_index,doc,position) in enumerate(dense['contexts']):
            d=ids['B'].index(int(doc));original=phases['B'][d][int(position)]
            state,recent,active,eligible=states_by_phase['B'][d][int(position)];view=views_by_phase['B'][d]
            assert int(raw_index)==sum(len(document) for document in phases['B'][:d])+int(position)
            assert not state[2] and len(recent)==2 and len(state[3])==2
            assert all(state[3]) and all(oracle.HAN(ord(ch)) for word in state[3] for ch in word)
            rows=[]
            for j,y in enumerate(dense['symbols']):
                query={'y':int(y),'c':(int(y)-44032)//588 if oracle.HAN(int(y)) else -1}
                base,vector=oracle.prior(projected,state,int(y),book)
                fixed,tail=oracle.root_read(query,state,recent,oracle.HAN(int(y)) and len(recent)==2,
                    oracle.HAN(int(y)),base,view)
                assert max(abs(a-b) for a,b in zip(base,dense['base'][k,j]))<1e-12
                query.update(fixed_probability=fixed)
                if query['c']>=0:query.update(lexical_probability=base[0],han_mass=base[1],prior_c=vector[query['c']],prior_c_vector=vector,tail=tail)
                assert abs(fixed-dense['fixed'][k,j])<1e-12;rows.append(query)
            for column,name in enumerate(names):
                value=int(saved_states[int(raw_index),column]);q=None if value<0 else value
                assert models[name]['type']=='ROOT' or q is not None,'DENSE_MODEL_STATE_INACTIVE'
                values=[oracle.read(row,q,models[name]) for row in rows]
                assert max(abs(math.log2(a/b)) for a,b in zip(values,dense['probability'][k,column]))<1e-11
                assert abs(math.fsum(values[:11172])-float(dense['base'][k,0,1]))<1e-9
                assert max(abs(values[j]-float(dense['base'][k,j,0])) for j in range(11172,len(rows)))<1e-12
    del projected
    # Does the selected ordered grouping collapse to a simpler partition?
    for kind in ('TRUE','JAMO','SHUFFLE'):
        name=kind+'_ORDERED_COMPOSE';descriptor=proposals[name]['descriptor']
        groups,diagnostic=oracle.classes(phases['B'],descriptor,kind,book,permutation)
        alternatives={}
        for summary in ('LAST','OR','XOR','LENGTH_PARITY'):
            other,_=oracle.classes(phases['B'],dict(descriptor,summary=summary),kind,book,permutation)
            table=[[0]*4 for _ in range(4)]
            for document,left,right in zip(phases['B'],groups,other):
                for row,a,b in zip(document,left,right):
                    if row['c']>=0 and a is not None and b is not None:table[a][b]+=1
            same=all(sum(n>0 for n in line)<=1 for line in table) and all(sum(table[a][b]>0 for a in range(4))<=1 for b in range(4))
            alternatives[summary]={'contingency':table,'partition_equivalent_up_to_renaming':same}
        diagnostic['simpler_partitions']=alternatives;diagnostics[name]=diagnostic
    docbits=np.asarray(docbits).T
    with np.load(io.ROOT/'_glim_joint_role_stage_b135_20261007'/'PREDICTIONS.npz') as z:
        assert np.array_equal(metadata,z['rows']);oldloss=-np.log2(z['probability'])
    old_doc=np.asarray([oldloss[metadata[:,0]==d].sum(0) for d in ids['B']])
    primary=names.index('TRUE_ORDERED_COMPOSE');refs=[i for i in range(len(names)) if i!=primary]
    reference=np.column_stack([old_doc,docbits[:,refs]])
    draw=np.random.default_rng(202610091).integers(0,13,(2000,13))
    delta=reference[draw].sum(1).min(1)-docbits[draw,primary].sum(1)
    ci=np.quantile(delta,[.025,.975]).tolist()
    gain=(float(reference.sum(0).min())-float(docbits[:,primary].sum()))/24040
    completeness=io.load(io.H/'ADDITIVE_FINAL_COMPLETENESS.json');complete=bool(completeness and all(completeness.values()))
    quality=bool(complete and decisions['TRUE']['accepted'] and gain>=.002 and ci[0]>0)
    role_refs=[names.index(kind+'_ORDERED_COMPOSE') for kind in ('JAMO','SHUFFLE')]
    role_delta=docbits[draw][:,:,role_refs].sum(1).min(1)-docbits[draw,primary].sum(1)
    role_ci=np.quantile(role_delta,[.025,.975]).tolist()
    structure=bool(quality and min((docbits[:,i].sum()-docbits[:,primary].sum())/24040 for i in role_refs)>=.002 and role_ci[0]>0)
    native_diag=diagnostics['TRUE_ORDERED_COMPOSE']
    distinguishable=not any(v['partition_equivalent_up_to_renaming'] for v in native_diag['simpler_partitions'].values())
    interaction=bool(quality and complete and native_diag['nonconstant_source_eligible_rows']>0 and distinguishable)
    verdict=('INCONCLUSIVE_INCOMPLETE_ADDITIVE_CONTROL' if not complete else
        'LIMITED_ORDERED_FUNCTION_DEVELOPMENT_SIGNAL' if quality else 'NO_GAIN_IN_ORDERED_WORD_FUNCTION_DEVELOPMENT_SCOPE')
    for freeze in ('PROPOSAL_FREEZE.json','CONFIRMATION_FREEZE.json','MODEL_FREEZE.json'):io.verify_freeze(freeze)
    io.verify()
    io.save('AUDIT.json',{'verdict':'PASS_INDEPENDENT_SELECTED_MODEL_AND_PARENT_REPLAY',
        'raw_rows_checked':raw_rows,'max_log2_output_error':worst,'max_log2_ROOT_error':worst_root,
        'max_C_prior_error':worst_prior,'codec_glyphs':11172,'dense_contexts':2,
        'natural_parent_independently_refit':False,'optimizer_repeated':False,
        'intermediate_candidates_independently_rescored':False,'seconds_internal':time.perf_counter()-start})
    io.save('COLLAPSE_DIAGNOSTIC.json',diagnostics)
    io.save('DECISION_RESULT.json',{'verdict':verdict,'execution':'COMPLETED_PENDING_WATCHDOG_FINAL_LIMIT_CHECK',
        'quality_gate':quality,'structure_gate':structure,'same_descriptor_interaction_signal':interaction,
        'interaction_scope':'At most three frozen ADDITIVE descriptors per representation; not exhaustive family victory',
        'gain_vs_all_frozen_refs_bpc':gain,'strongest_document_ci_bits':ci,'representation_ci_bits':role_ci,
        'controls_complete':complete,'new_word_group_final_evidence':False,'independent_final_test':False,
        'whole_LM_cost_advantage':False,'whole_goal_achieved':False,
        'stage_status':{'1':'100% (4/4)','2':'83% (5/6)','3':'0% waiting','4':'0% waiting','5':'0% waiting','6':'0% waiting'},
        'automatic_retry':False,'next_natural_run_authorized':False})
    print('PASS_INDEPENDENT_SELECTED_MODEL_AND_PARENT_REPLAY')

if __name__=='__main__':main()
