"""Prepared natural-development runner. New exact authorization is mandatory."""
import io_contract as io

def main():
    io.verify();io.claim_phase('run')  # Before predictor imports, corpus or learning.
    import time
    import gc
    import math
    import adapter
    import provenance
    import families
    import additive
    import dense_checks
    from core import walk
    from phase_guard import Guard
    from features import GlyphBits
    start=time.perf_counter();guard=Guard(io)
    c,book,permutation=adapter.inherited();np=c.np
    count_evals=0;head_fits=0

    # PROP: only registered PROP text/target rows are formed.
    guard.open('PROP');guard.permit_documents('PROP')
    docs=adapter.documents(c,adapter.PROP);rows=adapter.raw(c,docs,adapter.PROP)
    base=adapter.phase_base(c,rows,'PROP')
    prop_counts=provenance.fit(c,rows,base,'PROP',guard)
    count_files=provenance.save(c,prop_counts,io)
    prop,parent_sources=provenance.build(c,rows,base,prop_counts,'PROP',guard)
    assert sum(map(len,prop))==10668
    io.save('PROP_PARENT_SOURCES.json',parent_sources);io.save('PROP_ROWS.json',prop)
    proposals={};additive_records={};additive_complete={}
    for kind in families.KINDS:
        encoder=GlyphBits(book,kind,permutation)
        encoded=adapter.encode(prop,encoder)
        models=families.fit_count_families(encoded,encoder.payload_width)
        count_evals+=sum(x.get('candidate_evaluations',0) for x in models.values())
        assert count_evals<=families.MAX_COUNT_CANDIDATES
        for label,model in models.items():
            name=kind+'_'+label;proposals[name]=model;io.save('PROPOSAL_'+name+'.json',model)
        for index,descriptor in enumerate(families.additive_descriptors(models)):
            name=kind+'_ADDITIVE_'+str(index)
            credit=additive.credit(encoded,descriptor);head_fits+=credit['head_fits']
            model=additive.fit_head(encoded,descriptor);head_fits+=1;model['type']='ADDITIVE'
            complete=bool(credit['control_complete'] and model.get('optimizer_complete',False))
            additive_complete[name]=complete;additive_records[name]={'credit':credit,'complete':complete}
            proposals[name]=model
            io.save('PROPOSAL_'+name+'.json',model);io.save('CREDIT_'+name+'.json',additive_records[name])
            assert head_fits<=families.MAX_ADDITIVE_FITS
    io.save('PROPOSALS.json',proposals);io.save('ADDITIVE_CONTROL_COMPLETENESS.json',additive_complete)
    io.save('PROP_BUDGET.json',{'count_candidate_evaluations':count_evals,'head_fits':head_fits})
    guard.freeze('PROPOSAL',count_files+['PROP_PARENT_SOURCES.json','PROP_ROWS.json','PROPOSALS.json',
        'ADDITIVE_CONTROL_COMPLETENESS.json','PROP_BUDGET.json']+
        ['CREDIT_'+name+'.json' for name in additive_records])
    proposals=io.load(io.H/'PROPOSALS.json')
    del docs,rows,base,encoded;gc.collect()

    # CONF: use sealed PROP counts and PROP-only lexical parent.
    guard.open('CONF');guard.permit_documents('CONF')
    docs=adapter.documents(c,adapter.CONF);rows=adapter.raw(c,docs,adapter.CONF)
    base=adapter.phase_base(c,rows,'CONF')
    conf,parent_sources=provenance.build(c,rows,base,prop_counts,'CONF',guard)
    assert sum(map(len,conf))==10026
    io.save('CONF_ROWS.json',conf);io.save('CONF_PARENT_SOURCES.json',parent_sources)
    decisions={};conf_scores={}
    for kind in families.KINDS:
        encoded=adapter.encode(conf,GlyphBits(book,kind,permutation))
        primary=proposals[kind+'_ORDERED_COMPOSE'];baseline=proposals[kind+'_VALID_CONST']
        decisions[kind]=families.confirmation(primary,encoded,baseline)
        for name,model in proposals.items():
            if name.startswith(kind+'_'):conf_scores[name]=families.score(model,encoded)
    io.save('CONFIRMATION.json',decisions);io.save('CONF_SCORES.json',conf_scores)
    guard.freeze('CONFIRMATION',['CONF_ROWS.json','CONF_PARENT_SOURCES.json','CONFIRMATION.json','CONF_SCORES.json'])
    decisions=io.load(io.H/'CONFIRMATION.json')
    del prop,conf,prop_counts,docs,rows,base,encoded;gc.collect()

    # A: only emission counts/heads are refitted; bit descriptors never change.
    guard.open('A');guard.permit_documents('A')
    docs=adapter.documents(c,adapter.PROP+adapter.CONF);rows=adapter.raw(c,docs,adapter.PROP+adapter.CONF)
    base=adapter.phase_base(c,rows,'A')
    a_counts=provenance.fit(c,rows,base,'A',guard)
    a_files=provenance.save(c,a_counts,io)
    a_rows,parent_sources=provenance.build(c,rows,base,a_counts,'A',guard)
    assert sum(map(len,a_rows))==20694
    io.save('A_ROWS.json',a_rows);io.save('A_PARENT_SOURCES.json',parent_sources)
    models={}
    for kind in families.KINDS:
        encoded=adapter.encode(a_rows,GlyphBits(book,kind,permutation))
        for name,proposal in proposals.items():
            if not name.startswith(kind+'_'):continue
            if name==kind+'_ORDERED_COMPOSE' and not decisions[kind]['accepted']:
                model={'type':'ROOT','rejected_descriptor':proposal['descriptor']}
            elif proposal['type']=='ADDITIVE':
                model=additive.fit_head(encoded,proposal['descriptor']);head_fits+=1;model['type']='ADDITIVE'
                additive_complete[name]=bool(additive_complete[name] and model.get('optimizer_complete',False))
            else:model=families.refit_counts(proposal,encoded)
            models[name]=dict(model,kind=kind)
    assert head_fits<=families.MAX_ADDITIVE_FITS
    io.save('MODELS.json',models);io.save('ADDITIVE_FINAL_COMPLETENESS.json',additive_complete)
    io.save('FINAL_BUDGET.json',{'count_candidate_evaluations':count_evals,'head_fits':head_fits})
    guard.freeze('MODEL',a_files+['A_ROWS.json','A_PARENT_SOURCES.json','MODELS.json',
        'ADDITIVE_FINAL_COMPLETENESS.json','FINAL_BUDGET.json'])
    models=io.load(io.H/'MODELS.json')
    del proposals,a_rows,docs,rows,base,encoded;gc.collect()

    # B: this is previously exposed development data, never an unseen final test.
    guard.open('B');guard.permit_documents('B')
    docs=adapter.documents(c,sorted(c.chain.B));rows=adapter.raw(c,docs,c.chain.B)
    base=adapter.phase_base(c,rows,'B')
    b_rows,parent_sources=provenance.build(c,rows,base,a_counts,'B',guard)
    assert sum(map(len,b_rows))==24040
    io.save('B_ROWS.json',b_rows);io.save('B_PARENT_SOURCES.json',parent_sources)
    names=list(models);matrix=[];scores={};states={}
    for kind in families.KINDS:
        encoded=adapter.encode(b_rows,GlyphBits(book,kind,permutation))
        for name in names:
            if models[name]['kind']==kind:
                outcome=families.score(models[name],encoded);scores[name]=outcome
                states[name]=([None]*len(rows) if models[name]['type']=='ROOT' else
                    [q for doc in walk(encoded,models[name]['descriptor']) for q in doc])
    matrix=np.column_stack([scores[name]['probability'] for name in names])
    io.save_npz('PREDICTIONS.npz',probability=matrix,rows=adapter.metadata(c,rows))
    state_matrix=np.asarray([[-1 if q is None else q for q in states[name]] for name in names],dtype=np.int8).T
    io.save_npz('B_STATES.npz',state=state_matrix)
    dense_checks.build(c,rows,a_counts,models,state_matrix,names,io,guard)
    with np.load(io.ROOT/'_glim_joint_role_stage_b135_20261007'/'PREDICTIONS.npz') as z:
        assert np.array_equal(adapter.metadata(c,rows),z['rows']);old=z['probability'].copy()
    root=np.asarray([r['fixed_probability'] for doc in b_rows for r in doc])
    assert np.max(np.abs(np.log2(root/old[:,53])))<1e-12,'FROZEN_ROOT_REPRODUCTION'
    losses=-np.log2(matrix);oldloss=-np.log2(old)
    primary=names.index('TRUE_ORDERED_COMPOSE');refs=[i for i in range(len(names)) if i!=primary]
    best_reference=min(float(oldloss.sum(0).min()),float(losses[:,refs].sum(0).min()))
    gain_bpc=(best_reference-float(losses[:,primary].sum()))/len(rows)
    complete=all(additive_complete.values())
    preliminary=bool(complete and decisions['TRUE']['accepted'] and gain_bpc>=.002)
    # No confidence/structure/raw-audit shortcut to a quality PASS.
    report={'status':'COMPUTED_DEVELOPMENT_SCORES_PENDING_INDEPENDENT_AUDIT',
        'names':names,'bpc':(losses.sum(0)/len(rows)).tolist(),'best_old_bpc':float(oldloss.sum(0).min()/len(rows)),
        'gain_vs_all_frozen_references_bpc':gain_bpc,'preliminary_quality_threshold':preliminary,
        'additive_controls_complete':complete,'interaction_claim_allowed':False,
        'quality_gate':False,'structure_gate':False,'audit_required':True,
        'count_candidate_evaluations':count_evals,'head_fits':head_fits,
        'seconds_run_internal':time.perf_counter()-start,
        'independent_final_test':False,'new_word_group_evidence':False,
        'whole_LM_cost_advantage':False,'whole_goal_achieved':False}
    if not complete:report['incomplete_control_blocks_positive_interaction_verdict']=True
    io.save('RESULT_PENDING_AUDIT.json',report)
    guard.finish();io.verify()
    print('COMPUTED_DEVELOPMENT_SCORES_PENDING_INDEPENDENT_AUDIT')

if __name__=='__main__':main()
