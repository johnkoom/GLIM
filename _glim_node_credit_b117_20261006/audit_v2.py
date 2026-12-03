"""Full raw-count, pre-observation probability and Bayesian evidence audit."""
import core as c
import reference as u
import json,math
from collections import Counter
import numpy as np
c.verify()
for entry in c.load(c.H/'AUDIT_REPAIR_LOCK.json')['files']:assert c.sha(entry['path'])==entry['sha256']
models,native,perm,codec=c.frozen();docs=c.chain.documents()
assert c.NAMES==u.NAMES and c.REFS==[0,1,2,3,4,6,7,8]
raw,projected,shared,tables=u.reconstruct(docs,c.chain.A,codec,perm)
saved_parent=c.load(c.P/'PARENT.json');inverse={v:0xac00+i for i,v in enumerate(codec['native58'])}
def textword(w):return ''.join(chr(inverse[v] if tag=='G' else v) for tag,v in w)
for name,rows in saved_parent.items():
    assert len(rows)==len(raw[name])
    for k,hist,N in rows:
        rk=textword(k) if name=='u' else tuple(textword(v) for v in k) if name=='RECENT' else tuple(k)
        assert Counter(dict(hist))==raw[name][rk] and N==sum(raw[name][rk].values())
saved_model=c.load(c.P/'MODEL.json')
for name,groups in shared.items():
    expected=[[k,[[y,n] for y,n in sorted(hist.items())]] for k,hist in sorted(groups.items())]
    assert expected==saved_model[name]
assert {codec['jong_values'][k]:v for k,v in shared['JAMO'].items()}==dict(shared['TRUE'])
assert perm==np.random.default_rng(11401).permutation(11172).tolist()
for i,code in enumerate(codec['native58']):
    assert tuple(codec['legal_fields'][i])==u.fields(0xac00+i)
    assert c.chain.parent.enc.decode_syllable(format(code,'058b'))==chr(0xac00+i)
with np.load(c.H/'PREDICTIONS.npz') as z:observed=z['probability'].copy();meta=z['meta'].copy()
result=c.load(c.H/'RESULT.json');finals=c.load(c.H/'FINAL_CREDIT.json');snapshots=c.load(c.H/'DENSE_SNAPSHOTS.json')
before=c.load(c.H/'BEFORE_SCORE.json')
assert before=={'base_fit_calls':0,'fit_doc_ids':sorted(c.chain.A),'development_doc_ids':sorted(c.chain.B),
    'experts_freeze':c.load(c.P/'MODEL_FREEZE.json'),'credit_initial':.5,'reset_credit_each_doc':True,'independent_final_test':False}
expected=[];expected_meta=[];dense_index=0;events=0;book_error=0.;evidence_error=0.;regret_excess=0.;diag={};reconstructed_snapshots=[];alias_rows=0
for d in sorted(c.chain.B):
    state=(u.START,u.START,'',());books={n:{} for n in ['JOINT_TRUE']+u.NAMES[4:]}
    for pos,y in enumerate(docs[d]):
        if d==min(c.chain.B) and dense_index<2 and pos>=[32,128][dense_index] and u.active(state) and u.han(y):
            snap=snapshots[dense_index];dense_index+=1
            assert (snap['doc'],snap['pos'])==(d,pos)
            ns=(state[0],state[1],list(state[2]),list(state[3]));assert list(ns)==snap['state']
            actual=c.restore_books(snap['books']);final_actual=c.restore_books(finals[str(d)])
            for name,book in books.items():
                assert set(book)==set(actual[name])
                for k,row in book.items():
                    assert actual[name][k]==final_actual[name][k]
                    alias_rows+=1
            reconstructed_snapshots.append({'doc':d,'pos':pos,'state':snap['state'],
                'books':{name:[[list(k),list(v)] for k,v in sorted(book.items())] for name,book in books.items()}})
        p,ticket=u.predict(tables,projected,state,y,codec,perm,books)
        expected.append(p);expected_meta.append([d,pos,y]);events+=bool(ticket)
        u.observe(books,ticket);state=u.advance(state,y)
    actual=c.restore_books(finals[str(d)])
    doc_diag={}
    for name,book in books.items():
        assert set(book)==set(actual[name]);mixture=best=0.;seen=0
        for k,row in book.items():
            assert row[3]==actual[name][k][3]
            book_error=max(book_error,float(np.max(np.abs(np.array(row[:3])-actual[name][k][:3]))))
            lr,ls,loss,count=row
            exact=1-float(np.logaddexp(lr,ls))/math.log(2)
            evidence_error=max(evidence_error,abs(loss-exact))
            oracle=-max(lr,ls)/math.log(2);regret_excess=max(regret_excess,loss-oracle-1)
            mixture+=loss;best+=oracle;seen+=count
        doc_diag[name]={'visited_nodes':len(book),'path_updates':seen,'mixture_conditional_bits':mixture,
            'oracle_best_per_node_bits':best,'regret_bits':mixture-best,'bound_bits':len(book),
            'loss_kind':'full_active_Han_glyph_including_Han_mass' if name=='JOINT_TRUE' else 'conditional_C_V_T_only',
            'serialized_credit_bytes':len(json.dumps(finals[str(d)][name],ensure_ascii=False,separators=(',',':')).encode('utf-8'))}
    diag[str(d)]=doc_diag
assert dense_index==2 and book_error<2e-9 and evidence_error<2e-9 and regret_excess<2e-9
expected=np.array(expected);expected_meta=np.array(expected_meta,dtype=np.int64)
assert np.array_equal(meta,expected_meta) and expected.shape==observed.shape==(24040,10)
error=float(np.max(np.abs(np.log(expected)-np.log(observed))));assert error<2e-10,error
assert np.all(expected>0) and np.max(np.abs(expected[:,5]-expected[:,9]))<2e-13
bits=-np.log2(expected);totals=bits.sum(axis=0);db=np.array([bits[meta[:,0]==d].sum(axis=0) for d in sorted(c.chain.B)])
assert np.max(np.abs(totals-result['bits']))<2e-7 and np.max(np.abs(totals/24040-result['bpc']))<2e-11
for d,row in zip(sorted(c.chain.B),db):assert np.max(np.abs(row-result['doc_bits'][str(d)]))<2e-7
rng=np.random.default_rng(11702);boot=db[rng.integers(0,13,size=(2000,13))].sum(axis=1)
ci=np.quantile(boot[:,[0,1,2,3,4,6,7,8]].min(axis=1)-boot[:,5],[.025,.975]);gains=(totals[[0,1,2,3,4,6,7,8]]-totals[5])/24040
gate=bool(np.all(gains>=.002) and ci[0]>0)
assert np.max(np.abs(ci-result['strongest_doc_ci']))<2e-7 and np.max(np.abs(gains-result['node_true_vs_reference_bpc']))<2e-11
assert result['quality_gate']==gate and result['status']==('LIMITED_NODE_CREDIT_DEVELOPMENT_GAIN' if gate else 'NO_GAIN_IN_NODE_CREDIT_SCOPE')
assert result['models']==u.NAMES and result['symbols']==24040 and result['reference_indices']==[0,1,2,3,4,6,7,8]
assert result['fit_doc_ids']==sorted(c.chain.A) and result['development_doc_ids']==sorted(c.chain.B)
assert result['base_fit_calls']==result['new_public_documents_read']==0 and not result['independent_final_test']
assert result['active_han_credit_events']==events
dense_error=0.;mass_error=0.;reads=0
for snap in reconstructed_snapshots:
    state=(snap['state'][0],snap['state'][1],''.join(snap['state'][2]),tuple(snap['state'][3]))
    native_state=(state[0],state[1],tuple(state[2]),state[3]);books=c.restore_books(snap['books'])
    frozen=json.dumps(c.dump_books(books),sort_keys=True);h=u.prior(projected,state,0xac00)[1];sums=np.zeros(10)
    for y in range(0xac00,0xd7a4):
        p,_=u.predict(tables,projected,state,y,codec,perm,books)
        pp,_=c.predict(models,native,native_state,y,perm,books)
        assert min(p)>0;dense_error=max(dense_error,max(abs(a-b) for a,b in zip(p,pp)));sums+=pp;reads+=1
    mass_error=max(mass_error,float(np.max(np.abs(sums-h))))
    assert json.dumps(c.dump_books(books),sort_keys=True)==frozen
    for y in [32,10,65,u.EOS]:
        p,ticket=c.predict(models,native,native_state,y,perm,books)
        assert p==[u.prior(projected,state,y)[0]]*10 and not ticket
    # Empty context fallback, with separate forced C/CV fixtures below.
    for y in [0xac00,0xac1c,0xd7a3]:
        base=u.prior(projected,state,y);rr,ss=c.parts(None,y,base)
        assert rr==ss and abs(base[1]*math.prod(ss)-base[0])<2e-15
assert dense_error<2e-12 and mass_error<2e-11
fixture=c.chain.compile_hist({0xac00+588+28:10})
for y,stages in [(0xac00,[1,2]),(0xac00+588,[2])]:
    base=(.001,.8,.2,.05);rr,ss=c.parts(fixture,y,base)
    for stage in stages:assert ss[stage]==rr[stage]
assert alias_rows==649
c.save('RECONSTRUCTED_DENSE_SNAPSHOTS.json',reconstructed_snapshots)
c.save('EVIDENCE_DIAG.json',{'scope':'Registered evidence identity diagnostic, not independent quality or an achievable oracle model',
    'documents':diag,'max_node_evidence_bits_error':evidence_error,'max_regret_bound_excess_bits':regret_excess})
c.verify();c.frozen()
c.save('AUDIT.json',{'status':'PASS_CAUSAL_NODE_CREDIT_DEVELOPMENT_SCOPE','symbols':24040,
    'all_A_parent_and_shared_counts_reconstructed':True,'canonical_11172_roundtrip_checked':True,
    'max_observed_logprob_error':error,'max_final_credit_error':book_error,'max_node_evidence_bits_error':evidence_error,
    'max_regret_bound_excess_bits':regret_excess,'dense_snapshots':2,'dense_glyphs':reads,
    'max_dense_probability_error':dense_error,'max_Han_mass_error':mass_error,'read_does_not_mutate_credit':True,
    'nonHan_EOS_unchanged':True,'JAMO_equivalent':True,'all_scores_bootstrap_gate_status_checked':True,
    'independent_final_test':False,'GLIM_owned_quality':False,'audit_program':'audit_v2.py',
    'original_snapshot_alias_rows_verified':alias_rows,'snapshots_reconstructed_from_causal_Unicode_replay':True,
    'forced_missing_C_and_missing_CV_fixtures_checked':True})
assert sum(p.stat().st_size for p in c.H.rglob('*') if p.is_file())<=64*1024**2
print(json.dumps({'audit':'PASS','log_error':error,'mass_error':mass_error,'node_identity_error':evidence_error}))
