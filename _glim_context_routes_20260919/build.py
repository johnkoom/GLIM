from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OLD=ROOT/'_glim_learned_bit_routes_20260918'
def sub(s,a,b):
    assert a in s,a
    return s.replace(a,b)
for name in ['prepare.py','watch.py','run.py','audit.py']:
    assert not (HERE/name).exists()
    s=(OLD/name).read_text(encoding='utf8')
    if name in ['prepare.py','audit.py']:s=s.replace('learned-routes-98501:','context-routes-98601:')
    if name=='prepare.py':
        s=sub(s,'    ids=set();paragraphs=set();prior={}',"    inputs.append(ROOT/'_glim_learned_bit_routes_20260918/TEST.jsonl')\n    ids=set();paragraphs=set();prior={}")
        s=sub(s,"    manifest={'status':", "    protected.extend([ROOT/'_glim_learned_bit_routes_20260918'/n for n in ['run.py','audit.py','WARM_STATE.json']])\n    manifest={'status':")
    if name in ['run.py','audit.py']:
        s=s.replace('ADAPT_TRUE','GLOBAL_TRUE').replace('ADAPT_SHUFFLE','GLOBAL_SHUFFLE').replace('LOCK_TRUE','LOCK_CONTEXT_TRUE')
    if name=='run.py':
        s=sub(s,'    def read(self,h,y):',"        self.context_scores={n:[[0.]*len(pairs) for _ in range(4)] for n in codes}\n    def read(self,h,y):")
        s=sub(s,'        for name,us in up.items():','        for name,us in up.items():\n            context=us[0][0]')
        s=sub(s,'                self.cs[name][j][b][y]+=1;', '                self.context_scores[name][context][j]+=math.log2(base/bank[name][j])\n                self.cs[name][j][b][y]+=1;')
        s=sub(s,"'scores':self.scores,'events':self.n0", "'scores':self.scores,'context_scores':self.context_scores,'events':self.n0")
        s=sub(s,"'LOCK_CONTEXT_TRUE','GLOBAL_SHUFFLE']", "'LOCK_CONTEXT_TRUE','GLOBAL_SHUFFLE','CONTEXT_TRUE','CONTEXT_SHUFFLE']")
        s=sub(s,"locked=best(state.scores['TRUE'])", "locked=[best(v) for v in state.context_scores['TRUE']]")
        s=sub(s,"dump('WARM_STATE.json',state.export());", "dump('WARM_STATE.json',state.export());\n        oldwarm=json.loads((ROOT/'_glim_learned_bit_routes_20260918/WARM_STATE.json').read_text(encoding='utf8'))\n        normalized=json.loads((HERE/'WARM_STATE.json').read_text(encoding='utf8'))\n        assert all(normalized[k]==v for k,v in oldwarm.items())\n        ")
        s=sub(s,"'score_before':{n:v[:] for n,v in state.scores.items()}", "'score_before':{n:v[:] for n,v in state.scores.items()},'context_choices':{n:[best(v) for v in vv] for n,vv in state.context_scores.items()},'context_score_before':{n:[v[:] for v in vv] for n,vv in state.context_scores.items()}")
        s=sub(s,"            ps={'BASE':", "            conditions={n:up[n][0][0] for n in up}\n            conditional=choices[-1]['context_choices']\n            ps={'BASE':")
        s=sub(s,"'LOCK_CONTEXT_TRUE':pick('TRUE',locked)", "'LOCK_CONTEXT_TRUE':pick('TRUE',locked[conditions['TRUE']]) if bank else base")
        s=sub(s,"'GLOBAL_SHUFFLE':pick('SHUFFLE',selected['SHUFFLE'])}", "'GLOBAL_SHUFFLE':pick('SHUFFLE',selected['SHUFFLE']),'CONTEXT_TRUE':pick('TRUE',conditional['TRUE'][conditions['TRUE']]) if bank else base,'CONTEXT_SHUFFLE':pick('SHUFFLE',conditional['SHUFFLE'][conditions['SHUFFLE']]) if bank else base}")
        s=sub(s,"gain={n:v-bpc['GLOBAL_TRUE'] for n,v in bpc.items() if n!='GLOBAL_TRUE'}", "gain={n:v-bpc['CONTEXT_TRUE'] for n,v in bpc.items() if n!='CONTEXT_TRUE'}")
        s=s.replace("['BASE','FIXED_TRUE','GLOBAL_SHUFFLE']", "['BASE','FIXED_TRUE','GLOBAL_TRUE','CONTEXT_SHUFFLE']")
        s=s.replace('LIMITED_LEARNED_ROUTE_SIGNAL','LIMITED_CONTEXT_ROUTE_SIGNAL').replace('gains_adapt_true','gains_context_true')
        s=sub(s,"'warm_pair':pairs[locked] if locked>=0 else None", "'warm_pairs':[pairs[j] if j>=0 else None for j in locked]")
        s=sub(s,"'final_choices':{n:best(v) for n,v in state.scores.items()}", "'final_choices':{n:best(v) for n,v in state.scores.items()},'final_context_choices':{n:[best(v) for v in vv] for n,vv in state.context_scores.items()}")
    if name=='audit.py':
        s=sub(s,'    def probabilities(self,h,y):',"        self.condition_loss={n:[[0.]*64 for _ in range(4)] for n in codes}\n    def probabilities(self,h,y):")
        s=sub(s,'        for name,ms in meta.items():', '        for name,ms in meta.items():\n            code=self.codes[name];condition=2*int(bool(code[h[0]]&(1<<10)))+int(bool(code[h[1]]&(1<<15)))')
        s=sub(s,'                self.groups[name][k][y]+=1;', '                self.condition_loss[name][condition][j]+=math.log2(base)-math.log2(banks[name][j])\n                self.groups[name][k][y]+=1;')
        s=sub(s,'        return err\ndef main():',"        for name,rows in self.condition_loss.items():\n            for b,vs in enumerate(rows):\n                for j,v in enumerate(vs):err=max(err,abs(v-state['context_scores'][name][b][j]))\n        return err\ndef main():")
        s=sub(s,"fixed=choose(ref.loss['TRUE'])", "fixed=[choose(v) for v in ref.condition_loss['TRUE']]")
        s=sub(s,"        last=None;index=0", "        older=json.loads((ROOT/'_glim_learned_bit_routes_20260918/WARM_STATE.json').read_text(encoding='utf8'))\n        assert all(ws[k]==v for k,v in older.items())\n        last=None;index=0")
        s=sub(s,"                crediterr=max(crediterr,max(abs(v-item['score_before']", "                assert item['context_choices']=={n:[choose(v) for v in vv] for n,vv in ref.condition_loss.items()}\n                crediterr=max(crediterr,max(abs(v-item['context_score_before'][n][b][j]) for n,rows in ref.condition_loss.items() for b,vs in enumerate(rows) for j,v in enumerate(vs)))\n                crediterr=max(crediterr,max(abs(v-item['score_before']")
        s=sub(s,"            ps={'BASE':", "            conditions={n:(2*int(bool(code[h[0]]&(1<<10)))+int(bool(code[h[1]]&(1<<15)))) for n,code in codes.items()} if bank else {}\n            conditional=observed[-1]['context_choices']\n            ps={'BASE':")
        s=sub(s,"'LOCK_CONTEXT_TRUE':pick('TRUE',fixed)", "'LOCK_CONTEXT_TRUE':pick('TRUE',fixed[conditions['TRUE']]) if bank else base")
        s=sub(s,"'GLOBAL_SHUFFLE':pick('SHUFFLE',selected['SHUFFLE'])}", "'GLOBAL_SHUFFLE':pick('SHUFFLE',selected['SHUFFLE']),'CONTEXT_TRUE':pick('TRUE',conditional['TRUE'][conditions['TRUE']]) if bank else base,'CONTEXT_SHUFFLE':pick('SHUFFLE',conditional['SHUFFLE'][conditions['SHUFFLE']]) if bank else base}")
        s=s.replace("['BASE','FIXED_TRUE','GLOBAL_SHUFFLE']", "['BASE','FIXED_TRUE','GLOBAL_TRUE','CONTEXT_SHUFFLE']")
        s=sub(s,"passed=all(bpc[n]-bpc['GLOBAL_TRUE']", "passed=all(bpc[n]-bpc['CONTEXT_TRUE']")
        s=sub(s,"bpc['LOCK_CONTEXT_TRUE']-bpc['GLOBAL_TRUE']", "bpc['LOCK_CONTEXT_TRUE']-bpc['CONTEXT_TRUE']")
        s=s.replace('LIMITED_LEARNED_ROUTE_SIGNAL','LIMITED_CONTEXT_ROUTE_SIGNAL').replace("'reported_probabilities_checked':5*index", "'reported_probabilities_checked':7*index")
        s=sub(s,"'warm_fixed_candidate_counts_equal_previous':True", "'warm_all_candidates_equal_previous':True,'conditional_scores_and_choices_checked':True")
    (HERE/name).write_text(s,encoding='utf8')
print('CREATED')
