"""Build the B42 natural runner from frozen B38 evaluation code."""
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent

def main():
    text=(ROOT/'_glim_internal_read_b38_20261001/run.py').read_text(encoding='utf8')
    begin=text.index('def prerequisites():'); end=text.index('def main():'); text=text[:begin]+text[end:]
    text=text.replace('B38 internal source codeword legal-Fork conditional residual learning on a fixed RECENT parent.','B42 shared source predicate with up to two legal Forks on original RECENT.')
    text=text.replace('source_proof=preflight.check(core); proof=prerequisites(); codec=core.codec_load()','proof=preflight.check(core); source_proof=proof[\'source\']; codec=core.codec_load()')
    begin=text.index('    bpc=old.base_predictions('); end=text.index('    def evaluate(',begin)
    text=text[:begin]+'''    features=core.program.Features(words,books); root=core.root_choice(rt,rv)
    root_model=core.refit(None,None,rg,root)
    models={'ROOT':root_model}; scans={}; definitions={}; choices={}; gates={}; metrics_raw={}
    for name,(variant,joint) in core.program.MODELS.items():
        Xf,defs=features.get(data,ta,variant); Xv,_=features.get(data,va,variant); candidates=core.program.family(defs,variant,joint)
        selected,scan,ranks=core.select(Xf,Xv,candidates,rt,rv,root)
        rank_file='RANK_INNER_'+name+'.npy'; np.save(HERE/rank_file,ranks)
        scan.update(rank_archive=rank_file,rank_sha256=old.sha(HERE/rank_file),rank_array_bytes=ranks.nbytes)
        choices[name]=selected; scans[name]=scan; definitions[name]=defs
        del Xf,Xv,ranks
    np.save(HERE/'OUTPUT_SUBSETS.npy',core.subsets(len(pool)))
    (HERE/'INNER_SELECTION.json').write_text(json.dumps(dict(choices=choices,root=root),indent=2),encoding='utf8')
    choice_sha=old.sha(HERE/'INNER_SELECTION.json')
    bpc=old.base_predictions(data,cal,tables); bpd=old.base_predictions(data,dev,tables)
    previous=json.loads((ROOT/'_glim_internal_read_b38_20261001/RESULT.json').read_text(encoding='utf8'))
    assert previous['metadata']==meta and previous['output_pool']==pool
    for name in ('BASE','RECENT','PAIR'): assert abs((-np.log2(bpd[name])).mean()-previous['metrics'][name]['bpc'])<1e-12
    predictions=dict(bpd)

''' +text[end:]
    begin=text.index('        Xf,defs=features.get(data,ta,variant);',text.index("    evaluate('ROOT'")); end=text.index('        Xg,_=features.get(',begin)
    text=text[:begin]+"        selected=choices[name]\n"+text[end:]
    text=text.replace("models[name]=model; definitions[name]=defs; scans[name]=scan", "models[name]=model")
    text=text.replace('correction_parameter_bound=4','correction_parameter_bound=8')
    text=text.replace("queriesPLACEHOLDER",'queries')
    text=text.replace("query=v['query']","queries=v['queries']")
    text=text.replace("model_sha256=old.sha(HERE/'MODEL.json'),metadata=meta", "model_sha256=old.sha(HERE/'MODEL.json'),inner_selection_sha256=choice_sha,output_subsets_sha256=old.sha(HERE/'OUTPUT_SUBSETS.npy'),previous_B38_result_sha256=old.sha(ROOT/'_glim_internal_read_b38_20261001/RESULT.json'),metadata=meta")
    text=text.replace("'Common canonical legal Fork pool; input structure comparison only; exposed exploratory DEV.'", "'Same B38 inputs/full parents; shared source up to two canonical Forks; exposed exploratory DEV.'")
    (HERE/'run.py').write_text(text,encoding='utf8')

if __name__=='__main__': main()
