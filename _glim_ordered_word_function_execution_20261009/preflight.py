"""Registered small cross-check of the new oracle; fake codec, no corpus."""
import time
import json
import math
from pathlib import Path
from core import walk,probability
from features import GlyphBits
import additive
import scalar_oracle as oracle

def main():
    start=time.perf_counter();H=Path(__file__).resolve().parent
    book={'cho_values':list(range(19)),'jung_values':list(range(21)),'jong_values':list(range(28))}
    book['native58']=[(z//588)*2**37+(z//28%21)*2**23+z%28 for z in range(11172)]
    permutation=list(reversed(range(11172)))
    texts=['가게 나네 다디  x 라레\n메모', '나네 다데\n 라리x  마메 바베']
    documents=[]
    for doc,text in enumerate(texts):
        rows=[{'doc':doc,'position':i,'y':ord(ch)} for i,ch in enumerate(text)]
        rows.append({'doc':doc,'position':len(rows),'y':oracle.EOS})
        prepared=[]
        for row,state,recent,active,eligible in oracle.records(rows):
            y=row['y'];c=(y-44032)//588 if eligible else -1
            value=dict(row,c=c,fixed_probability=.001,lexical_probability=.0002,
                han_mass=.2,prior_c=1/19,prior_c_vector=[1/19]*19,tail=1/588)
            prepared.append(value)
        documents.append(prepared)
    hist=[1+c%5 for c in range(19)];theta=[((c%9)-4)*.017 for c in range(126)]
    checked=0;queries=0;worst=0.
    for kind in ('TRUE','JAMO','SHUFFLE'):
        encoder=GlyphBits(book,kind,permutation)
        encoded=[[dict(row,observed_code=encoder.encode_observed(row['y'])) for row in doc] for doc in documents]
        first,second=(10,5) if kind=='JAMO' else (37,23)
        for summary in ('ORDERED','LAST','OR','XOR','LENGTH_PARITY'):
            for projection in ('COMPOSE','SOURCE','CONTEXT','PAIR','VALID_CONST'):
                descriptor={'payload_width':encoder.payload_width,'first':first,'second':second,
                    'summary':summary,'projection':projection}
                actual=walk(encoded,descriptor);expected,_=oracle.classes(documents,descriptor,kind,book,permutation)
                assert actual==expected,'SCALAR_PARSER_FUNCTION_REPLAY'
                count_model={'type':'COUNT','descriptor':descriptor,'counts':[hist.copy() for _ in range(oracle.SIZES[projection])]}
                for doc,groups in zip(documents,expected):
                    for row,q in zip(doc,groups):
                        a=probability(row,None if q is None else hist);b=oracle.read(row,q,count_model)
                        worst=max(worst,abs(math.log2(a/b)));queries+=1
                checked+=sum(map(len,documents))
        descriptor={'payload_width':encoder.payload_width,'first':first,'second':second,'summary':'ORDERED','projection':'PAIR'}
        groups,_=oracle.classes(documents,descriptor,kind,book,permutation)
        model={'type':'ADDITIVE','descriptor':descriptor,'counts':hist,'coefficients':theta}
        for doc,qs in zip(documents,groups):
            for row,q in zip(doc,qs):
                a=additive.probability(row,q,model);b=oracle.read(row,q,model)
                worst=max(worst,abs(math.log2(a/b)));queries+=1
    assert worst<1e-11
    encoded_parent={name:[] for name,_ in oracle.LAYERS}
    encoded_parent['U']=[[[],[[44032,3]],3]]
    projected=oracle.project_parent(encoded_parent);state=(oracle.START,oracle.START,'',())
    base,vector=oracle.prior(projected,state,44032,book)
    U=oracle.UNIFORM
    closed=((3+U)/4,(3+11172*U)/4,(3+588*U)/4,(3+28*U)/4)
    parent_error=max(abs(a-b) for a,b in zip(base,closed));assert parent_error<1e-13
    _,other=oracle.prior(projected,state,120,book)
    target_error=max(abs(a-b) for a,b in zip(vector,other));assert target_error<1e-13
    result={'status':'PASS_SMALL_ORACLE_CROSSCHECK_ONLY','state_visits_checked':checked,
        'scalar_probability_queries':queries,'max_log2_probability_error':worst,
        'closed_parent_error':parent_error,'prior_target_change_error':target_error,
        'fake_codec':True,'actual_GLIM_codec_checked':False,'natural_fits':0,
        'optimizer_fits':0,'corpus_parses':0,'seconds_child_internal':time.perf_counter()-start,
        'natural_quality_proved':False,'whole_goal_achieved':False}
    target=H/'PREFLIGHT_RESULT.json';assert not target.exists()
    target.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result))

if __name__=='__main__':main()
