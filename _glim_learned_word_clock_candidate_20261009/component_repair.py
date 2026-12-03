"""Registered word-clock/parser fixtures only; no fit or probability calls."""
from pathlib import Path
import json
import time
from core import walk,EOS
from features import GlyphBits
from learner import validate_rows

H=Path(__file__).resolve().parent;ROOT=H.parent;start=time.perf_counter()
book=json.loads((ROOT/'_glim_conditional_fields_b114_20261006'/'CODEC.json').read_text(encoding='utf-8-sig'))
han=lambda y:44032<=y<=55203

def make_rows(text,kind):
    encoder=GlyphBits(book,kind);history=[];prefix='';recent=0;rows=[]
    for y in [ord(ch) for ch in text]+[EOS]:
        eligible=recent>=2 and not prefix and len(history)==2 and all(history)
        row={'y':y,'observed_code':encoder.encode_observed(y),'parent_word_start_eligible':bool(eligible),
             'c':(y-44032)//588 if eligible and han(y) else -1,'fixed_probability':1e-5}
        rows.append(row)
        if y==EOS:prefix=''
        elif chr(y).isspace():history=(history+[prefix])[-2:];prefix=''
        else:prefix+=chr(y)
        if han(y):recent+=1
    return rows

def independent(rows,descriptor,kind):
    def word_event(word):
        if not word:return 3
        if not all(han(ord(ch)) for ch in word):return 2
        z=ord(word[-1])-44032
        code=book['native58'][z] if kind=='TRUE' else (z//588)*1024+(z//28%21)*32+z%28
        return (code//2**descriptor['bit'])%2
    prefix='';words=[];events=[];result=[]
    for row in rows:
        valid=len(words)>=2 and all(words[-2:]) and all(han(ord(ch)) for word in words[-2:] for ch in word)
        used=events if descriptor['mode']=='RECURRENT' else events[-(1 if descriptor['mode']=='ONE_STEP' else 2):]
        q=0
        for event in used:
            if event!=3:q=(descriptor['table']//2**(3*q+event))%2
        result.append(q if valid else None)
        y=row['y']
        if y==EOS:prefix=''
        elif chr(y).isspace():words.append(prefix);events.append(word_event(prefix));prefix=''
        else:prefix+=chr(y)
    return result

fixtures=('가 나 다 라','가  나 다 라','가\t나\n다 라','가x 나 다 라','가 나 x 다 라',' 가 나 다 라 ','가 나 다x 라')
visits=0;scope_checks=0
for kind,width,bits in (('TRUE',58,(0,30,55)),('JAMO',15,(0,7,11))):
    for text in fixtures:
        rows=make_rows(text,kind);validate_rows([rows],width);scope_checks+=1
        for bit in bits:
            for mode in ('RECURRENT','ONE_STEP','TWO_STEP'):
                for table in range(64):
                    descriptor={'payload_width':width,'bit':bit,'table':table,'mode':mode}
                    assert walk([rows],descriptor)[0]==independent(rows,descriptor,kind)
                    visits+=len(rows)
# All native predicates are exactly reproducible from decoded JAMO fields.
matched=0
for z,native in enumerate(book['native58']):
    jamo=(z//588)*1024+(z//28%21)*32+z%28
    c=(jamo//1024)%32;v=(jamo//32)%32;t=jamo%32
    for bit in range(58):
        value=(book['jong_values'][t]//2**bit)%2 if bit<23 else (book['jung_values'][v]//2**(bit-23))%2 if bit<37 else (book['cho_values'][c]//2**(bit-37))%2
        assert value==(native//2**bit)%2;matched+=1
# Same final two completed words, different older prefix; manually supplied δ.
contrast_bit=next(bit for bit in range(58) if len({(value//2**bit)%2 for value in book['native58']})==2)
zero=next(chr(44032+z) for z,value in enumerate(book['native58']) if (value//2**contrast_bit)%2==0)
one=next(chr(44032+z) for z,value in enumerate(book['native58']) if (value//2**contrast_bit)%2==1)
left=make_rows(f'{zero} {zero} {zero} {zero}','TRUE')
right=make_rows(f'{one} {zero} {zero} {zero}','TRUE')
descriptor={'payload_width':58,'bit':contrast_bit,'table':42,'mode':'RECURRENT'}
assert walk([left],descriptor)[0][-2]!=walk([right],descriptor)[0][-2]
descriptor['mode']='TWO_STEP'
assert walk([left],descriptor)[0][-2]==walk([right],descriptor)[0][-2]
# Wrong eligibility/C/flag inputs must be rejected without learning.
reference=make_rows('가 나 다 라','TRUE')
bad=0
for key in ('parent_word_start_eligible','c','observed_code'):
    rows=[dict(row) for row in reference]
    rows[0][key]=True if key=='parent_word_start_eligible' else 0 if key=='c' else 0
    try:validate_rows([rows],58)
    except AssertionError:bad+=1
assert bad==3
result={'status':'PASS_WORD_CLOCK_COMPONENT_SCOPE','state_visits':visits,
    'row_scope_fixture_documents':scope_checks,'matched_JAMO_predicates':matched,
    'illegal_row_rejections':bad,'manual_longer_prefix_contrast':True,'contrast_table_learned':False,'contrast_bit':contrast_bit,
    'fits':0,'credits':0,'probability_queries':0,'natural_corpus_reads':0,
    'natural_quality_proved':False,'whole_goal_achieved':False,'seconds_child_internal':time.perf_counter()-start}
with (H/'COMPONENT_REPAIR_RESULT.json').open('x',encoding='utf-8') as file:json.dump(result,file,indent=2)
print(json.dumps(result))
