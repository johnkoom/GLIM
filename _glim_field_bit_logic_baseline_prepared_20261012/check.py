"""Exhaustive legal-glyph slot effects and fixed mixed-context gate audit."""
import json,hashlib,math
from pathlib import Path
from controller import BitLogicController
from convert import transform,SLOTS

HERE=Path(__file__).resolve().parent

def main():
    reference=json.loads((HERE/'REFERENCE.json').read_text(encoding='utf-8'))
    for name,h in reference.items():assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==h
    codes=json.loads((HERE/'CODEC_INPUT.json').read_text(encoding='utf-8'))['native58']
    basis=json.loads((HERE/'BASIS.json').read_text(encoding='utf-8'))
    source=json.loads((HERE/'JAMO.json').read_text(encoding='utf-8'))
    old=source['theta'];rational=transform(codes,basis,old);theta=list(map(float,rational))
    controller=BitLogicController(basis,theta)
    def original_slot(base,scalar):
        if scalar is None:return old[base+68]
        if scalar==('EOS',):return old[base+71]
        if isinstance(scalar,tuple):return old[base+(70 if chr(scalar[1]).isspace() else 72)]
        i=scalar-0xAC00
        return math.fsum((old[base+i//588],old[base+19+(i//28)%21],old[base+40+i%28],old[base+69]))
    max_effect=0.;effects=0
    for old_base,new_base in SLOTS:
        for i,code in enumerate(codes):
            max_effect=max(max_effect,abs(original_slot(old_base,i+0xAC00)-controller.slot_effect(new_base,code)));effects+=1
        for atom in (None,('EOS',),('U',32),('U',9),('U',65),('U',0x1F600)):
            max_effect=max(max_effect,abs(original_slot(old_base,atom)-controller.slot_effect(new_base,atom)));effects+=1
    def original_logits(history,current):
        last=history[-1] if history else None;older=history[-2] if len(history)>1 else None
        return (math.fsum((old[0],original_slot(1,last),original_slot(74,older))),
                math.fsum((old[147],original_slot(148,current),original_slot(221,last),original_slot(294,older))))
    def probability(z):
        if z>=0:return 1/(1+math.exp(-z))
        e=math.exp(z);return e/(1+e)
    max_logit=max_probability=0.;contexts=0
    def compare(history_raw,current_raw,history_code,current_code):
        nonlocal max_logit,max_probability,contexts
        a=original_logits(history_raw,current_raw);b=controller.logits(history_code,current_code)
        expected=tuple(map(probability,a));actual=controller.probabilities(history_code,current_code)
        max_logit=max(max_logit,max(abs(x-y) for x,y in zip(a,b)))
        max_probability=max(max_probability,max(abs(x-y) for x,y in zip(expected,actual)));contexts+=1
    for i in range(11172):
        first=(i*17+3)%11172;second=(i*31+7)%11172
        compare((first+0xAC00,second+0xAC00),i+0xAC00,(codes[first],codes[second]),codes[i])
    atoms=(('EOS',),('U',32),('U',9),('U',65),('U',0x1F600))
    for atom in atoms:
        compare((),atom,(),atom)
        for last in atoms:
            compare((last,),atom,(last,),atom)
            for older in atoms:compare((older,last),atom,(older,last),atom)
    assert max_effect<1e-12 and max_logit<1e-12 and max_probability<1e-12
    model={'schema':1,'kind':'FROZEN_JAMO_REEXPRESSED_AS_BIT_LOGIC','theta':theta,
           'exact_theta_rationals':[str(v) for v in rational],'basis':basis,'reference_sha256':reference,
           'lm_training_runs':0,'natural_quality_claim':False,'source_trained_representation':'JAMO'}
    with (HERE/'MODEL.json').open('x',encoding='utf-8') as out:json.dump(model,out,indent=2)
    result={'verdict':'PASS_FROZEN_BIT_LOGIC_GATE_EQUIVALENCE_FIXED_SCOPE','legal_glyphs':11172,
            'slot_effects_checked':effects,'complete_gate_contexts_checked':contexts,
            'max_slot_effect_difference':max_effect,'max_logit_difference':max_logit,
            'max_gate_probability_difference':max_probability,'exact_transform_coefficients':352,
            'jamo_coefficients':367,'bit_logic_coordinate_l2_squared':math.fsum(v*v for v in theta),
            'jamo_coordinate_l2_squared':math.fsum(v*v for v in old),'same_coordinate_ridge':False,
            'converted_model_sha256':hashlib.sha256((HERE/'MODEL.json').read_bytes()).hexdigest(),
            'lm_fits':0,'language_documents_scored':0,'natural_reads':0,'natural_speed_advantage':False,
            'new_quality_gain':False,'full_natural_LM_runtime_equivalence_checked':False}
    (HERE/'RESULT.json').write_text(json.dumps(result,indent=2),encoding='utf-8')

if __name__=='__main__':main()
