#!/usr/bin/env python3
"""GLIM3 144: 발화차례 exact 주소로 화자 사건 인스턴스를 구별한다."""

from __future__ import annotations
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import GLIM3_137_NATURAL_EXACT_EVENT_MEMORY_MAINLINE as g137
import GLIM3_138_REAL_DISCOURSE_EXACT_EVENT_DEPLOYMENT as g138
import GLIM3_141_FINITE_DEICTIC_ENTITY_STATE as g141
import GLIM3_143_SPEAKER_ENTITY_EVENT_MEMORY_INTEGRATION as g143

CARD=Path("GLIM3_144_발화차례_사건인스턴스주소_실험카드.md")
RESULTS=Path("glim3_144_turn_addressed_event_instance_results.json")

@dataclass(frozen=True)
class Slot:
    turn: bytes; predicate: bytes; subject: g141.EntityAddress; object: bytes

class Memory:
    def __init__(self): self.slots=[]
    def write(self,turn,predicate,subject,object_):
        if len(self.slots)==8:self.slots.pop(0)
        self.slots.append(Slot(turn,g137.word_address(predicate),subject,g137.word_address(object_)))
    def read(self,turn,predicate,subject):
        matches=[s for s in self.slots if s.turn==turn and s.predicate==g137.word_address(predicate) and s.subject==subject]
        return g137.restore_word(matches[0].object) if len(matches)==1 else None
    def read_without_turn(self,predicate,subject):
        matches=[s for s in self.slots if s.predicate==g137.word_address(predicate) and s.subject==subject]
        return g137.restore_word(matches[0].object) if len(matches)==1 else None
    def erase(self):self.slots.clear()

def turn_address(doc,sentence_index,srl_index):
    return f"{doc}|{sentence_index}|{srl_index}".encode("utf-8")

def atomic(payload):
    t=RESULTS.with_suffix('.json.tmp');t.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');t.replace(RESULTS)

def run()->dict[str,Any]:
    before=g137.self_test(); q=ok=shift_ok=deranged_ok=ambiguous=ambiguous_abstain=erase_errors=0
    with g138.zipfile.ZipFile(g138.CORPUS_ZIP) as z:data=json.load(z.open(g143.MEMBER))
    for doc in data['document']:
        did=str(doc['id']); participants=[str(x['id']) for x in doc.get('metadata',{}).get('speaker',[])]
        if not participants or len(participants)>8:continue
        state=g141.FiniteDeicticEntityState();state.begin_document(did,participants);mem=Memory()
        for si,sentence in enumerate(doc.get('sentence',[])):
            sid=str(sentence.get('speaker_id',''))
            if sid not in participants:continue
            state.begin_turn(sid); speaker=state.resolve('나는')
            for ri,srl in enumerate(sentence.get('SRL',[])):
                pred=g138.predicate_surface(srl); subs=g138.role_heads(sentence,srl,'AGT'); objs=g138.role_heads(sentence,srl,'THM')
                if pred is None or len(subs)!=1 or len(objs)!=1 or subs[0] not in g143.FIRST_HEADS:continue
                turn=turn_address(did,si,ri);mem.write(turn,pred,speaker,objs[0]);q+=1
                ok+=int(mem.read(turn,pred,speaker)==objs[0])
                shifted=turn_address(did,si,ri+1);shift_ok+=int(mem.read(shifted,pred,speaker)==objs[0])
                other=g141.EntityAddress(g141.AddressKind.SPEAKER_SLOT,did,(sid+'_x').encode());deranged_ok+=int(mem.read(turn,pred,other)==objs[0])
                same=[x for x in mem.slots if x.predicate==g137.word_address(pred) and x.subject==speaker]
                if len(same)>1:
                    ambiguous+=1;ambiguous_abstain+=int(mem.read_without_turn(pred,speaker) is None)
        mem.erase();state.erase();erase_errors+=int(bool(mem.slots) or state.active)
    after=g137.self_test();acc=ok/max(q,1);shift=shift_ok/max(q,1);der=deranged_ok/max(q,1)
    gates={'G1_질의530유지':q==530,'G2_정렬99퍼센트':acc>=.99,'G3_사건주소대조80퍼센트포인트':acc-shift>=.80,'G4_화자대조80퍼센트포인트':acc-der>=.80,'G5_주소없는모호유보100퍼센트':ambiguous>0 and ambiguous_abstain==ambiguous,'G6_137과지우기보존':before['passed'] and after['passed'] and erase_errors==0}
    result={'queries':q,'aligned_accuracy':acc,'shifted_turn_accuracy':shift,'deranged_speaker_accuracy':der,'ambiguous_queries':ambiguous,'ambiguous_abstention_accuracy':ambiguous_abstain/max(ambiguous,1),'erase_errors':erase_errors,'gates':gates,'verdict':'GLIM3_144_TURN_ADDRESSED_EVENT_PASS' if all(gates.values()) else 'GLIM3_144_TURN_ADDRESSED_EVENT_FAIL','claim_boundary':'정확한 사건차례가 주어진 인스턴스 읽기만 판정한다.'}
    atomic(result);return result

if __name__=='__main__':
    r=run();print('[144]',r['verdict']);print(json.dumps({k:r[k] for k in ('queries','aligned_accuracy','shifted_turn_accuracy','deranged_speaker_accuracy','ambiguous_queries','ambiguous_abstention_accuracy')},ensure_ascii=False));[print(' ', 'PASS' if v else 'FAIL',k) for k,v in r['gates'].items()]
