#!/usr/bin/env python3
"""GLIM3 150: 101·137·141·144의 검증 자산만 묶은 전투함 주력판."""
from __future__ import annotations
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import GLIM3_137_NATURAL_EXACT_EVENT_MEMORY_MAINLINE as g137
import GLIM3_141_FINITE_DEICTIC_ENTITY_STATE as g141
import GLIM3_144_TURN_ADDRESSED_EVENT_INSTANCE as g144

RESULTS=Path('glim3_150_battleship_mainline_selftest.json')

@dataclass(frozen=True)
class BattleRead:
    fired: bool; value: str|None; reason: str

class GLIM3Battleship:
    def __init__(self):
        self.entities=g141.FiniteDeicticEntityState();self.events=g144.Memory();self.document_id=None
    def begin_document(self,document_id:str,participants:list[str]):
        self.document_id=document_id;self.entities.begin_document(document_id,participants)
    def begin_turn(self,speaker_id:str):self.entities.begin_turn(speaker_id)
    def write(self,sentence_index:int,srl_index:int,predicate:str,subject_surface:str,object_word:str):
        if self.document_id is None:raise RuntimeError('문서를 먼저 열어야 한다')
        entity=self.entities.resolve(subject_surface)
        turn=g144.turn_address(self.document_id,sentence_index,srl_index)
        self.events.write(turn,predicate,entity,object_word)
        return turn
    def read(self,turn:bytes|None,predicate:str,subject_surface:str)->BattleRead:
        entity=self.entities.resolve(subject_surface)
        if turn is None:
            value=self.events.read_without_turn(predicate,entity)
            return BattleRead(value is not None,value,'고유일치' if value else '모호또는없음_유보')
        value=self.events.read(turn,predicate,entity)
        return BattleRead(value is not None,value,'사건주소고유일치' if value else '일치없음_유보')
    @staticmethod
    def split_output(base_output:str,result:BattleRead)->str:
        return result.value if result.fired else base_output
    def erase(self):self.events.erase();self.entities.erase();self.document_id=None

def self_test()->dict[str,Any]:
    ship=GLIM3Battleship();ship.begin_document('대화150',['A','B']);ship.begin_turn('A')
    t1=ship.write(1,0,'읽었다','나는','책');r1=ship.read(t1,'읽었다','저는')
    same_speaker_alias=r1.fired and r1.value=='책'
    direct_output=ship.split_output('몸통',r1)=='책'
    ship.begin_turn('B');wrong=ship.read(t1,'읽었다','나는');different_speaker_abstains=not wrong.fired
    off_exact=ship.split_output('몸통원문',wrong)=='몸통원문'
    ship.begin_turn('A');t2=ship.write(2,0,'읽었다','제가','논문')
    ambiguous=ship.read(None,'읽었다','나는');ambiguity_abstains=not ambiguous.fired
    exact_second=ship.read(t2,'읽었다','내가');turn_disambiguates=exact_second.value=='논문'
    lexical_turn=ship.write(3,0,'만들었다','철수','배');lexical=ship.read(lexical_turn,'만들었다','철수')
    lexical_preserved=lexical.value=='배'
    base137=g137.self_test()['passed'];base141=g141.self_test()['passed']
    ship.erase();erased=ship.document_id is None and not ship.events.slots and not ship.entities.active
    checks={'1인칭표면형_화자결속':same_speaker_alias,'발동_직접방출':direct_output,'다른화자_유보':different_speaker_abstains,'비발동_몸통완전통과':off_exact,'사건주소없는다중일치_유보':ambiguity_abstains,'사건주소_인스턴스구별':turn_disambiguates,'제3자낱말주소_보존':lexical_preserved,'137회귀없음':base137,'141회귀없음':base141,'명시적지우기':erased}
    return {'code_version':'GLIM3_150_BATTLESHIP_MAINLINE_V1','passed':all(checks.values()),'checks':checks,'constants':{'event_capacity':8,'participant_capacity':8,'learned_parameters_added':0,'similarity_operations_added':0,'persistent_addition':0}}

if __name__=='__main__':
    r=self_test();tmp=RESULTS.with_suffix('.json.tmp');tmp.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');tmp.replace(RESULTS);print('[150]', 'PASS' if r['passed'] else 'FAIL');[print(' ', 'PASS' if v else 'FAIL',k) for k,v in r['checks'].items()]
