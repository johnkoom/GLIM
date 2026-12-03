"""Pure terminal fixtures; no corpus, optimizer or natural watchdog execution."""
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory
import terminal

H=Path(__file__).resolve().parent
start=time.perf_counter();checks=0
with TemporaryDirectory(prefix='glim_terminal_check_') as directory:
    path=Path(directory)/'decision.json'
    assert terminal.decision(path,None)==(None,'DECISION_NOT_PRODUCED');checks+=1
    valid={'verdict':'LIMITED_FIXTURE','quality_gate':True,'structure_gate':True,'same_descriptor_interaction_signal':True}
    path.write_text(json.dumps(valid),encoding='utf-8')
    assert terminal.decision(path,None)==(valid,None);checks+=1
    assert terminal.status(valid,None)['quality_gate'];checks+=1
    for raw in ('{"verdict":', '[]', '{}', json.dumps(dict(valid,quality_gate=1))):
        path.write_text(raw,encoding='utf-8')
        assert terminal.decision(path,None)==(None,'DECISION_MALFORMED_OR_INVALID');checks+=1
        for reason in ('USER_STOP','TOTAL_TIME_LIMIT','RUN_IMPLEMENTATION_FAILURE'):
            value,got=terminal.decision(path,reason)
            assert value is None and got==reason
            result=terminal.status(value,got)
            assert result['execution']=='TERMINAL_INCONCLUSIVE'
            assert not any(result[key] for key in ('quality_gate','structure_gate','same_descriptor_interaction_signal','whole_goal_achieved','next_run_authorized'))
            assert path.read_text(encoding='utf-8')==raw;checks+=1
    for reason in ('USER_STOP','COMBINED_WORKING_SET_LIMIT'):
        assert not terminal.status(valid,reason)['quality_gate'];checks+=1
# Mirrors only the registered pretarget selection; no natural parser invocation.
han=lambda y:44032<=y<=55203
eligible=lambda history,prefix,recent:len(recent)==2 and not prefix and len(history)==2 and all(history) and all(han(ord(ch)) for word in history for ch in word)
assert eligible(('가','나'),'',(44032,45208));checks+=1
for history,prefix,recent in ((('x','나'),'',(44032,45208)),(('가',''),'',(44032,45208)),(('가','나'),'다',(44032,45208)),(('가','나'),'',(44032,))):
    assert not eligible(history,prefix,recent);checks+=1
result={'status':'PASS_TERMINAL_FIXTURES','checks':checks,'seconds_internal':time.perf_counter()-start,'natural_fits':0,'os_interrupt_tested':False,'natural_watchdog_executed':False}
with (H/'TERMINAL_CHECK_RESULT.json').open('x',encoding='utf-8') as file:json.dump(result,file,indent=2)
print(json.dumps(result))
