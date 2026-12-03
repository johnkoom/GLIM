"""Terminal decisions never parse a partial result after an earlier failure."""
import json

def decision(path, reason):
    if reason:
        return None, reason
    if not path.is_file():
        return None, 'DECISION_NOT_PRODUCED'
    try:
        value=json.loads(path.read_text(encoding='utf-8-sig'))
        assert isinstance(value,dict) and isinstance(value['verdict'],str)
        for key in ('quality_gate','structure_gate','same_descriptor_interaction_signal'):
            assert type(value[key]) is bool
        return value,None
    except (OSError,ValueError,KeyError,TypeError,AssertionError):
        return None,'DECISION_MALFORMED_OR_INVALID'

def status(value,reason):
    complete=value is not None and reason is None
    return {'execution':'COMPLETED' if complete else 'TERMINAL_INCONCLUSIVE',
        'verdict':value['verdict'] if complete else 'INCONCLUSIVE_'+str(reason),
        'quality_gate':bool(complete and value['quality_gate']),
        'structure_gate':bool(complete and value['structure_gate']),
        'same_descriptor_interaction_signal':bool(complete and value['same_descriptor_interaction_signal']),
        'watchdog_final_check_passed':complete,'whole_goal_achieved':False,'next_run_authorized':False}
