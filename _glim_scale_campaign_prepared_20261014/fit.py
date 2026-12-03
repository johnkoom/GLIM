"""Time-bounded complete-gradient optimization, preserving last accepted snapshot."""
import math,time
import numpy as np

class FitTimeLimit(RuntimeError):pass

def fit(model,seconds,max_updates=64):
    began=time.perf_counter();cpu=time.process_time();evaluations=0;accepted=0;trace=[]
    original_checkpoint=model.checkpoint
    def checkpoint():
        original_checkpoint()
        if time.perf_counter()-began>=seconds or time.process_time()-cpu>=seconds:raise FitTimeLimit()
    model.checkpoint=checkpoint
    current=None;reason='MAX_UPDATES';snapshot=model.theta.copy()
    try:
        checkpoint();current=model.evaluate(True);evaluations+=1;trace.append(current['loss_bits_plus_penalty'])
        for _ in range(max_updates):
            checkpoint();g=current['gradient'].copy()
            if not model.learn_write:g[model.documents[0]['read_size']:]=0
            norm=float(np.linalg.norm(g))
            if not math.isfinite(norm):raise ValueError('GRADIENT_NORM')
            if norm<=1e-10:reason='STATIONARY';break
            direction=g/max(1.,norm);snapshot=model.theta.copy();updated=False
            for trial in range(4):
                checkpoint();rate=.5**trial;model.theta=snapshot-rate*direction
                candidate=model.evaluate(True);evaluations+=1
                if candidate['loss_bits_plus_penalty']<=current['loss_bits_plus_penalty']-1e-4*rate*float(g@direction):
                    current=candidate;trace.append(current['loss_bits_plus_penalty']);accepted+=1;updated=True;snapshot=model.theta.copy();break
            if not updated:model.theta=snapshot;reason='LINE_SEARCH_REJECTED';break
    except FitTimeLimit:
        model.theta=snapshot;reason='FIT_TIME_LIMIT_LAST_ACCEPTED_SNAPSHOT'
    finally:model.checkpoint=original_checkpoint
    return {'gradient_evaluations':evaluations,'accepted_updates':accepted,'loss_trace':trace,'termination':reason,
            'seconds':time.perf_counter()-began,'cpu_seconds':time.process_time()-cpu,
            'complete_gradient_available':current is not None,'convergence_proven':reason=='STATIONARY',
            'partial_gradient_used':False,'automatic_retry':False}
