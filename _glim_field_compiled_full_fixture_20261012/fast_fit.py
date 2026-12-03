"""Same registered optimizer policy, with immediate per-evaluation events."""
import hashlib,math,time
import numpy as np

def fit_model(model,active_parameters,on_event):
    if active_parameters not in (127,317,367) or model.theta.shape not in ((317,),(367,)):
        raise ValueError('PARAMETER_POLICY')
    if active_parameters>len(model.theta) or np.any(model.theta!=0):raise ValueError('ZERO_INITIALIZATION_REQUIRED')
    evaluations=0
    def evaluate():
        nonlocal evaluations
        started=time.perf_counter();value=model.loss_gradient();evaluations+=1
        if evaluations>65:raise RuntimeError('GRADIENT_EVALUATION_CAP')
        on_event({'event':'gradient_evaluated','evaluation':evaluations,
                  'loss_bits_plus_penalty':float(value['loss_bits_plus_penalty']),
                  'gradient_seconds':time.perf_counter()-started,
                  'theta_sha256':hashlib.sha256(model.theta.tobytes()).hexdigest()})
        return value
    current=evaluate();trace=[float(current['loss_bits_plus_penalty'])];reason='ITERATION_CAP'
    for iteration in range(16):
        gradient=np.asarray(current['gradient'],dtype=np.float64).copy();gradient[active_parameters:]=0
        norm=float(np.linalg.norm(gradient))
        if not math.isfinite(norm):raise ValueError('NONFINITE_GRADIENT')
        if norm<=1e-10:reason='STATIONARY';break
        direction=gradient/max(1.,norm);old=model.theta.copy();accepted=False
        for trial in range(4):
            rate=.5**trial;model.theta=old-rate*direction;candidate=evaluate()
            if candidate['loss_bits_plus_penalty']<=current['loss_bits_plus_penalty']-1e-4*rate*float(gradient@direction):
                current=candidate;trace.append(float(current['loss_bits_plus_penalty']));accepted=True
                on_event({'event':'update_accepted','iteration':iteration+1,'trial':trial+1,
                          'evaluation':evaluations,'loss_bits_plus_penalty':trace[-1],
                          'theta':model.theta.tolist()})
                break
        if not accepted:
            model.theta=old;reason='LINE_SEARCH_REJECTED';break
    log={'trace':trace,'gradient_evaluations':evaluations,'termination':reason,
         'trainable_parameters':active_parameters,'fixed_initialization':'ZERO','truncated':False}
    on_event({'event':'fit_completed',**log})
    return model,log
