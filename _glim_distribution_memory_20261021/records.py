"""Past-only donor construction; targets enter emission loss, never features."""
import math
import numpy as np

def document(engine,values):
    engine.reset();records=[];probabilities=[];constant=0.;point_fallbacks=0
    for position,y in enumerate(values):
        current=engine.begin_snapshot()
        p0,emissions,h=engine.probability(y)
        if current is not None and engine.memory:
            record={'anchor':engine.anchor,'p0':p0,'position':position,'donors':[]}
            a=engine.fields(engine.anchor)
            for donor in engine.memory:
                if engine.codec.han(y):
                    target=engine.fields(y)
                    full=[h*donor.probability(target,a,m) for m in range(8)]
                    now=[h*current.probability(target,a,m) for m in range(8)]
                    identity=[h*donor.probability(target,a,0)]*8
                    if engine.codec.han(donor.observed):
                        source=engine.fields(donor.observed);point=[]
                        for m in range(8):
                            transformed=tuple(a[f] if m&(1<<f) else source[f] for f in range(3))
                            point.append(h*float(transformed==target))
                    else:
                        # A non-Han observation cannot be a conditional Han point.
                        # Keep its predictive distribution rather than weaken it to uniform.
                        point=full.copy();point_fallbacks+=1
                else:full=now=identity=point=[p0]*8
                record['donors'].append({'anchor':donor.anchor,'age':position-donor.position,'full':full,'current':now,'identity':identity,'point_with_predictive_fallback':point})
            records.append(record)
        else:constant-=math.log2(p0)
        observed_probability=engine.observe(y)
        assert abs(observed_probability-p0)<1e-15
        probabilities.append(p0)
    return records,constant,probabilities,{'snapshots':engine.snapshots,'groups':len(records),'point_predictive_fallback_rows_for_han_targets':point_fallbacks,'memory_array_bytes_end':sum(d.array_bytes for d in engine.memory)}
