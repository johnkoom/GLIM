"""Legal-domain cube compiler and direct packed-bit readers, no language learner."""
import struct

def cube_match(x, mask, value):
    return (x & mask) == value

def compile_partition(codes, labels, width):
    assert len(codes)==len(labels)<=28 and 1<=width<=23
    assert len(set(codes))==len(codes)
    assert all(0<=x<(1<<width) for x in codes)
    assert all(y in (0,1) for y in labels) and set(labels)=={0,1}
    pos=[x for x,y in zip(codes,labels) if y]
    neg=[x for x,y in zip(codes,labels) if not y]
    variable=0
    for x in codes:variable |= x ^ codes[0]
    candidates={};trace=[]
    for seed in pos:
        mask=variable;deleted=[]
        for bit in range(width):
            flag=1<<bit
            if not mask&flag:continue
            trial=mask^flag
            if not any(cube_match(n,trial,seed&trial) for n in neg):
                mask=trial;deleted.append(bit)
        value=seed&mask
        assert mask and not any(cube_match(n,mask,value) for n in neg)
        covered=tuple(i for i,p in enumerate(pos) if cube_match(p,mask,value))
        candidates[(mask,value)]=covered
        trace.append({'seed':seed,'deleted_bits':deleted,'mask':mask,'value':value})
    uncovered=set(range(len(pos)));clauses=[];cover_trace=[]
    while uncovered:
        ranked=[]
        for (mask,value),coverage in candidates.items():
            gain=len(uncovered.intersection(coverage))
            if gain:ranked.append((-gain,mask.bit_count(),mask,value,coverage))
        assert ranked
        _,_,mask,value,coverage=min(ranked)
        clauses.append({'mask':mask,'value':value})
        cover_trace.append({'mask':mask,'value':value,'new_positive_indices':sorted(uncovered.intersection(coverage))})
        uncovered.difference_update(coverage)
        assert len(clauses)<=28
    assert all(read(x,clauses)==bool(y) for x,y in zip(codes,labels))
    return {'width':width,'clauses':clauses,'variable_mask':variable,
            'seed_trace':trace,'cover_trace':cover_trace,'minimum_circuit_proved':False}

def read(x, clauses):
    for row in clauses:
        if (x & row['mask']) == row['value']:return True
    return False

def check_count(x, clauses):
    for index,row in enumerate(clauses,1):
        if (x & row['mask']) == row['value']:return index
    return len(clauses)

def packed_blob(clauses,width):
    return struct.pack('<4sBBH',b'B120',1,width,len(clauses))+b''.join(
        struct.pack('<QQ',r['mask'],r['value']) for r in clauses)

def scalar_reader(clauses):
    # Compile literal constants into a Python expression; no dynamic dict lookup.
    expr=' or '.join(f'((x & {r["mask"]}) == {r["value"]})' for r in clauses)
    scope={};exec('def evaluate(x):\n    return '+expr+'\n',scope)
    return scope['evaluate'],expr

def batch_read(xs,clauses,np):
    out=np.zeros(len(xs),dtype=np.bool_)
    for row in clauses:out |= (xs & np.uint64(row['mask'])) == np.uint64(row['value'])
    return out
