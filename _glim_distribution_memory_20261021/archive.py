import numpy as np
from learning import prepare

MECHANISMS=('full','current','identity','point_with_predictive_fallback')

def write_document(path,records,constant,probabilities,diagnostic,identity):
    source=[];anchor=[];age=[];starts=[];base=[];positions=[];emissions={m:[] for m in MECHANISMS}
    for record in records:
        starts.append(len(source));base.append(record['p0']);positions.append(record['position'])
        for donor in record['donors']:
            source.append(donor['anchor']);anchor.append(record['anchor']);age.append(donor['age'])
            for m in MECHANISMS:emissions[m].append(donor[m])
    values={'source':np.asarray(source,dtype=np.uint64),'anchor':np.asarray(anchor,dtype=np.uint64),'age':np.asarray(age,dtype=np.int32),'starts':np.asarray(starts,dtype=np.int32),'base':np.asarray(base),'positions':np.asarray(positions,dtype=np.int32),'p0':np.asarray(probabilities),'constant':np.array(constant),'document_id':np.array(identity),'snapshots':np.array(diagnostic['snapshots']),'point_fallbacks':np.array(diagnostic['point_predictive_fallback_rows_for_han_targets'])}
    values.update({m:np.asarray(emissions[m],dtype=float).reshape(-1,8) for m in MECHANISMS})
    with open(path,'xb') as f:np.savez_compressed(f,**values)

def read_document(path,mechanism):
    names=('source','anchor','age','starts','base','positions','p0','constant','document_id',mechanism)
    with np.load(path,allow_pickle=False) as data:return {n:data[n].copy() for n in names}

def pack(files,features,mechanism):
    pairs={};pair_index=[];ages=[];emissions=[];starts=[];groups=[];base=[];events=0;constant=0.;null_bits=0.
    for path in files:
        record=read_document(path,mechanism);offset=len(pair_index);group_offset=sum(len(v) for v in base)
        count=len(record['source']);start=record['starts'];ends=np.r_[start[1:],count] if len(start) else np.empty(0,dtype=np.int32)
        for x,a in zip(record['source'],record['anchor']):
            pair=(int(x),int(a))
            if pair not in pairs:pairs[pair]=len(pairs)
            pair_index.append(pairs[pair])
        ages.append(-np.log1p(record['age'].astype(float)));emissions.append(record[mechanism]);starts.append(8*(start.astype(np.int64)+offset))
        groups.append(np.repeat(np.arange(len(start),dtype=np.int32)+group_offset,8*(ends-start)))
        base.append(record['base']);events+=len(record['p0']);constant+=float(record['constant']);null_bits-=float(np.log2(record['p0']).sum())
    pair_array=list(pairs)
    def concatenate(values,dtype):return np.concatenate(values).astype(dtype,copy=False) if values else np.empty(0,dtype=dtype)
    data={'F':features.matrix(pair_array),'pair_index':np.asarray(pair_index,dtype=np.int32),'ages':concatenate(ages,np.float64),'emissions':np.concatenate(emissions) if emissions else np.empty((0,8)),'starts':concatenate(starts,np.int64),'groups':concatenate(groups,np.int32),'base':concatenate(base,np.float64),'events':events,'constant_bits':constant,'pairs':pair_array,'null_loss':null_bits/events}
    return data

def single(record,features,mechanism):
    rows=[];ends=np.r_[record['starts'][1:],len(record['source'])]
    for i,(start,end) in enumerate(zip(record['starts'],ends)):
        donors=[{'anchor':int(record['source'][j]),'age':int(record['age'][j]),mechanism:record[mechanism][j]} for j in range(start,end)]
        rows.append({'anchor':int(record['anchor'][start]),'p0':float(record['base'][i]),'donors':donors})
    return prepare(rows,features,mechanism,len(record['p0']),float(record['constant']))
