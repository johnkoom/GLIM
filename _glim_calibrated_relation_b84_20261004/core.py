import os
for n in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[n]='1'
import importlib.util,json,hashlib,math
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent;B83=R/'_glim_fullfield_output_b83_20261004'
spec=importlib.util.spec_from_file_location('frozen_b83',B83/'core.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
FAMILIES=('TRUE','JAMO','SHUFFLE','STATIC_RETILT','SINGLE','TOKEN','HAN')
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def write(n,v):(H/n).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify():
    old.verify()
    for entry in read(H/'LOCK.json')['files']:assert sha(entry['path'])==entry['sha256'],entry['path']
def feature(family):return old.features('STATIC' if family=='STATIC_RETILT' else family)
def static_class(book,modal):return old.pattern(np.full(11172,modal,dtype=int),np.arange(11172)+0xac00,book,old.MASKS)
def compile_joint(tables,book,mask,static):
    labels=[];multiplicity=[];columns={}
    for subset in range(8):
        merged=sum(mask[i] for i in range(3) if (subset>>i)&1);_,lab=np.unique(book&np.uint64(merged),return_inverse=True);lab=lab.astype(np.uint64);labels.append(lab)
        counts=np.bincount(lab.astype(int)*8+static,minlength=(int(lab.max())+1)*8).reshape(-1,8);multiplicity.append(counts)
    for name,t in tables.items():
        y=t.key%old.RADIX;han=(y>=0xac00)&(y<=0xd7a3);g=(y[han]-0xac00).astype(int);row=t.key[han]//old.RADIX; projection=[]
        for lab in labels:
            keys=row*131072+static[g].astype(np.uint64)*16384+lab[g];unique,inv=np.unique(keys,return_inverse=True);values=np.bincount(inv,weights=t.count[han]).astype(np.uint64);projection.append((unique,values))
        columns[name]=projection
    return labels,multiplicity,columns
def intersection(data,rows,source,tables,compiled):
    labels,mult,columns=compiled;out=np.stack([mult[m][labels[m][source].astype(int)]*old.UNIFORM for m in range(8)],axis=2);active=data['q'][rows]>=0
    for name,alpha in [('U',1),('c1',16),('c2',16),('u',32),('RECENT',32)]:
        table=tables[name];address=np.zeros(len(rows),np.uint64) if name=='U' else old.b.o.addresses(data,name)[rows];pos=np.searchsorted(table.address,address);safe=np.minimum(pos,len(table.address)-1);valid=(pos<len(table.address))&(table.address[safe]==address);total=table.total[safe]*valid;counts=np.zeros_like(out)
        for m,(keys,values) in enumerate(columns[name]):
            query=safe.astype(np.uint64)[:,None]*131072+np.arange(8,dtype=np.uint64)[None,:]*16384+labels[m][source][:,None];at=np.searchsorted(keys,query)
            if len(keys):
                aa=np.minimum(at,len(keys)-1);ok=(at<len(keys))&(keys[aa]==query)&valid[:,None];counts[:,:,m]=values[aa]*ok
        changed=(counts+alpha*out)/(total[:,None,None]+alpha)
        if name in ('u','RECENT'):out[active]=changed[active]
        else:out=changed
    return out
def joint_groups(data,rows,source,parents,compiled,parent_docs,train,route,book,mask,static):
    inter=np.empty((len(rows),8,8))
    if train:
        for i in (0,1):
            take=np.isin(data['doc'][rows],parent_docs[i]);inter[take]=intersection(data,rows[take],source[take],parents[1-i],compiled[1-i])
    else:inter=(intersection(data,rows,source,parents[0],compiled[0])+intersection(data,rows,source,parents[1],compiled[1]))/2
    out=np.zeros_like(inter)
    for r in range(8):
        for t in range(8):
            if (t&r)==r:out[:,:,r]+=(-1)**((t^r).bit_count())*inter[:,:,t]
    worst=float(out.min());assert worst>=-3e-12,worst;out=np.maximum(out,0);out*=route['beta'][:,None,None]
    for j in range(8):
        good=route['target'][:,j]>=0;at=np.flatnonzero(good);target=route['target'][good,j];dy=old.pattern(source[good],target,book,mask);st=static[(target-0xac00).astype(int)];np.add.at(out,(at,st,dy),route['mass'][good,j])
    other=1-out.sum(axis=(1,2));assert other.min()>=-3e-12;other=np.maximum(other,0)
    return out,other,worst
def calibrate(joint,other,refweights):
    phi=old.features('STATIC');factor=np.exp(phi@refweights);weighted=joint*factor[:8][None,:,None];norm=weighted.sum(axis=(1,2))+other;mass=np.column_stack((weighted.sum(axis=1),other))/norm[:,None];staticmass=np.column_stack((joint.sum(axis=2),other));dynamicmass=np.column_stack((joint.sum(axis=1),other));return mass,norm,staticmass,dynamicmass
def static_calibrated(mass,refweights):
    factor=np.exp(old.features('STATIC')@refweights);norm=mass@factor;return mass*factor[None,:]/norm[:,None],norm
def reference_point(route,source,y,active,modal,book,refweights,staticmass):
    label=old.pattern(np.full(len(y),modal,dtype=int),y,book,old.MASKS);gain=np.zeros(len(y));gain[active]=old.loggain({'weights':refweights},staticmass[active],label[active],old.features('STATIC'));return route['p']*np.exp(gain)
