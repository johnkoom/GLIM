"""New-document model contract; no per-document fixed edge array required."""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.special import expit
from typed_edges import Features,EPS


def book_hash(book):
    return hashlib.sha256(json.dumps(book,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def save(path,parameters,book,kind,variant):
    feature=Features(book,kind)
    metadata={'version':1,'kind':kind,'variant':variant,'book_sha256':book_hash(book),
              'context':2,'path':'A-forward/A-reverse/B-forward','eps':EPS,
              'shuffle_permutations':[p.tolist() for p in feature.perm],
              'feature_width':feature.width,'random_seed':1701}
    with Path(path).open('xb') as file:
        np.savez(file,parameters=parameters,metadata=json.dumps(metadata),
                 random_theta=np.random.default_rng(1701).normal(0,.1,feature.width))


def load(path,book):
    with np.load(path,allow_pickle=False) as data:
        theta=data['parameters'].copy();meta=json.loads(str(data['metadata']))
        random_theta=data['random_theta'].copy()
    assert meta['version']==1 and meta['book_sha256']==book_hash(book)
    feature=Features(book,meta['kind'])
    assert meta['shuffle_permutations']==[p.tolist() for p in feature.perm]
    assert theta.shape==(feature.width+1,) and meta['eps']==EPS and meta['context']==2
    return theta,meta,random_theta


def fixed_for(meta,random_theta,d):
    if meta['variant']=='UNTYPED':return .5
    if meta['variant']=='RANDOM':return EPS+(1-2*EPS)*expit(d['F']@random_theta)
    return None
