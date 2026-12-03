import core as k
import numpy as np
k.verify();p=k.Pool(4);a=p.build([(1,2),(2,3),(9,2),(10,3)]);b=p.build([(1,2),(2,3),(9,5),(10,3)]);book=np.arange(16,dtype=np.uint64)
before=k.walk(p.pack(),np.repeat(a,16),book);other=k.walk(p.pack(),np.repeat(b,16),book);new=p.set(a,1,7);assert np.array_equal(k.walk(p.pack(),np.repeat(a,16),book),before);assert np.array_equal(k.walk(p.pack(),np.repeat(b,16),book),other);expected=before.copy();expected[1]=7;assert np.array_equal(k.walk(p.pack(),np.repeat(new,16),book),expected);assert int(expected.sum())==int(before.sum())+5
summed=p.add(a,b);assert np.array_equal(k.walk(p.pack(),np.repeat(summed,16),book),before+other);double=p.add(a,a);assert np.array_equal(k.walk(p.pack(),np.repeat(double,16),book),2*before)
assert p.node(2,p.leaf(1),p.leaf(1))==p.leaf(1)
for bad in (-1,1.5,2**64):
    try:p.leaf(bad)
    except ValueError:pass
    else:raise AssertionError(bad)
for bad in (np.array([0xd800]),np.array([-1]),np.array([0x110001])):
    try:k.valid_symbols(bad)
    except ValueError:pass
    else:raise AssertionError(bad)
frag=k.fragments();code=k.encode(np.arange(11172),'TRUE',frag);raw=np.asarray([int(k.encoder.encode_syllable(chr(0xac00+i)),2) for i in range(11172)],np.uint64);assert np.array_equal(code,raw) and len(set(map(int,code)))==11172
k.write('SMOKE.json',dict(status='PASS',full_Han_codec=11172,COW_alias=True,Compose_additive=True,zero_extension=True,full_binary_domain=True));print('SMOKE PASS')
