"""Post-result space accounting only; no tuning or benchmark rerun."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import run as x

def main():
    lock=x.read(x.PARENT/'MODEL_LOCK.json');warm,test,_=x.inputs(lock);rows=warm+test
    output={}
    for rep in x.REPS:
        fs=x.Features(lock,rep);data=fs.encode(rows);bykind={}
        for kind,cls in [('DIRECT',x.Direct),('FACTORED',x.Factored)]:
            saved=x.read(x.HERE/f'FINAL_{kind}.json');be=cls(fs.pairs,len(fs.keys))
            conv=lambda r:{int(y):c for y,c in r.items()}
            be.N=conv(saved['N']);be.n=sum(be.N.values())
            if kind=='DIRECT':
                be.rows=[[conv(r) for r in gs] for gs in saved['rows']];be.ns=[[sum(r.values()) for r in gs] for gs in be.rows]
            else:
                be.M=[conv(r) for r in saved['M']];be.mn=[sum(r.values()) for r in be.M]
                be.J=[conv(r) for r in saved['J']];be.jn=[sum(r.values()) for r in be.J]
            bykind[kind]=dict(reloaded_backend_bytes=x.deep(be),codec_bytes=x.deep(fs),
                raw_fixture_bytes=x.deep(rows),feature_fixture_bytes=x.deep(data),
                unique_loaded_backend_codec_and_fixtures_bytes=x.deep((be,fs,rows,data)))
        output[rep]=bykind
    assert all(x.sha(p)==v for p,v in x.read(x.HERE/'LOCK.json')['protected'].items())
    x.dump('SPACE_ACCOUNTING.json',dict(note='Reloaded artifacts create different Python key objects than live replay; not a minimal representation or measured RSS. Includes one feature fixture and raw HH contexts.',
                                         results=output,script_sha=x.sha(__file__)))
    print(output)
if __name__=='__main__':main()
