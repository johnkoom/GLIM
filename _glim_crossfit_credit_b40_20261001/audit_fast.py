"""Read-only B40 verification using separately locked shared-moment audit code."""
import hashlib,json
from pathlib import Path
import audit
from fast_moments import PairCache
HERE=Path(__file__).resolve().parent

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    # A fresh verification contract must be frozen before executing this entrypoint.
    lock=json.loads((HERE/'VERIFICATION_LOCK.json').read_text(encoding='utf8')); assert all(sha(Path(e['path']))==e['sha256'] for e in lock['files'])
    assert not (HERE/'AUDIT.json').exists(), 'Preserve prior full audits; no overwrite'
    memo=PairCache(audit.ref.moment); original_cross=audit.cross; original_select=audit.ref.select_audit; last_feature=[None]; scopes=[0]
    def cross(*args,**kwargs):
        result=original_cross(*args,**kwargs); memo.register(result); return result
    def select(X,*args,**kwargs):
        # IN and OUT share the same feature object within this audit model scope.
        if last_feature[0] is not X:
            scopes[0]+=1; memo.reset(scopes[0]); last_feature[0]=X
        return original_select(X,*args,**kwargs)
    audit.cross=cross; audit.ref.select_audit=select; audit.ref.moment=memo.moment
    audit.main()
    out=dict(status='PASS',full_audit_sha256=sha(HERE/'AUDIT.json'),verification_lock_sha256=sha(HERE/'VERIFICATION_LOCK.json'),paired_moment_computations=memo.computations,cache_hits=memo.hits,original_training_rerun=False)
    (HERE/'FAST_AUDIT.json').write_text(json.dumps(out,indent=2),encoding='utf8'); print(json.dumps(out))
if __name__=='__main__': main()
