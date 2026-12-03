"""Acquire a locked held-out batch only after explicit corpus authorization."""
import hashlib, json, random, sys, time, urllib.parse, urllib.request
from pathlib import Path
HERE = Path(__file__).resolve().parent
API = 'https://ko.wikipedia.org/w/api.php'

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    contract = json.loads((HERE / 'CONTRACT.json').read_text(encoding='utf-8'))
    auth = json.loads((HERE / 'AUTHORIZATION.json').read_text(encoding='utf-8'))
    if not auth.get('approved') or not auth.get('new_public_corpus') or auth.get('contract_sha256') != digest(HERE / 'CONTRACT.json'):
        raise RuntimeError('CORPUS_NOT_AUTHORIZED')
    for name, h in contract['sources'].items():
        if digest(HERE / name) != h: raise ValueError('SOURCE_CHANGED')
    out = HERE / 'output'; out.mkdir(exist_ok=True)
    if json.loads((out / 'START.json').read_text(encoding='utf-8'))['contract_sha256'] != digest(HERE / 'CONTRACT.json'):
        raise RuntimeError('SUPERVISOR_START_REQUIRED')
    with (out / 'ACQUIRE_START.json').open('x', encoding='utf-8') as f:
        json.dump({'contract_sha256': digest(HERE / 'CONTRACT.json')}, f)
    received = 0; requests = 0
    def request(**params):
        nonlocal received, requests
        requests += 1
        if requests > 640: raise RuntimeError('REQUEST_CAP')
        url = API + '?' + urllib.parse.urlencode({'format': 'json', 'formatversion': 2, **params})
        req = urllib.request.Request(url, headers={'User-Agent': 'GLIMResearchConfirmation/1.0 (bounded local noncommercial experiment)'})
        with urllib.request.urlopen(req, timeout=20) as response:
            data = response.read(1024 * 1024 + 1)
        received += len(data)
        if len(data) > 1024 * 1024 or received > 24 * 1024 * 1024:
            raise RuntimeError('NETWORK_BYTE_CAP')
        parsed = json.loads(data)
        if 'error' in parsed: raise RuntimeError('SOURCE_API_ERROR')
        return parsed
    candidates = {}
    # IDs and titles are fixed before requesting any candidate's body.
    for _ in range(12):
        result = request(action='query', list='random', rnnamespace=0, rnfilterredir='nonredirects', rnlimit=40)
        for page in result['query']['random']: candidates[page['id']] = page['title']
    order = list(candidates); random.Random(20261014).shuffle(order)
    metadata = [{'pageid': i, 'title': candidates[i]} for i in order]
    with (out / 'CANDIDATE_LOCK.json').open('x', encoding='utf-8') as f:
        json.dump({'contract_sha256': digest(HERE / 'CONTRACT.json'), 'candidates': metadata}, f, ensure_ascii=False)
    import numpy as np
    source = Path(contract['known_corpus']['path'])
    if digest(source) != contract['known_corpus']['sha256']: raise ValueError('KNOWN_CORPUS_CHANGED')
    with np.load(source, allow_pickle=False) as z:
        old = [''.join(chr(int(y)) for y in z['y'][z['doc'] == d] if int(y) < 0x110000) for d in np.unique(z['doc'])]
    def shingles(text): return {text[k:k+80] for k in range(0, max(0, len(text)-79), 20)}
    prior = set().union(*(shingles(t) for t in old)); seen = set(); accepted_shingles = []
    accepted = []; rejected = []
    for item in metadata:
        result = request(action='query', prop='extracts|info', pageids=item['pageid'], explaintext=1, inprop='url')
        page = result['query']['pages'][0]; text = page.get('extract', '')
        h = hashlib.sha256(text.encode('utf-8')).hexdigest(); parts = shingles(text)
        reason = None
        if not 300 <= len(text) <= 4000: reason = 'REGISTERED_LENGTH_RANGE'
        elif not any('\uac00' <= c <= '\ud7a3' for c in text): reason = 'NO_MODERN_HANGUL'
        elif h in seen or text in old: reason = 'EXACT_DUPLICATE'
        elif parts and len(parts & prior) / len(parts) >= .20: reason = 'KNOWN_CORPUS_OVERLAP'
        elif any(parts and len(parts & p) / max(1, len(parts | p)) >= .20 for p in accepted_shingles): reason = 'WITHIN_BATCH_OVERLAP'
        if reason:
            rejected.append({**item, 'reason': reason}); continue
        seen.add(h); accepted_shingles.append(parts)
        accepted.append({**item, 'url': page.get('fullurl', 'https://ko.wikipedia.org/?curid=' + str(item['pageid'])),
                         'revision_id': page.get('lastrevid'),
                         'revision_observed_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                         'text': text, 'sha256': h})
        if len(accepted) == contract['documents']: break
    if len(accepted) != contract['documents']:
        with (out / 'INPUT_FAILURE.json').open('x', encoding='utf-8') as f:
            json.dump({'reason': 'INSUFFICIENT_ELIGIBLE_DOCUMENTS', 'accepted': len(accepted), 'rejected': rejected}, f)
        raise RuntimeError('INPUT_INVALID_NO_SCORE')
    with (out / 'documents.jsonl').open('x', encoding='utf-8') as f:
        for item in accepted: f.write(json.dumps(item, ensure_ascii=False) + '\n')
    with (out / 'INPUT_LOCK.json').open('x', encoding='utf-8') as f:
        json.dump({'contract_sha256': digest(HERE / 'CONTRACT.json'), 'jsonl_sha256': digest(out / 'documents.jsonl'),
                   'documents': len(accepted), 'requests': requests, 'network_bytes': received,
                   'rejected': rejected, 'candidate_lock_sha256': digest(out / 'CANDIDATE_LOCK.json'),
                   'extraction': 'Wikipedia API plain full article; no Unicode normalization; complete eligible article',
                   'license': 'Wikipedia text reuse requires attribution and applicable share-alike terms; preserve URLs and bodies locally',
                   'dedup_scope': 'registered frozen-model corpus and within acquired batch; not all historical files'}, f, ensure_ascii=False, indent=2)

if __name__ == '__main__': main()
