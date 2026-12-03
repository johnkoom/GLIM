"""B-21: does a GLIM relation add residual value over final-character memory?"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import random
import re
import zipfile
from collections import Counter, defaultdict, deque
from pathlib import Path

import ijson

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = Path(r"D:\COPURS_말뭉치\NIKL_Korean_Multi-layered_Structural_Analysis_Corpus_2025_v1.0.zip")
ENCODER = ROOT / "glim_encoder.py"
EOS, BOS = 0x110000, 0x110001
UNIVERSE = 1112065
ARMS = ("LAST", "TRUE", "UNDIR", "SWAP", "SHUFFLE", "OLDER", "PAIR")
TABLE_ARMS = ("LAST", "TRUE", "UNDIR", "SHUFFLE", "OLDER", "PAIR")
PURE = re.compile(r"[가-힣]+\Z")
TRAIL = re.compile(r"[^가-힣]+$")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def part_of(docid):
    if hashlib.sha256(("GLIM-B10:"+docid).encode()).digest()[0] % 5 == 0:
        return None
    r = hashlib.sha256(("GLIM-B12:"+docid).encode()).digest()[0] % 5
    return "EVAL" if r == 0 else "FIT" if r in (2,3,4) else None


def documents(want):
    """Selectively materialize one partition per pass; EVAL opens only after FIT lock."""
    with zipfile.ZipFile(SOURCE) as archive:
        for member, genre in (("NXML2502512313.json", "newspaper"),
                              ("SXML2502512312.json", "dialogue")):
            with archive.open(member) as stream:
                docid = part = forms = None
                for prefix,event,value in ijson.parse(stream):
                    if prefix == "document.item" and event == "start_map":
                        docid, part, forms = None, None, []
                    elif prefix == "document.item.id" and event == "string":
                        docid, part = value, part_of(value)
                    elif prefix == "document.item.sentence.item.form" and event == "string":
                        if docid is None:
                            raise AssertionError("form before document id")
                        if part == want:
                            forms.append(value)
                    elif prefix == "document.item" and event == "end_map" and part == want:
                        yield docid,part,genre,forms


def load_encoder():
    spec = importlib.util.spec_from_file_location("b20_canonical_encoder", ENCODER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.TOTAL_BITS == 58
    return module


def clean_word(token):
    word = TRAIL.sub("",token)
    return word if PURE.fullmatch(word) else None


def output_stream(forms):
    body = "\n".join(forms)
    for c in body:
        cp = ord(c)
        if 0xD800 <= cp <= 0xDFFF:
            raise AssertionError("surrogate in source text")
        yield cp
    yield EOS


class Context:
    def __init__(self):
        self.prev = BOS
        self.token = ""
        self.words = deque(maxlen=2)

    def sources(self):
        if self.prev < 0x110000 and chr(self.prev).isspace() and len(self.words)==2:
            return self.words[0],self.words[1]
        return None

    def observe(self, symbol):
        if symbol == EOS:
            self.prev = symbol
            return
        char = chr(symbol)
        if char.isspace():
            if self.token:
                w = clean_word(self.token)
                if w:
                    self.words.append(w)
                self.token = ""
        else:
            self.token += char
        self.prev = symbol


def slices(bits):
    return (bits[:21],bits[21:35],bits[35:58],
            int(bits[5:21],2),int(bits[25:35],2),int(bits[40:58],2),
            int(bits[35:40],2)>0)


def relation(a,b,codebook):
    av = slices(codebook[a[-1]])
    bv = slices(codebook[b[-1]])
    return (av[6],bv[6],av[0]==bv[0],av[1]==bv[1],av[2]==bv[2],
            bool(av[3]&bv[3]),bool(av[4]&bv[4]),bool(av[5]&bv[5]))


def keys(source,true_codes,shuffle_codes):
    a,b = source
    t = relation(a,b,true_codes)
    sh = relation(a,b,shuffle_codes)
    return {"TRUE":t,
            "UNDIR":tuple(sorted(t[:2]))+t[2:],
            "SHUFFLE":sh,"LAST":b[-1],"OLDER":a[-1],
            "PAIR":(a[-1],b[-1])}


class Model:
    def __init__(self):
        self.global_count = defaultdict(Counter)
        self.bigram = defaultdict(lambda:defaultdict(Counter))
        self.rows = {arm:defaultdict(lambda:defaultdict(Counter)) for arm in TABLE_ARMS}
        self.seen_word_pairs = set()
        self.fit_counts = Counter()

    def fit_doc(self, genre, forms, true_codes, shuffle_codes):
        context = Context()
        self.fit_counts["documents"] += 1
        self.fit_counts["raw_characters"] += sum(map(len,forms))
        self.fit_counts["inserted_newlines"] += max(len(forms)-1,0)
        for y in output_stream(forms):
            src = context.sources()
            self.global_count[genre][y] += 1
            self.bigram[genre][context.prev][y] += 1
            self.fit_counts["output_symbols"] += 1
            if src is not None:
                self.fit_counts["active_symbols"] += 1
                self.seen_word_pairs.add(src)
                for arm,key in keys(src,true_codes,shuffle_codes).items():
                    self.rows[arm][genre][key][y] += 1
            context.observe(y)

    def global_p(self, genre,y):
        count = self.global_count[genre]
        return (count[y]+1000/UNIVERSE)/(count.total()+1000)

    def base_p(self,genre,p,y):
        row = self.bigram[genre].get(p)
        n = row.total() if row is not None else 0
        observed = row[y] if row is not None else 0
        return (observed+50*self.global_p(genre,y))/(n+50)

    def arm_p(self,arm,genre,last_key,key,p,y,base):
        if key is None:
            return base
        last = self.rows["LAST"][genre].get(last_key)
        nl = last.total() if last is not None else 0
        cl = last[y] if last is not None else 0
        if arm == "LAST":
            prior = base
        else:
            table = "TRUE" if arm == "SWAP" else arm
            row = self.rows[table][genre].get(key)
            nr = row.total() if row is not None else 0
            cr = row[y] if row is not None else 0
            prior = (cr+64*base)/(nr+64)
        return .75*base+.25*(cl+64*prior)/(nl+64)


def norm_check(model,genre,p,arm,last_key,key):
    """Sum observed outputs plus uniform tail analytically for the hierarchy."""
    global_row = model.global_count[genre]
    bigram_row = model.bigram[genre].get(p,Counter())
    row = model.rows[arm][genre].get(key,Counter())
    last = model.rows["LAST"][genre].get(last_key,Counter())
    support = set(global_row)|set(bigram_row)|set(row)|set(last)
    tail_n = UNIVERSE-len(support)
    g_tail = (1000/UNIVERSE)/(global_row.total()+1000)
    b_tail = (50*g_tail)/(bigram_row.total()+50)
    r_tail = b_tail if arm == "LAST" else (64*b_tail)/(row.total()+64)
    l_tail = (64*r_tail)/(last.total()+64)
    p_tail = .75*b_tail+.25*l_tail
    total = sum(model.arm_p(arm,genre,last_key,key,p,y,model.base_p(genre,p,y)) for y in support)
    total += tail_n*p_tail
    if abs(total-1)>1e-9:
        raise AssertionError(f"unnormalized {arm}: {total}")
    return total


def interval(doc_rows):
    rng = random.Random(2121)
    comparisons = {arm:[] for arm in ARMS if arm!="TRUE"}
    for _ in range(1000):
        sample = [doc_rows[rng.randrange(len(doc_rows))] for _ in doc_rows]
        n = sum(r["active"] for r in sample)
        if n == 0:
            return {arm:{"lower":None,"upper":None} for arm in comparisons}
        for arm in comparisons:
            comparisons[arm].append(sum(r["active_bits"][arm]-r["active_bits"]["TRUE"] for r in sample)/n)
    return {arm:{"lower":sorted(values)[24],"upper":sorted(values)[974]}
            for arm,values in comparisons.items()}


def evaluate(model,documents_,true_codes,shuffle_codes):
    counts = Counter()
    total_bits = Counter()
    active_bits = Counter()
    unseen_bits = Counter()
    sparse = defaultdict(lambda:{"count":0,"bits":Counter()})
    genres = defaultdict(lambda:{"counts":Counter(),"bits":Counter(),"active_bits":Counter()})
    doc_rows = []
    unseen_docs = set()
    active_docs = set()
    for docid,genre,forms in documents_:
        ctx = Context()
        row = {"active":0,"active_bits":Counter()}
        counts["documents"] += 1
        counts["raw_characters"] += sum(map(len,forms))
        counts["inserted_newlines"] += max(len(forms)-1,0)
        for y in output_stream(forms):
            src = ctx.sources()
            p = ctx.prev
            base = model.base_p(genre,p,y)
            if not 0<base<=1:
                raise AssertionError("illegal base probability")
            k = keys(src,true_codes,shuffle_codes) if src is not None else None
            if src is not None:
                counts["active_symbols"] += 1
                genres[genre]["counts"]["active_symbols"] += 1
                active_docs.add(docid)
                row["active"] += 1
                if src not in model.seen_word_pairs:
                    counts["unseen_word_pair_active"] += 1
                    genres[genre]["counts"]["unseen_word_pair_active"] += 1
                    unseen_docs.add(docid)
                last_row = model.rows["LAST"][genre].get(src[1][-1])
                last_n = last_row.total() if last_row is not None else 0
                bucket = ("0" if last_n==0 else "1-4" if last_n<=4 else
                          "5-20" if last_n<=20 else "21+")
                sparse[bucket]["count"] += 1
                if y == EOS:
                    counts["active_EOS"] += 1
                elif 0xAC00 <= y <= 0xD7A3:
                    counts["active_Hangul"] += 1
                elif chr(y).isspace():
                    counts["active_whitespace"] += 1
                else:
                    counts["active_other"] += 1
            for arm in ARMS:
                key = None if k is None else (relation(src[1],src[0],true_codes) if arm=="SWAP" else k.get(arm))
                prob = model.arm_p(arm,genre,k["LAST"] if k else None,key,p,y,base)
                if not 0<prob<=1:
                    raise AssertionError("illegal output probability")
                loss = -math.log2(prob)
                total_bits[arm] += loss
                genres[genre]["bits"][arm] += loss
                if src is not None:
                    active_bits[arm] += loss
                    genres[genre]["active_bits"][arm] += loss
                    row["active_bits"][arm] += loss
                    sparse[bucket]["bits"][arm] += loss
                    if src not in model.seen_word_pairs:
                        unseen_bits[arm] += loss
            counts["output_symbols"] += 1
            genres[genre]["counts"]["output_symbols"] += 1
            ctx.observe(y)
        doc_rows.append(row)
    counts["active_documents"] = len(active_docs)
    counts["unseen_pair_documents"] = len(unseen_docs)
    ci = interval(doc_rows)
    denom = counts["output_symbols"]
    active = counts["active_symbols"]
    bpc = {arm:total_bits[arm]/denom for arm in ARMS}
    active_loss = {arm:active_bits[arm]/active if active else None for arm in ARMS}
    unseen_n = counts["unseen_word_pair_active"]
    unseen_loss = {arm:unseen_bits[arm]/unseen_n if unseen_n else None for arm in ARMS}
    sample = (active>=5000 and counts["active_documents"]>=30 and active/denom>=.10
              and counts["unseen_word_pair_active"]>=2000 and counts["unseen_pair_documents"]>=30)
    comparisons = {arm:active_loss[arm]-active_loss["TRUE"] if active else None
                   for arm in ARMS if arm!="TRUE"}
    full_gain = bpc["LAST"]-bpc["TRUE"]
    signal = (sample and all(gain>=.010 and ci[arm]["lower"]>0 for arm,gain in comparisons.items())
              and full_gain>=.002)
    status = ("INCONCLUSIVE_SAMPLE" if not sample else "RESIDUAL_RELATION_SIGNAL" if signal else
              "LIMITED_RESIDUAL_SIGNAL" if active and full_gain>0 and comparisons["LAST"]>0
              else "NO_RESIDUAL_GAIN_IN_SCOPE")
    return {"status":status,"counts":dict(counts),"bpc":bpc,
            "active_bits_per_symbol":active_loss,"unseen_pair_active_bits_per_symbol":unseen_loss,
            "active_control_minus_TRUE":comparisons,"LAST_minus_TRUE_full_bpc":full_gain,
            "document_bootstrap_95":ci,
            "by_last_fit_count":{name:{"count":sparse[name]["count"],
                                        "active_bits_per_symbol":{a:sparse[name]["bits"][a]/sparse[name]["count"]
                                                                  if sparse[name]["count"] else None for a in ARMS}}
                                 for name in ("0","1-4","5-20","21+")},
            "by_genre":{g:{"counts":dict(v["counts"]),"bpc":{a:v["bits"][a]/v["counts"]["output_symbols"] for a in ARMS},
                           "active_bits_per_symbol":{a:v["active_bits"][a]/v["counts"]["active_symbols"]
                                                     if v["counts"]["active_symbols"] else None for a in ARMS}}
                        for g,v in sorted(genres.items())}}


def model_hash(model):
    """Deterministic digest of every learned count and seen full-word pair."""
    h = hashlib.sha256()
    def add(record):
        h.update(json.dumps(record,ensure_ascii=False,separators=(",",":")).encode("utf8"))
        h.update(b"\n")
    for genre in sorted(model.global_count):
        add(["G",genre,sorted(model.global_count[genre].items())])
    for genre in sorted(model.bigram):
        for p,row in sorted(model.bigram[genre].items()):
            add(["B",genre,p,sorted(row.items())])
    for arm in sorted(TABLE_ARMS):
        for genre in sorted(model.rows[arm]):
            rows=model.rows[arm][genre]
            for key in sorted(rows,key=lambda x:json.dumps(x,ensure_ascii=False)):
                add(["R",arm,genre,key,sorted(rows[key].items())])
    for pair in sorted(model.seen_word_pairs):
        add(["PAIR",pair])
    add(["COUNTS",sorted(model.fit_counts.items())])
    return h.hexdigest()


def ledger_cost(model,all_codes):
    def nbytes(record):
        return len(json.dumps(record,ensure_ascii=False,separators=(",",":")).encode("utf8"))
    shared_entries=shared_bytes=0
    for genre in sorted(model.global_count):
        row=model.global_count[genre]
        shared_entries+=len(row)
        shared_bytes+=nbytes(["G",genre,sorted(row.items())])
    for genre in sorted(model.bigram):
        for p,row in sorted(model.bigram[genre].items()):
            shared_entries+=len(row)
            shared_bytes+=nbytes(["B",genre,p,sorted(row.items())])
    tables={}
    for arm in TABLE_ARMS:
        count=size=0
        for genre in sorted(model.rows[arm]):
            rows=model.rows[arm][genre]
            for key in sorted(rows,key=lambda x:json.dumps(x,ensure_ascii=False)):
                row=rows[key]
                count+=len(row)
                size+=nbytes(["R",arm,genre,key,sorted(row.items())])
        tables[arm]={"nonzero_output_counts":count,"compact_json_bytes":size}
    return {"shared_global_bigram":{"nonzero_output_counts":shared_entries,
                                     "compact_json_bytes":shared_bytes},
            "arm_tables":tables,
            "canonical_codebook_json_bytes":nbytes(all_codes)}


def main():
    lock = json.loads((HERE/"SOURCE_LOCK.json").read_text(encoding="utf8"))
    paths = {"source_sha256":SOURCE,"encoder_sha256":ENCODER,
             "b20_result_sha256":ROOT/"_glim_stream_relation_b20_20260930/RESULT.json",
             "contract_sha256":HERE/"CONTRACT.md","run_sha256":HERE/"run.py",
             "audit_sha256":HERE/"audit.py","watch_sha256":HERE/"watch.py"}
    for key,path in paths.items():
        if digest(path)!=lock[key]:
            raise RuntimeError("locked file changed: "+key)
    encoder = load_encoder()
    all_codes = [encoder.encode_syllable(chr(0xAC00+i)) for i in range(11172)]
    assert all(len(bits)==58 for bits in all_codes) and len(set(all_codes))==11172
    true_codes = {chr(0xAC00+i):all_codes[i] for i in range(11172)}
    indices = list(range(11172))
    random.Random(2020).shuffle(indices)
    shuffle_codes = {chr(0xAC00+i):all_codes[indices[i]] for i in range(11172)}
    model = Model()
    for _,_,genre,forms in documents("FIT"):
        model.fit_doc(genre,forms,true_codes,shuffle_codes)
    assert model.fit_counts["documents"] == 524
    mh=model_hash(model)
    (HERE/"MODEL_LOCK.json").write_text(json.dumps({"fit_model_sha256":mh,
           "statement":"FIT counts frozen before opening B-12 EVAL forms; B-10 HOLDOUT excluded"},indent=2),encoding="utf8")
    norms = {}
    for genre in ("newspaper","dialogue"):
        if not model.rows["TRUE"][genre]:
            raise AssertionError("no FIT relation rows")
        candidates = list(model.rows["TRUE"][genre])
        probes = [candidates[0], candidates[-1], candidates[len(candidates)//2]]
        lastkeys = list(model.rows["LAST"][genre])
        lexprobes=[lastkeys[0],lastkeys[-1],lastkeys[len(lastkeys)//2]]
        norms[genre] = [norm_check(model,genre,p,"TRUE",lastkey,key)
                        for p,lastkey,key in zip((ord(" "),ord("가"),BOS),lexprobes,probes)]
    result = evaluate(model,((did,genre,forms) for did,_,genre,forms in documents("EVAL")),true_codes,shuffle_codes)
    result.update({"experiment":"B-21","scope":"FIT_to_previously_exposed_EVAL_all_unicode_character_distribution",
                   "fit_counts":dict(model.fit_counts),
                   "fit_seen_word_pairs":len(model.seen_word_pairs),
                   "model_rows":{arm:{g:len(rows) for g,rows in model.rows[arm].items()} for arm in TABLE_ARMS},
                   "ledger_cost":ledger_cost(model,all_codes),
                   "normalization_checks":norms,
                   "fit_model_sha256":mh,
                   "claim_boundary":"previously exposed development EVAL; no independent JAMO ownership, full integrated model, total-cost or Transformer gain"})
    (HERE/"RESULT.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps({k:result[k] for k in ("status","fit_counts","counts","bpc","active_bits_per_symbol",
                                               "active_control_minus_TRUE","LAST_minus_TRUE_full_bpc")},ensure_ascii=False))


if __name__=="__main__":
    main()
