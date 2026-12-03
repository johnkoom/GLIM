"""Independent B-21 source extraction, state update, and hierarchical loss recount."""
import hashlib
import importlib.util
import json
import math
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import ijson

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ZIP = Path(r"D:\COPURS_말뭉치\NIKL_Korean_Multi-layered_Structural_Analysis_Corpus_2025_v1.0.zip")
EOS = 0x110000
BOS = 0x110001
U = 1112065
ARMS = ("LAST","TRUE","UNDIR","SWAP","SHUFFLE","OLDER","PAIR")
TRAINED = ("LAST","TRUE","UNDIR","SHUFFLE","OLDER","PAIR")


def hash_file(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1048576):
            h.update(chunk)
    return h.hexdigest()


def group(docid):
    b10 = hashlib.sha256(("GLIM-B10:"+docid).encode()).digest()[0] % 5
    b12 = hashlib.sha256(("GLIM-B12:"+docid).encode()).digest()[0] % 5
    if b10 == 0:
        return None
    return "FIT" if b12 in (2,3,4) else "EVAL" if b12 == 0 else None


def extract(want):
    """Build only the requested document partition; EVAL pass follows model lock."""
    with zipfile.ZipFile(ZIP) as archive:
        for member,genre in (("NXML2502512313.json","newspaper"),
                             ("SXML2502512312.json","dialogue")):
            with archive.open(member) as source:
                leading = []
                builder = None
                take = None
                for path,event,value in ijson.parse(source):
                    if path == "document.item" and event == "start_map":
                        leading = [(event,value)]
                        builder = None
                        take = None
                        continue
                    if take is None and leading:
                        leading.append((event,value))
                        if path == "document.item.id" and event == "string":
                            take = group(value) if group(value)==want else None
                            if take:
                                builder = ijson.common.ObjectBuilder()
                                for e,v in leading:
                                    builder.event(e,v)
                            leading = []
                        continue
                    if take:
                        builder.event(event,value)
                    if path == "document.item" and event == "end_map":
                        if take:
                            document = builder.value
                            yield document["id"],take,genre,[s["form"] for s in document.get("sentence",[])]
                        take = None
                        builder = None


def encoder_codes():
    spec = importlib.util.spec_from_file_location("b20_ref_encoder",ROOT/"glim_encoder.py")
    enc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(enc)
    chars = [chr(x) for x in range(0xAC00,0xD7A4)]
    values = [enc.encode_syllable(c) for c in chars]
    perm = list(range(11172))
    random.Random(2020).shuffle(perm)
    return dict(zip(chars,values)),{chars[i]:values[perm[i]] for i in range(11172)}


def relation(old,new,book):
    a,b = book[old[-1]],book[new[-1]]
    return (int(a[35:40],2)>0,int(b[35:40],2)>0,
            a[:21]==b[:21],a[21:35]==b[21:35],a[35:]==b[35:],
            (int(a[5:21],2)&int(b[5:21],2))>0,
            (int(a[25:35],2)&int(b[25:35],2))>0,
            (int(a[40:58],2)&int(b[40:58],2))>0)


def feature_set(pair,true,shuffled):
    older,newer = pair
    ordered = relation(older,newer,true)
    reverse = relation(newer,older,true)
    return {"TRUE":ordered,"UNDIR":tuple(sorted(ordered[:2]))+ordered[2:],
            "SWAP":reverse,"SHUFFLE":relation(older,newer,shuffled),
            "LAST":newer[-1],"OLDER":older[-1],
            "PAIR":(older[-1],newer[-1])}


def cleaned(token):
    i = len(token)
    while i and not ("가" <= token[i-1] <= "힣"):
        i -= 1
    candidate = token[:i]
    return candidate if candidate and re.fullmatch(r"[가-힣]+",candidate) else None


class Scanner:
    def __init__(self):
        self.previous = BOS
        self.buffer = []
        self.history = []

    def pair(self):
        if self.previous < 0x110000 and chr(self.previous).isspace() and len(self.history)>=2:
            return self.history[-2],self.history[-1]
        return None

    def push(self,y):
        if y != EOS:
            c = chr(y)
            if c.isspace():
                if self.buffer:
                    word = cleaned("".join(self.buffer))
                    if word:
                        self.history.append(word)
                        if len(self.history)>2:
                            self.history.pop(0)
                    self.buffer = []
            else:
                self.buffer.append(c)
        self.previous = y


def symbols(forms):
    text = "\n".join(forms)
    for char in text:
        y = ord(char)
        if 0xD800 <= y <= 0xDFFF:
            raise AssertionError("surrogate in source")
        yield y
    yield EOS


class Reference:
    def __init__(self):
        self.g = defaultdict(Counter)
        self.b = defaultdict(Counter)
        self.cells = defaultdict(Counter)
        self.pairs = set()
        self.fit = Counter()

    def record(self,genre,p,y,pair,features):
        self.g[genre][y] += 1
        self.b[(genre,p)][y] += 1
        self.fit["output_symbols"] += 1
        if pair is not None:
            self.fit["active_symbols"] += 1
            self.pairs.add(pair)
            for arm in TRAINED:
                self.cells[(arm,genre,features[arm])][y] += 1

    def basic(self,genre,p,y):
        global_row = self.g[genre]
        global_p = (global_row[y]+1000/U)/(sum(global_row.values())+1000)
        row = self.b.get((genre,p))
        return ((row[y] if row else 0)+50*global_p)/((sum(row.values()) if row else 0)+50)

    def prediction(self,arm,genre,p,last_key,key,y,basic):
        if key is None:
            return basic
        last = self.cells.get(("LAST",genre,last_key))
        nl = sum(last.values()) if last else 0
        cl = last[y] if last else 0
        if arm == "LAST":
            prior = basic
        else:
            table = "TRUE" if arm == "SWAP" else arm
            row = self.cells.get((table,genre,key))
            nr = sum(row.values()) if row else 0
            cr = row[y] if row else 0
            prior = (cr+64*basic)/(nr+64)
        return .75*basic+.25*(cl+64*prior)/(nl+64)


def fit_rows(data,model,true,shuffled):
    for _,genre,forms in data:
        model.fit["documents"] += 1
        model.fit["raw_characters"] += sum(len(form) for form in forms)
        model.fit["inserted_newlines"] += max(len(forms)-1,0)
        state = Scanner()
        for y in symbols(forms):
            pair = state.pair()
            feats = feature_set(pair,true,shuffled) if pair else None
            model.record(genre,state.previous,y,pair,feats)
            state.push(y)


def audit_score(data,model,true,shuffled):
    counts = Counter()
    full_loss = Counter()
    active_loss = Counter()
    unseen_loss = Counter()
    frequency_layers = defaultdict(lambda:{"n":0,"loss":Counter()})
    by_genre = defaultdict(lambda:{"n":Counter(),"full":Counter(),"active":Counter()})
    doc_rows = []
    activated = set()
    unseen_docs = set()
    for docid,genre,forms in data:
        counts["documents"] += 1
        counts["raw_characters"] += sum(len(form) for form in forms)
        counts["inserted_newlines"] += max(len(forms)-1,0)
        doc_active = Counter()
        active_n = 0
        state = Scanner()
        for y in symbols(forms):
            pair = state.pair()
            feats = feature_set(pair,true,shuffled) if pair else None
            p = state.previous
            base = model.basic(genre,p,y)
            is_active = pair is not None
            is_unseen = is_active and pair not in model.pairs
            counts["output_symbols"] += 1
            by_genre[genre]["n"]["output_symbols"] += 1
            if is_active:
                counts["active_symbols"] += 1
                by_genre[genre]["n"]["active_symbols"] += 1
                active_n += 1
                activated.add(docid)
                if is_unseen:
                    counts["unseen_word_pair_active"] += 1
                    by_genre[genre]["n"]["unseen_word_pair_active"] += 1
                    unseen_docs.add(docid)
                last_cell=model.cells.get(("LAST",genre,feats["LAST"]))
                last_n=sum(last_cell.values()) if last_cell else 0
                band=("0" if last_n==0 else "1-4" if last_n<=4 else
                      "5-20" if last_n<=20 else "21+")
                frequency_layers[band]["n"]+=1
                if y == EOS:
                    counts["active_EOS"] += 1
                elif 0xAC00 <= y <= 0xD7A3:
                    counts["active_Hangul"] += 1
                elif chr(y).isspace():
                    counts["active_whitespace"] += 1
                else:
                    counts["active_other"] += 1
            for arm in ARMS:
                key = feats.get(arm) if feats else None
                probability = model.prediction(arm,genre,p,feats["LAST"] if feats else None,key,y,base)
                assert 0 < probability <= 1
                bits = -math.log2(probability)
                full_loss[arm] += bits
                by_genre[genre]["full"][arm] += bits
                if is_active:
                    active_loss[arm] += bits
                    by_genre[genre]["active"][arm] += bits
                    doc_active[arm] += bits
                    frequency_layers[band]["loss"][arm] += bits
                    if is_unseen:
                        unseen_loss[arm] += bits
            state.push(y)
        doc_rows.append((active_n,doc_active))
    counts["active_documents"] = len(activated)
    counts["unseen_pair_documents"] = len(unseen_docs)
    rng = random.Random(2121)
    ci = {a:[] for a in ARMS if a!="TRUE"}
    for _ in range(1000):
        sample = [doc_rows[rng.randrange(len(doc_rows))] for _ in doc_rows]
        n = sum(row[0] for row in sample)
        if n == 0:
            ci = {a:None for a in ci}
            break
        for arm in ci:
            ci[arm].append(sum(row[1][arm]-row[1]["TRUE"] for row in sample)/n)
    ci = {a:({"lower":sorted(v)[24],"upper":sorted(v)[974]} if v is not None
             else {"lower":None,"upper":None}) for a,v in ci.items()}
    active = counts["active_symbols"]
    output = counts["output_symbols"]
    bp = {a:full_loss[a]/output for a in ARMS}
    al = {a:active_loss[a]/active if active else None for a in ARMS}
    unseen_n = counts["unseen_word_pair_active"]
    ul = {a:unseen_loss[a]/unseen_n if unseen_n else None for a in ARMS}
    diff = {a:al[a]-al["TRUE"] if active else None for a in ARMS if a!="TRUE"}
    full_gain = bp["LAST"]-bp["TRUE"]
    enough = (active>=5000 and counts["active_documents"]>=30 and active/output>=.10
              and counts["unseen_word_pair_active"]>=2000 and counts["unseen_pair_documents"]>=30)
    signal = (enough and all(v>=.010 and ci[a]["lower"]>0 for a,v in diff.items()) and full_gain>=.002)
    status = ("INCONCLUSIVE_SAMPLE" if not enough else "RESIDUAL_RELATION_SIGNAL" if signal else
              "LIMITED_RESIDUAL_SIGNAL" if active and full_gain>0 and diff["LAST"]>0
              else "NO_RESIDUAL_GAIN_IN_SCOPE")
    genres = {g:{"counts":dict(v["n"]),
                 "bpc":{a:v["full"][a]/v["n"]["output_symbols"] for a in ARMS},
                 "active_bits_per_symbol":{a:v["active"][a]/v["n"]["active_symbols"]
                                           if v["n"]["active_symbols"] else None for a in ARMS}}
              for g,v in sorted(by_genre.items())}
    return {"status":status,"counts":dict(counts),"bpc":bp,"active_bits_per_symbol":al,
            "unseen_pair_active_bits_per_symbol":ul,"active_control_minus_TRUE":diff,
            "LAST_minus_TRUE_full_bpc":full_gain,"document_bootstrap_95":ci,"by_genre":genres,
            "by_last_fit_count":{name:{"count":frequency_layers[name]["n"],
                                       "active_bits_per_symbol":{a:frequency_layers[name]["loss"][a]/frequency_layers[name]["n"]
                                                                 if frequency_layers[name]["n"] else None for a in ARMS}}
                                 for name in ("0","1-4","5-20","21+")}}


def independent_normalization(model,genre,p,last_key,key):
    """Enumerate all nonzero-count outputs and account for the uniform tail."""
    g = model.g[genre]
    b = model.b.get((genre,p),Counter())
    r = model.cells.get(("TRUE",genre,key),Counter())
    l = model.cells.get(("LAST",genre,last_key),Counter())
    support = set(g) | set(b) | set(r) | set(l)
    observed_mass = sum(model.prediction("TRUE",genre,p,last_key,key,y,model.basic(genre,p,y))
                        for y in support)
    g0 = (1000/U)/(sum(g.values())+1000)
    b0 = 50*g0/(sum(b.values())+50)
    r0 = 64*b0/(sum(r.values())+64)
    l0 = 64*r0/(sum(l.values())+64)
    return observed_mass+(U-len(support))*(.75*b0+.25*l0)


def reference_model_hash(model):
    h=hashlib.sha256()
    def put(value):
        h.update(json.dumps(value,ensure_ascii=False,separators=(",",":")).encode("utf8"))
        h.update(b"\n")
    for genre in sorted(model.g):
        put(["G",genre,sorted(model.g[genre].items())])
    for genre in sorted(model.g):
        for p in sorted(p for g,p in model.b if g==genre):
            put(["B",genre,p,sorted(model.b[(genre,p)].items())])
    for arm in sorted(TRAINED):
        for genre in sorted(model.g):
            keys=[key for name,g,key in model.cells if name==arm and g==genre]
            for key in sorted(keys,key=lambda x:json.dumps(x,ensure_ascii=False)):
                put(["R",arm,genre,key,sorted(model.cells[(arm,genre,key)].items())])
    for pair in sorted(model.pairs):
        put(["PAIR",pair])
    put(["COUNTS",sorted(model.fit.items())])
    return h.hexdigest()


def audit_ledger_cost(model,true):
    def size(record):
        return len(json.dumps(record,ensure_ascii=False,separators=(",",":")).encode("utf8"))
    n=bytes_=0
    for genre in sorted(model.g):
        row=model.g[genre]
        n+=len(row)
        bytes_+=size(["G",genre,sorted(row.items())])
    for genre in sorted(model.g):
        for p in sorted(p for g,p in model.b if g==genre):
            row=model.b[(genre,p)]
            n+=len(row)
            bytes_+=size(["B",genre,p,sorted(row.items())])
    tables={}
    for arm in TRAINED:
        c=s=0
        for genre in sorted(model.g):
            keys=[key for name,g,key in model.cells if name==arm and g==genre]
            for key in sorted(keys,key=lambda x:json.dumps(x,ensure_ascii=False)):
                row=model.cells[(arm,genre,key)]
                c+=len(row)
                s+=size(["R",arm,genre,key,sorted(row.items())])
        tables[arm]={"nonzero_output_counts":c,"compact_json_bytes":s}
    codes=[true[chr(0xAC00+i)] for i in range(11172)]
    return {"shared_global_bigram":{"nonzero_output_counts":n,
                                     "compact_json_bytes":bytes_},
            "arm_tables":tables,"canonical_codebook_json_bytes":size(codes)}


def same(a,b):
    if isinstance(a,dict):
        return isinstance(b,dict) and set(a)==set(b) and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,(int,float)) and not isinstance(a,bool):
        return isinstance(b,(int,float)) and math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-9)
    return a==b


def main():
    locked = json.loads((HERE/"SOURCE_LOCK.json").read_text(encoding="utf8"))
    paths = {"source_sha256":ZIP,"encoder_sha256":ROOT/"glim_encoder.py",
             "b20_result_sha256":ROOT/"_glim_stream_relation_b20_20260930/RESULT.json",
             "contract_sha256":HERE/"CONTRACT.md","run_sha256":HERE/"run.py",
             "audit_sha256":HERE/"audit.py","watch_sha256":HERE/"watch.py"}
    hashes = {key:hash_file(path)==locked[key] for key,path in paths.items()}
    fit=[(did,genre,forms) for did,_,genre,forms in extract("FIT")]
    true,shuffled=encoder_codes()
    model=Reference()
    fit_rows(fit,model,true,shuffled)
    model_digest=reference_model_hash(model)
    recorded_model=json.loads((HERE/"MODEL_LOCK.json").read_text(encoding="utf8"))
    calculated=audit_score(((did,genre,forms) for did,_,genre,forms in extract("EVAL")),model,true,shuffled)
    expected=json.loads((HERE/"RESULT.json").read_text(encoding="utf8"))
    keys=("status","counts","bpc","active_bits_per_symbol",
          "unseen_pair_active_bits_per_symbol","active_control_minus_TRUE",
          "LAST_minus_TRUE_full_bpc","document_bootstrap_95","by_genre","by_last_fit_count")
    checks={k:same(calculated[k],expected[k]) for k in keys}
    checks["fit_counts"]=same(dict(model.fit),expected["fit_counts"])
    checks["fit_seen_word_pairs"]=len(model.pairs)==expected["fit_seen_word_pairs"]
    checks["fit_model_lock"]=(model_digest==recorded_model["fit_model_sha256"]==expected["fit_model_sha256"])
    rows={arm:{g:sum(k[0]==arm and k[1]==g for k in model.cells) for g in ("newspaper","dialogue")}
          for arm in TRAINED}
    checks["model_rows"]=same(rows,expected["model_rows"])
    checks["ledger_cost"]=same(audit_ledger_cost(model,true),expected["ledger_cost"])
    normalization={}
    for genre in ("newspaper","dialogue"):
        candidates=[k[2] for k in model.cells if k[0]=="TRUE" and k[1]==genre]
        probes=[candidates[0],candidates[-1],candidates[len(candidates)//2]]
        last=[k[2] for k in model.cells if k[0]=="LAST" and k[1]==genre]
        lexprobes=[last[0],last[-1],last[len(last)//2]]
        normalization[genre]=[independent_normalization(model,genre,p,lastkey,key)
                              for p,lastkey,key in zip((ord(" "),ord("가"),BOS),lexprobes,probes)]
    checks["normalization"]=(same(normalization,expected["normalization_checks"])
                              and all(abs(v-1)<1e-9 for values in normalization.values() for v in values))
    verdict={"status":"PASS" if all(hashes.values()) and all(checks.values()) else "FAIL",
             "hashes":hashes,"independent_recount":checks}
    (HERE/"AUDIT.json").write_text(json.dumps(verdict,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps(verdict,ensure_ascii=False))
    if verdict["status"]!="PASS":
        raise AssertionError("B-21 independent audit mismatch")


if __name__=="__main__":
    main()
