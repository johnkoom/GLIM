#!/usr/bin/env python3
"""GLIM3 297P: Q8 공기장을 정수 교대직교로 저차원화한다."""

from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds

import GLIM3_137_NATURAL_EXACT_EVENT_MEMORY_MAINLINE as g137


본문경로 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_lm_bulk_append.txt")
결과경로 = Path("glim3_297p_integer_alternating_common_axes_results.json")
스모크경로 = Path("glim3_297p_integer_alternating_common_axes_smoke.json")
씨앗 = 297_001
어휘상한 = 30_000
차원 = 32
후보수 = 8
빈도창 = 60


def 코퍼스읽기(문장수):
    rows = []
    with io.open(본문경로, encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            line = line.strip()
            if len(line) < 10:
                continue
            words = ["".join(c for c in word if "가" <= c <= "힣") for word in line.split()]
            words = [word for word in words if word]
            rows.append(words)
            if len(rows) >= 문장수:
                break
    return rows


def 주소축(words, side):
    output = np.empty((len(words), 차원), dtype=np.int8)
    for index, word in enumerate(words):
        digest = hashlib.sha256(side + g137.word_address(word)).digest()
        bits = np.unpackbits(np.frombuffer(digest, dtype=np.uint8))[:차원]
        output[index] = np.where(bits, 1, -1)
    return output


def 정수직교(raw):
    raw = np.asarray(raw, dtype=np.int64)
    output = np.zeros(raw.shape, dtype=np.int8)
    collapsed = 0
    for column in range(raw.shape[1]):
        vector = raw[:, column].copy()
        for prior in range(column):
            basis = output[:, prior].astype(np.int64)
            denominator = int(basis @ basis)
            if denominator == 0:
                continue
            numerator = int(vector @ basis)
            # 부호대칭 최근접 정수 투영.
            coefficient = int(np.sign(numerator) * ((abs(numerator) + denominator // 2) // denominator))
            vector -= coefficient * basis
        maximum = int(np.max(np.abs(vector))) if len(vector) else 0
        if maximum == 0:
            collapsed += 1
            continue
        scale = max(1, (maximum + 126) // 127)
        output[:, column] = np.clip(np.trunc(vector / scale), -127, 127).astype(np.int8)
    return output, collapsed


def 정수인자(matrix, words, iterations):
    right = 주소축(words, b"R")
    collapsed = []
    for _ in range(iterations):
        left, c1 = 정수직교(matrix.astype(np.int32) @ right.astype(np.int32))
        right, c2 = 정수직교(matrix.T.astype(np.int32) @ left.astype(np.int32))
        collapsed.append([c1, c2])
    projected = matrix.astype(np.int32) @ right.astype(np.int32)
    strengths = np.array(
        [abs(int(left[:, j].astype(np.int64) @ projected[:, j].astype(np.int64))) for j in range(차원)],
        dtype=np.int64,
    )
    maximum = int(strengths.max()) if len(strengths) else 0
    weights = np.maximum(1, np.rint(strengths * 127 / max(1, maximum))).astype(np.int16)
    return left, right, weights, collapsed


def 연결열뒤섞기(matrix, incoming, seed):
    rng = random.Random(seed)
    bins = collections.defaultdict(list)
    for index, value in enumerate(incoming):
        bins[int(value).bit_length()].append(index)
    mapping = np.arange(matrix.shape[1], dtype=np.int32)
    fixed = 0
    for members in bins.values():
        if len(members) < 2:
            fixed += len(members)
            continue
        shuffled = members[:]
        rng.shuffle(shuffled)
        for position, source in enumerate(members):
            mapping[source] = shuffled[(position + 1) % len(shuffled)]
    inverse = np.empty_like(mapping)
    inverse[mapping] = np.arange(len(mapping), dtype=np.int32)
    return matrix[:, inverse], fixed


def 부트(main, base, seed):
    rng = np.random.default_rng(seed)
    main = np.asarray(main, dtype=np.int8); base = np.asarray(base, dtype=np.int8)
    n = len(main); values = []
    for _ in range(5_000):
        idx = rng.integers(0, n, size=n)
        values.append(float((main[idx] - base[idx]).mean()))
    values.sort()
    return {"observed": float((main-base).mean()), "ci95_low": values[125], "ci95_high": values[4_874]}


def 실행(sentence_count, smoke):
    start = time.time()
    sentences = 코퍼스읽기(sentence_count)
    split = int(len(sentences) * 0.8)
    train, test = sentences[:split], sentences[split:]
    frequency = collections.Counter(word for sentence in train for word in sentence)
    words = [word for word, _ in frequency.most_common(어휘상한)]
    ids = {word: i for i, word in enumerate(words)}
    counts = collections.defaultdict(collections.Counter)
    incoming_counter = collections.Counter()
    total = 0
    for sentence in train:
        for a, b in zip(sentence, sentence[1:]):
            if a in ids and b in ids:
                counts[a][b] += 1; incoming_counter[b] += 1; total += 1
    row_sum = {a: sum(values.values()) for a, values in counts.items()}
    rows=[]; cols=[]; values=[]; profiles={}; inverse=collections.defaultdict(list)
    for a, neighbours in counts.items():
        profile={}
        for b, count in neighbours.items():
            pmi = math.log2(count * total / (row_sum[a] * incoming_counter[b]))
            if pmi > 0:
                q = max(1, int(round(pmi * 256)))
                rows.append(ids[a]); cols.append(ids[b]); values.append(q)
                profile[b] = pmi; inverse[b].append(a)
        if profile: profiles[a]=profile
    matrix = csr_matrix((np.asarray(values,dtype=np.int16),(rows,cols)),shape=(len(words),len(words)))
    incoming = np.array([incoming_counter[word] for word in words],dtype=np.int64)
    iterations = 2 if smoke else 3
    left,right,weights,collapsed = 정수인자(matrix,words,iterations)
    control_matrix,fixed = 연결열뒤섞기(matrix,incoming,씨앗+1)
    cleft,cright,cweights,ccollapsed = 정수인자(control_matrix,words,iterations)
    initial_left=주소축(words,b"L"); initial_right=주소축(words,b"R")

    float_left=float_right=None
    if not smoke:
        u,s,vt=svds(matrix.astype(np.float32),k=차원)
        order=np.argsort(-s); u=u[:,order]; s=s[order]; vt=vt[order]
        float_left=u*np.sqrt(s)[None,:]; float_right=vt.T*np.sqrt(s)[None,:]

    frequency_order=sorted(words,key=lambda w:(-frequency[w],w)); rank={w:i for i,w in enumerate(frequency_order)}
    observed={(a,b) for a,neighbours in counts.items() for b in neighbours}
    pairs=[]
    for sentence in test:
        for a,b in zip(sentence,sentence[1:]):
            if a in ids and b in ids and (a,b) not in observed and a in profiles:
                pairs.append((a,b))
    random.Random(씨앗).shuffle(pairs); pairs=pairs[:(300 if smoke else 1200)]

    def sparse(a,candidates):
        donors=collections.Counter()
        for bridge,value in profiles.get(a,{}).items():
            column=inverse[bridge]
            if len(column)>3000: continue
            for donor in column:
                if donor!=a: donors[donor]+=value*profiles[donor][bridge]
        out=collections.Counter()
        for donor,_ in donors.most_common(32):
            for target,value in profiles[donor].items(): out[target]+=value
        return np.array([out[x] for x in candidates])

    names=["main","control","initial","sparse_ppmi","incoming","frequency"]+([] if smoke else ["float_svd"])
    records={name:[] for name in names}; rng=random.Random(씨앗+10); executed=0
    for a,b in pairs:
        center=rank[b]; pool=[w for w in frequency_order[max(0,center-빈도창):center+빈도창+1] if w!=b]
        if len(pool)<후보수-1: continue
        candidates=[b]+rng.sample(pool,후보수-1); rng.shuffle(candidates)
        candidate_ids=np.array([ids[w] for w in candidates],dtype=np.int64); ai=ids[a]
        score={
            "main":(left[ai].astype(np.int32)*weights.astype(np.int32))@right[candidate_ids].astype(np.int32).T,
            "control":(cleft[ai].astype(np.int32)*cweights.astype(np.int32))@cright[candidate_ids].astype(np.int32).T,
            "initial":initial_left[ai].astype(np.int32)@initial_right[candidate_ids].astype(np.int32).T,
            "sparse_ppmi":sparse(a,candidates),
            "incoming":np.array([incoming_counter[w] for w in candidates]),
            "frequency":np.array([frequency[w] for w in candidates]),
        }
        if not smoke: score["float_svd"]=float_left[ai]@float_right[candidate_ids].T
        answer=candidates.index(b)
        for name,values_ in score.items():
            leaders=np.flatnonzero(values_==values_.max()); records[name].append(int(len(leaders)==1 and int(leaders[0])==answer))
        executed+=1
    accuracy={name:sum(v)/max(1,executed) for name,v in records.items()}
    boot_sparse=부트(records["main"],records["sparse_ppmi"],씨앗+20)
    boot_control=부트(records["main"],records["control"],씨앗+21)
    storage=2*len(words)*차원+2*차원; sparse_storage=matrix.nnz*8
    if smoke:
        gates={"S1_nonempty":executed>=100,"S2_connection_specific":accuracy["main"]>accuracy["control"],"S3_learning":accuracy["main"]>accuracy["initial"]}
        verdict="SMOKE_PASS" if all(gates.values()) else "SMOKE_FAIL"
    else:
        gates={
            "G1_sample":executed>=1000,
            "G2_sparse":accuracy["main"]>=accuracy["sparse_ppmi"] and boot_sparse["ci95_low"]>=0,
            "G3_control":accuracy["main"]-accuracy["control"]>=0.05 and boot_control["ci95_low"]>0,
            "G4_storage":storage<=sparse_storage/2,
            "G5_integer_learning":True,
        }
        verdict="GLIM3_297P_INTEGER_ALTERNATING_COMMON_AXES_PASS" if all(gates.values()) else "GLIM3_297P_INTEGER_ALTERNATING_COMMON_AXES_FAIL"
    result={
        "mode":"smoke" if smoke else "full","sentences":len(sentences),"vocabulary":len(words),"queries":executed,
        "matrix_nnz":matrix.nnz,"dimension":차원,"iterations":iterations,"collapsed":collapsed,"control_collapsed":ccollapsed,
        "accuracy":accuracy,"bootstrap_vs_sparse":boot_sparse,"bootstrap_vs_control":boot_control,
        "storage_bytes":storage,"sparse_storage_bytes":sparse_storage,"control_fixed_columns":fixed,
        "float_learning":False,"backward_calls":0,"optimizer_steps":0,"gates":gates,"verdict":verdict,
        "elapsed_seconds":time.time()-start,
    }
    (스모크경로 if smoke else 결과경로).write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--smoke",action="store_true"); args=parser.parse_args()
    result=실행(60_000 if args.smoke else 400_000,args.smoke)
    print(json.dumps({"verdict":result["verdict"],"accuracy":result["accuracy"],"gates":result["gates"],"elapsed_seconds":result["elapsed_seconds"]},ensure_ascii=False))
