#!/usr/bin/env python3
"""GLIM3 319Q: 교차절반 잔차감소 때만 새 이진 관계인자를 모집한다."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds

import GLIM3_137_NATURAL_EXACT_EVENT_MEMORY_MAINLINE as g137
import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
import GLIM3_271P_DONOR_RELIABILITY_LOCAL_LEARNING as g271
import GLIM3_297P_INTEGER_ALTERNATING_COMMON_AXES as g297


카드 = Path("GLIM3_319Q_잔차모집_이진관계인자카드.md")
결과 = Path("glim3_319q_residual_recruited_binary_relation_factors_results.json")
스모크결과 = Path("glim3_319q_actual_type_smoke_results.json")
씨앗 = 319_001
어휘상한 = 30_000
후보수 = 8
빈도창 = 60
인자상한 = 32
교대횟수 = 4
시작수 = 3


def 파일해시(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def 자료읽기(count):
    raw = g297.코퍼스읽기(count)
    seen = set()
    rows = []
    for words in raw:
        text = " ".join(words)
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        rows.append((digest, words))
    split = int(len(rows) * .8)
    return rows[:split], rows[split:], len(raw) - len(rows)


def 어휘(train):
    frequency = collections.Counter(word for _digest, words in train for word in words)
    words = [word for word, _count in frequency.most_common(어휘상한)]
    ids = {word:index for index,word in enumerate(words)}
    addresses = [g137.word_address(word) for word in words]
    return words, ids, addresses, frequency


def 간선(rows, ids):
    counter = collections.Counter()
    for _digest, words in rows:
        for source, target in zip(words, words[1:]):
            if source in ids and target in ids:
                counter[(ids[source], ids[target])] += 1
    return counter


def 빈도전단사(incoming, seed):
    bins = collections.defaultdict(list)
    for index, value in enumerate(incoming):
        bins[int(value).bit_length()].append(index)
    mapping = np.arange(len(incoming), dtype=np.int32)
    rng = random.Random(seed)
    fixed = 0
    for members in bins.values():
        if len(members) < 2:
            fixed += len(members)
            continue
        shuffled = members[:]
        rng.shuffle(shuffled)
        for position, source in enumerate(members):
            mapping[source] = shuffled[(position + 1) % len(shuffled)]
    return mapping, fixed


def 표본(edge_counter, incoming, vocab_size, seed):
    observed = set(edge_counter)
    bins = collections.defaultdict(list)
    for index, value in enumerate(incoming):
        bins[int(value).bit_length()].append(index)
    src, positive, negative, mass = [], [], [], []
    for (source, target), count in sorted(edge_counter.items()):
        members = bins[int(incoming[target]).bit_length()]
        if len(members) < 2:
            continue
        digest = hashlib.sha256(f"{seed}|{source}|{target}".encode()).digest()
        start = int.from_bytes(digest[:4], "little") % len(members)
        chosen = None
        for offset in range(1, len(members) + 1):
            candidate = members[(start + offset) % len(members)]
            if candidate != target and (source, candidate) not in observed:
                chosen = candidate
                break
        if chosen is None:
            continue
        src.append(source); positive.append(target); negative.append(chosen); mass.append(count)
    src = np.asarray(src, dtype=np.int32)
    positive = np.asarray(positive, dtype=np.int32)
    negative = np.asarray(negative, dtype=np.int32)
    mass = np.asarray(mass, dtype=np.float64)
    return {
        "source": np.concatenate((src, src)),
        "target": np.concatenate((positive, negative)),
        "label": np.concatenate((np.ones(len(src), dtype=np.int8),
                                  -np.ones(len(src), dtype=np.int8))),
        "mass": np.concatenate((mass, mass)),
        "pairs": len(src),
        "vocab_size": vocab_size,
    }


def 해시부호(addresses, side, factor, start):
    output = np.empty(len(addresses), dtype=np.int8)
    prefix = side + factor.to_bytes(2,"little") + start.to_bytes(1,"little")
    for index, address in enumerate(addresses):
        output[index] = 1 if hashlib.sha256(prefix + address).digest()[0] & 1 else -1
    return output


def 손실(sample, margin):
    values = np.logaddexp(0.0, -sample["label"].astype(np.float64) * margin)
    return float(np.average(values, weights=sample["mass"]))


def 새인자(sample, margin, addresses, factor):
    exponent = -sample["label"].astype(np.float64) * margin
    exponent -= exponent.max()
    weights = sample["mass"] * np.exp(exponent)
    weighted_label = weights * sample["label"]
    best = None
    for start in range(시작수):
        right = 해시부호(addresses, b"R", factor, start)
        left_zero = 해시부호(addresses, b"L", factor, start)
        right_zero = right.copy()
        for _ in range(교대횟수):
            vote_left = np.bincount(
                sample["source"],
                weights=weighted_label * right[sample["target"]],
                minlength=len(addresses),
            )
            left = np.where(vote_left > 0, 1,
                    np.where(vote_left < 0, -1, left_zero)).astype(np.int8)
            vote_right = np.bincount(
                sample["target"],
                weights=weighted_label * left[sample["source"]],
                minlength=len(addresses),
            )
            right = np.where(vote_right > 0, 1,
                     np.where(vote_right < 0, -1, right_zero)).astype(np.int8)
        h = left[sample["source"]] * right[sample["target"]]
        edge = float(np.sum(weighted_label * h) / np.sum(weights))
        if edge < 0:
            right = -right
            h = -h
            edge = -edge
        row = (edge, -start, left, right, h)
        if best is None or row[:2] > best[:2]:
            best = row
    edge, neg_start, left, right, h = best
    clipped = min(max(edge, 1e-9), 1 - 1e-9)
    alpha = 0.5 * math.log((1 + clipped) / (1 - clipped))
    return left, right, alpha, edge, int(-neg_start), h


def 모집(build, validate, addresses, cap=인자상한):
    build_margin = np.zeros(len(build["label"]), dtype=np.float64)
    valid_margin = np.zeros(len(validate["label"]), dtype=np.float64)
    factors = []
    history = []
    for factor in range(cap):
        left, right, alpha, edge, start, h_build = 새인자(
            build, build_margin, addresses, factor
        )
        h_valid = left[validate["source"]] * right[validate["target"]]
        valid_edge = float(np.average(
            validate["label"].astype(np.float64) * h_valid,
            weights=validate["mass"],
        ))
        shared_edge = min(edge, valid_edge)
        if shared_edge > 0:
            clipped = min(shared_edge, 1 - 1e-9)
            shared_alpha = 0.5 * math.log((1 + clipped) / (1 - clipped))
        else:
            shared_alpha = 0.0
        before = 손실(validate, valid_margin)
        after = 손실(validate, valid_margin + shared_alpha * h_valid)
        accepted = shared_alpha > 0 and after < before - 1e-12
        history.append({"factor":factor, "train_edge":edge, "validation_edge":valid_edge,
                        "train_alpha":alpha, "shared_alpha":shared_alpha,
                        "validation_before":before,
                        "validation_after":after, "start":start, "accepted":accepted})
        if not accepted:
            break
        build_margin += shared_alpha * h_build
        valid_margin += shared_alpha * h_valid
        factors.append((left, right, max(1, int(round(shared_alpha * 256)))))
    return factors, history


def 고정개수학습(sample, addresses, count):
    margin = np.zeros(len(sample["label"]), dtype=np.float64)
    factors = []
    history = []
    for factor in range(count):
        left,right,alpha,edge,start,h = 새인자(sample,margin,addresses,factor)
        if edge <= 0:
            break
        margin += alpha*h
        factors.append((left,right,max(1,int(round(alpha*256)))))
        history.append({"factor":factor,"edge":edge,"alpha":alpha,"start":start})
    return factors, history


def 점수(factors, source, candidates):
    if not factors:
        return np.zeros(len(candidates), dtype=np.int64)
    output = np.zeros(len(candidates), dtype=np.int64)
    for left,right,weight in factors:
        output += int(left[source]) * right[candidates].astype(np.int64) * int(weight)
    return output


def 초기점수(addresses, count, source, candidates):
    output = np.zeros(len(candidates), dtype=np.int64)
    for factor in range(count):
        left = 해시부호(addresses,b"IL",factor,0)
        right = 해시부호(addresses,b"IR",factor,0)
        output += int(left[source]) * right[candidates]
    return output


def 유일정답(values, answer):
    leaders = np.flatnonzero(values == values.max())
    return int(len(leaders)==1 and int(leaders[0])==answer), (
        int(leaders[0]) if len(leaders)==1 else -1
    )


def 실행(sentence_count, smoke):
    started = time.perf_counter()
    train, test, duplicates = 자료읽기(sentence_count)
    words, ids, addresses, frequency = 어휘(train)
    if any(g137.restore_word(address) != word for address,word in zip(addresses,words)):
        raise AssertionError("GLIM 낱말주소 왕복 실패")
    r_rows, w_rows = [], []
    for row in train:
        (r_rows if int(row[0][:2],16) < 128 else w_rows).append(row)
    edges_r = 간선(r_rows,ids); edges_w = 간선(w_rows,ids); edges_all = 간선(train,ids)
    incoming = np.zeros(len(words),dtype=np.int64)
    for (_source,target),count in edges_all.items(): incoming[target] += count
    sample_r = 표본(edges_r,incoming,len(words),씨앗+1)
    sample_w = 표본(edges_w,incoming,len(words),씨앗+2)
    sample_all = 표본(edges_all,incoming,len(words),씨앗+3)
    approved, cross_history = 모집(sample_r,sample_w,addresses)
    cap_insufficient = len(approved) == 인자상한 and cross_history[-1]["accepted"]
    factor_count = len(approved)

    main_factors, main_history = 고정개수학습(sample_all,addresses,factor_count)
    permutation,fixed = 빈도전단사(incoming,씨앗+4)
    control_sample = {key:value for key,value in sample_all.items()}
    control_sample["target"] = permutation[sample_all["target"]]
    control_factors, control_history = 고정개수학습(
        control_sample,addresses,factor_count
    )

    pair_counts = collections.defaultdict(collections.Counter)
    incoming_counter = collections.Counter()
    row_sum = collections.Counter(); total = 0
    for (source,target),count in edges_all.items():
        pair_counts[words[source]][words[target]] += count
        incoming_counter[words[target]] += count
        row_sum[words[source]] += count; total += count
    profiles={}; inverse=collections.defaultdict(list); rr=[];cc=[];vv=[]
    for source,targets in pair_counts.items():
        profile={}
        for target,count in targets.items():
            numerator=count*total; denominator=row_sum[source]*incoming_counter[target]
            if numerator>denominator:
                value=max(1,int(round(math.log2(numerator/denominator)*256)))
                profile[target]=value; inverse[target].append(source)
                rr.append(ids[source]); cc.append(ids[target]); vv.append(value)
        if profile: profiles[source]=profile
    graph={"profiles":profiles,"inverse":inverse,
           "seen_pairs":{(s,t) for s,targets in pair_counts.items() for t in targets}}
    @__import__('functools').lru_cache(maxsize=None)
    def shared_dots(source):
        scores=collections.Counter()
        for bridge,source_value in profiles.get(source,{}).items():
            column=inverse[bridge]
            if len(column)>3000: continue
            for donor in column:
                if donor!=source: scores[donor]+=source_value*profiles[donor][bridge]
        return scores
    graph["shared_dots"] = shared_dots

    matrix=csr_matrix((np.asarray(vv,dtype=np.float32),(rr,cc)),shape=(len(words),len(words)))
    svd_dim=min(32,max(2,len(words)-2))
    u,s,vt=svds(matrix,k=svd_dim,which="LM",random_state=씨앗)
    order=np.argsort(-s);u=u[:,order];s=s[order];vt=vt[order]
    float_left=u*np.sqrt(s)[None,:];float_right=vt.T*np.sqrt(s)[None,:]

    frequency_order=sorted(words,key=lambda word:(-frequency[word],word))
    rank={word:index for index,word in enumerate(frequency_order)}
    observed=set(edges_all)
    candidates_rows=[]
    for digest,sentence in test:
        for source,target in zip(sentence,sentence[1:]):
            if source not in ids or target not in ids: continue
            sid=ids[source];tid=ids[target]
            if (sid,tid) in observed or source not in profiles: continue
            center=rank[target]
            pool=[word for word in frequency_order[max(0,center-빈도창):center+빈도창+1]
                  if word!=target and (sid,ids[word]) not in observed]
            if len(pool)<후보수-1: continue
            candidates_rows.append((digest,source,target,pool))
    rng=random.Random(씨앗+10);rng.shuffle(candidates_rows)
    limit=96 if smoke else 300
    records={name:[] for name in ("주력","뒤섞기","초기주소","희소PPMI","floatSVD")}
    choices={name:[] for name in records}; groups=[]
    for digest,source,target,pool in candidates_rows[:limit]:
        selected=[target]+rng.sample(pool,후보수-1);rng.shuffle(selected)
        candidate_ids=np.asarray([ids[word] for word in selected],dtype=np.int64)
        source_id=ids[source];answer=selected.index(target)
        maps=g271.contribution_maps(graph,source,selected)
        sparse_map=g271.scores_from_maps(maps,selected)
        score_rows={
            "주력":점수(main_factors,source_id,candidate_ids),
            "뒤섞기":점수(control_factors,source_id,candidate_ids),
            "초기주소":초기점수(addresses,max(1,factor_count),source_id,candidate_ids),
            "희소PPMI":np.asarray([sparse_map[word] for word in selected],dtype=np.int64),
            "floatSVD":float_left[source_id]@float_right[candidate_ids].T,
        }
        for name,values in score_rows.items():
            hit,choice=유일정답(np.asarray(values),answer)
            records[name].append(hit);choices[name].append(choice)
        groups.append(digest)

    accuracy={name:100.0*sum(values)/max(1,len(values)) for name,values in records.items()}
    diff=sum(a!=b for a,b in zip(choices["주력"],choices["뒤섞기"]))/max(1,len(groups))
    boot_control=g244.sentence_bootstrap(
        {"주력":records["주력"],"뒤섞기":records["뒤섞기"]},groups,
        "주력","뒤섞기",씨앗+20,reps=5000,
    )
    boot_initial=g244.sentence_bootstrap(
        {"주력":records["주력"],"초기주소":records["초기주소"]},groups,
        "주력","초기주소",씨앗+21,reps=5000,
    )
    gates={
        "G1_queries":len(groups)>=(64 if smoke else 200),
        "G2_factor_count_4_to_31":4<=factor_count<인자상한 and not cap_insufficient,
        "G3_full_retrain_count":len(main_factors)==factor_count==len(control_factors),
        "G4_choice_difference_ge_30pct":diff>=.30,
        "G5_gain_control_ge_5pp":accuracy["주력"]-accuracy["뒤섞기"]>=5.0,
        "G6_control_bootstrap_low_gt_zero":boot_control["ci95"][0]>0,
        "G7_gain_initial_ge_5pp":accuracy["주력"]-accuracy["초기주소"]>=5.0,
        "G8_initial_bootstrap_low_gt_zero":boot_initial["ci95"][0]>0,
        "G9_within_sparse_5pp":accuracy["주력"]>=accuracy["희소PPMI"]-5.0,
    }
    passed=all(gates.values())
    verdict=("GLIM3_319Q_RESIDUAL_RECRUITED_BINARY_FACTORS_PASS" if passed else
             "GLIM3_319Q_RESIDUAL_RECRUITED_BINARY_FACTORS_FAIL")
    if cap_insufficient:
        verdict="GLIM3_319Q_FACTOR_CAP_INSUFFICIENT_NO_SCORE"
    payload={
        "verdict":verdict,"smoke":smoke,
        "configuration":{"sentences_requested":sentence_count,"train":len(train),"test":len(test),
                         "duplicates_removed":duplicates,"vocabulary":len(words),
                         "factor_cap":인자상한,"alternations":교대횟수,
                         "starts":시작수,"backprop_used":False,"packed_xnor_executed":0},
        "training":{"r_rows":len(r_rows),"w_rows":len(w_rows),
                    "r_pairs":sample_r["pairs"],"w_pairs":sample_w["pairs"],
                    "all_pairs":sample_all["pairs"],"factor_count":factor_count,
                    "cap_insufficient":cap_insufficient,"cross_history":cross_history,
                    "main_history":main_history,"control_history":control_history,
                    "control_fixed":fixed},
        "queries":len(groups),"accuracy_percent":accuracy,
        "choice_difference_rate":diff,
        "bootstrap_vs_control":boot_control,"bootstrap_vs_initial":boot_initial,
        "storage":{"left_right_factor_bits":2*len(words)*factor_count,
                   "factor_weight_bytes":2*factor_count},
        "gates":gates,"elapsed_seconds":time.perf_counter()-started,
        "provenance":{"card_sha256":파일해시(카드),"code_sha256":파일해시(Path(__file__)),
                      "corpus":str(g297.본문경로)},
        "claim_boundary":["60k 직접발동 개발판이며 전체코퍼스·생성 성능이 아니다.",
                          "인자 읽기는 이진 XNOR 적격이나 실제 packed 실행은 0이다."],
    }
    path=스모크결과 if smoke else 결과
    path.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return payload


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    result=실행(6_000 if args.smoke else 60_000,args.smoke)
    print(json.dumps({"verdict":result["verdict"],"training":{
        "factor_count":result["training"]["factor_count"],
        "cap_insufficient":result["training"]["cap_insufficient"]},
        "queries":result["queries"],"accuracy_percent":result["accuracy_percent"],
        "choice_difference_rate":result["choice_difference_rate"],
        "gates":result["gates"],"elapsed_seconds":result["elapsed_seconds"]},ensure_ascii=False))
