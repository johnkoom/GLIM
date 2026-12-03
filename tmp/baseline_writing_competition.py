import json
import math
import sys

import numpy as np


DOMAINS = ("content", "organization", "expression")


def load(path):
    with open(path, encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle]


def labels(rows):
    return np.array([[float(row["score"][d]) for d in DOMAINS] for row in rows])


def report(name, truth, pred):
    pred = np.clip(pred, 1, 5)
    rmses = np.sqrt(np.mean((truth - pred) ** 2, axis=0))
    rhos = np.array([spearman(truth[:, i], pred[:, i]) for i in range(3)])
    print(name)
    for i, domain in enumerate(DOMAINS):
        print(domain, "rmse", round(float(rmses[i]), 4), "spearman", round(float(rhos[i]), 4))
    print("mean_rmse", round(float(rmses.mean()), 4), "mean_spearman", round(float(rhos.mean()), 4))


def ranks(values):
    order = np.argsort(values, kind="mergesort")
    result = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        result[order[start:end]] = (start + end - 1) / 2.0
        start = end
    return result


def spearman(left, right):
    left_rank = ranks(left)
    right_rank = ranks(right)
    if np.std(left_rank) == 0 or np.std(right_rank) == 0:
        return 0.0
    return float(np.corrcoef(left_rank, right_rank)[0, 1])


MARKERS = (
    "첫째", "둘째", "셋째", "따라서", "그러므로", "그러나", "반면", "또한",
    "예를 들어", "결론", "서론", "본론", "주장", "근거", "때문", "하지만",
    "즉", "결국", "문제", "필요", "찬성", "반대",
)


def features(rows, prompt_values):
    result = []
    prompt_index = {value: index for index, value in enumerate(prompt_values)}
    for row in rows:
        text = row["essay"]
        words = text.split()
        nonspace = [char for char in text if not char.isspace()]
        counts = [
            len(text), len(words), len(set(words)), len(nonspace), len(set(nonspace)),
            text.count("\n"), text.count("."), text.count(","), text.count("?"), text.count("!"),
            text.count("다."), text.count("이다"), text.count("것이다"),
        ]
        counts.extend(text.count(marker) for marker in MARKERS)
        one_hot = [0.0] * len(prompt_values)
        one_hot[prompt_index[row["prompt_num"]]] = 1.0
        result.append(counts + one_hot)
    return np.asarray(result, dtype=float)


train = load(sys.argv[1])
valid = load(sys.argv[2])
y_train = labels(train)
y_valid = labels(valid)

print("id_overlap", len({row["id"] for row in train} & {row["id"] for row in valid}))
print("document_overlap", len({row["document_id"] for row in train} & {row["document_id"] for row in valid}))
print("essay_exact_overlap", len({row["essay"] for row in train} & {row["essay"] for row in valid}))

mean_pred = np.tile(y_train.mean(axis=0), (len(valid), 1))
report("GLOBAL_MEAN", y_valid, mean_pred)

prompt_means = {}
for prompt_num in {row["prompt_num"] for row in train}:
    subset = y_train[[row["prompt_num"] == prompt_num for row in train]]
    prompt_means[prompt_num] = subset.mean(axis=0)
prompt_pred = np.array([prompt_means[row["prompt_num"]] for row in valid])
report("PROMPT_MEAN", y_valid, prompt_pred)

prompt_values = sorted({row["prompt_num"] for row in train})
x_train = features(train, prompt_values)
x_valid = features(valid, prompt_values)
mean = x_train.mean(axis=0)
std = x_train.std(axis=0)
std[std == 0] = 1.0
x_train = np.column_stack([np.ones(len(x_train)), (x_train - mean) / std])
x_valid = np.column_stack([np.ones(len(x_valid)), (x_valid - mean) / std])
penalty = np.eye(x_train.shape[1]) * 20.0
penalty[0, 0] = 0.0
weights = np.linalg.solve(x_train.T @ x_train + penalty, x_train.T @ y_train)
pred = x_valid @ weights
report("STRUCTURE_RIDGE_CONTINUOUS", y_valid, pred)
report("STRUCTURE_RIDGE_INTEGER", y_valid, np.rint(pred))
