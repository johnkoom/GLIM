"""Synthetic dense reference. No corpus, GLIM codec, or performance claim."""
import json
import math
import time
from pathlib import Path

import numpy as np

EPS = 1e-4


def sigmoid(x):
    x = np.asarray(x)
    z = np.exp(-np.abs(x))
    return np.where(x >= 0, 1/(1+z), z/(1+z))


def read(counts, rho, query, target):
    a, b = counts * rho, counts * (1-rho)
    ra, ca, rb = a.sum(1), a.sum(0), b.sum(1)
    if counts.sum() == 0:
        return None
    alpha = (a[query]/ra[query] if ra[query] > 0
             else counts.sum(0)/counts.sum())
    reverse = np.divide(a, ca[None, :], out=np.zeros_like(a), where=ca[None, :] > 0)
    forward = np.divide(b, rb[:, None], out=np.zeros_like(b), where=rb[:, None] > 0)
    beta = reverse @ alpha
    gamma = beta @ forward
    k = forward[:, target]
    eta = reverse.T @ k
    da = np.divide(alpha[None, :]*(k[:, None]-eta[None, :]), ca[None, :],
                   out=np.zeros_like(a), where=ca[None, :] > 0)
    if ra[query] > 0:
        da[query] += (eta-gamma[target])/ra[query]
    db = np.divide(beta[:, None]*((np.arange(b.shape[1]) == target)[None, :]-k[:, None]),
                   rb[:, None], out=np.zeros_like(b), where=rb[:, None] > 0)
    return gamma, counts*(da-db)


def objective(theta, mix_logit, features, events, base, trace=False):
    s = sigmoid(features @ theta)
    rho = EPS + (1-2*EPS)*s
    counts = np.zeros(features.shape[:2])
    adj = np.zeros_like(counts)
    mix = float(sigmoid(mix_logit))
    loss, gm = 0., 0.
    probabilities = []
    for i, (u, v) in enumerate(events):
        answer = read(counts, rho, u, v)
        if answer is None:
            p = base[i, v]
        else:
            q, dq = answer
            p = (1-mix)*base[i, v] + mix*q[v]
            adj += -mix*dq/(p*math.log(2))
            gm += mix*(1-mix)*(base[i, v]-q[v])/(p*math.log(2))
        loss -= math.log2(p)
        probabilities.append(p)
        counts[u, v] += 1  # Actual target becomes visible only after prediction.
    gt = np.einsum('uv,uvd->d', adj*(1-2*EPS)*s*(1-s), features)
    n = len(events)
    return loss/n, gt/n, gm/n, probabilities if trace else None


def independent(counts, rho, query):
    # Independent explicit path enumeration, including missing query fallback.
    nu, nv = counts.shape
    a, b = counts*rho, counts*(1-rho)
    q = np.zeros(nv)
    for v1 in range(nv):
        p1 = (a[query, v1]/sum(a[query]) if sum(a[query]) else
              sum(counts[:, v1])/counts.sum())
        if sum(a[:, v1]) == 0:
            continue
        for u2 in range(nu):
            if sum(b[u2]) == 0:
                continue
            for v2 in range(nv):
                q[v2] += p1*a[u2, v1]/sum(a[:, v1])*b[u2, v2]/sum(b[u2])
    return q


def check():
    start = time.perf_counter()
    rng = np.random.default_rng(20261022)
    f = rng.normal(size=(5, 6, 9))
    theta = rng.normal(scale=.3, size=9)
    events = [(0, 1), (1, 1), (1, 3), (2, 4), (0, 3), (3, 1), (0, 4), (1, 2)]
    base = rng.dirichlet(np.ones(6), len(events))
    loss, grad, gm, probs = objective(theta, -.7, f, events, base, True)
    h = 1e-5
    numeric = []
    for j in range(len(theta)):
        d = np.zeros_like(theta); d[j] = h
        numeric.append((objective(theta+d, -.7, f, events, base)[0]
                        - objective(theta-d, -.7, f, events, base)[0])/(2*h))
    mix_num = (objective(theta, -.7+h, f, events, base)[0]
               - objective(theta, -.7-h, f, events, base)[0])/(2*h)
    error = max(float(np.max(np.abs(grad-numeric))), abs(gm-mix_num))
    assert error < 1e-8, error
    rho = EPS+(1-2*EPS)*sigmoid(f @ theta)
    counts = np.zeros((5, 6))
    path_error, mass_error = 0., 0.
    for u, v in events:
        if counts.sum():
            for query in range(5):
                q, _ = read(counts, rho, query, v)
                path_error = max(path_error, float(np.max(np.abs(q-independent(counts, rho, query)))))
                mass_error = max(mass_error, abs(float(q.sum())-1))
        counts[u, v] += 1
    assert path_error < 1e-12 and mass_error < 1e-12
    # Future events do not change prefix probabilities.
    altered = events[:5]+[(4, 5), (4, 5), (4, 5)]
    alt = objective(theta, -.7, f, altered, base, True)[3]
    assert probs[:5] == alt[:5]
    # Zero-count future nodes must not change any existing prefix output.
    extended = rng.normal(size=(7, 8, 9)); extended[:5, :6] = f
    ext_base = np.pad(base, ((0, 0), (0, 2)))
    ext = objective(theta, -.7, extended, events, ext_base, True)[3]
    zero_error = float(np.max(np.abs(np.array(ext)-probs)))
    assert zero_error < 1e-12
    # A past edge changes a later query's answer, without reusing the target as input.
    counts = np.zeros((5, 6)); counts[0, 1]=1; counts[1, 1]=1; counts[1, 3]=1
    _, credit = read(counts, rho, 0, 3)
    assert abs(credit[1, 1]) > 1e-8
    return {'status':'SYNTHETIC_MATH_ONLY_PASS', 'loss_fixture':loss,
            'gradient_max_error':error, 'path_max_error':path_error,
            'mass_max_error':mass_error, 'zero_future_node_error':zero_error,
            'past_edge_derivative':float(credit[1,1]),
            'elapsed_seconds':time.perf_counter()-start,
            'natural_training':0, 'glim_feature_validation':False,
            'integrated_rehearsal_complete':False}


if __name__ == '__main__':
    result = check()
    out = Path(__file__).with_name('MATH_CHECK.json')
    if out.exists():
        raise RuntimeError('Preserve existing result; do not overwrite.')
    out.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result))
