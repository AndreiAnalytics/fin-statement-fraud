"""Screening metrics for ranking models: what share of frauds lands in the top k% of scores."""
import numpy as np
from sklearn.metrics import average_precision_score


def recall_at_k(y, score, k):
    """Share of all positives found when reviewing the top k (fraction) of rows by score."""
    y, score = np.asarray(y), np.asarray(score)
    n_top = max(1, int(k * len(y)))
    top = np.argsort(-score, kind='stable')[:n_top]
    return y[top].sum() / y.sum()


def lift_at_k(y, score, k):
    """Recall@k relative to random screening (random recall@k == k)."""
    return recall_at_k(y, score, k) / k


def bootstrap_ci(y, scores, metric, n_boot=2000, alpha=0.05, seed=0):
    """Percentile CIs for metric(y, score) per model, plus paired differences vs the first model.

    scores: dict name -> score array. Resampling is stratified (frauds and clean rows
    resampled separately) so every replicate keeps the test fraud rate.
    """
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    names = list(scores)
    draws = np.empty((n_boot, len(names)))
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        draws[b] = [metric(y[idx], np.asarray(scores[n])[idx]) for n in names]
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    point = [metric(y, np.asarray(scores[n])) for n in names]
    out = {n: (point[i], *np.percentile(draws[:, i], [lo, hi])) for i, n in enumerate(names)}
    diffs = {n: tuple(np.percentile(draws[:, 0] - draws[:, i], [lo, hi])) for i, n in enumerate(names) if i}
    return out, diffs


def auc_pr(y, score):
    return average_precision_score(y, score)
