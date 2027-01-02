"""Position-adjusted Bradley-Terry scores for resolved QA H1 matches."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata


@dataclass(frozen=True)
class Rating:
    rank: float
    score: float
    opponents: int
    loo: tuple[float, float] | None
    ci: tuple[float, float] | None


def _scores(design, target, weights):
    """Batch Newton fits for logit P(X wins) = theta_X - theta_Y + beta."""
    size = design.shape[1]
    result = np.full((len(weights), size - 1), 1500.0)
    xwins, ywins = weights @ target, weights @ (1 - target)
    # All wins on one side send the unpenalized intercept to infinity.
    # In that limit the optimal penalized language effects are all zero.
    active = (xwins > 0) & (ywins > 0)
    if not active.any():
        return result
    w = weights[active]
    coef = np.zeros((len(w), size))
    coef[:, -1] = np.log(xwins[active] / ywins[active])
    penalty = np.ones(size)
    penalty[-1] = 0  # L2 = 1 for language effects only.
    for _ in range(60):
        prob = expit(coef @ design.T)
        gradient = (w * (prob - target)) @ design + coef * penalty
        if np.max(np.abs(gradient)) < 1e-10:
            break
        curvature = w * prob * (1 - prob)
        hessian = design.T @ (curvature[:, :, None] * design) + np.diag(penalty)
        step = np.linalg.solve(hessian, gradient[:, :, None])[:, :, 0]
        # Limit Newton steps on highly imbalanced bootstrap draws.
        coef -= step / np.maximum(1, np.max(np.abs(step), axis=1, keepdims=True) / 2)
    else:
        raise RuntimeError("H1 Bradley-Terry fit did not converge")
    result[active] += (400 / np.log(10)) * coef[:, :-1]
    return result


def fit_ranking(matches, *, bootstrap=1000, seed=42) -> dict[str, Rating]:
    """Fit (X, Y, X won, question ID, event ID) observations on the Elo scale.

    Each question has unit weight, split across its H1 outcomes. The fit uses
    the full active roster even when the caller displays only a subset. Ridge
    regularization centers disconnected components separately.

    'loo' is the min/max rank from leaving out one event at a time. 'ci' is
    an approximate 95% rank interval from normalized exponential bootstrap
    weights shared by every question in an event. Neither interval is
    reported for a language represented by only one event.
    """
    if not isinstance(bootstrap, int) or bootstrap < 0:
        raise ValueError("bootstrap must be a nonnegative integer")
    questions = {}
    votes = defaultdict(list)
    opponents = defaultdict(set)
    events = defaultdict(set)
    for x, y, x_won, qid, event in matches:
        if x == y or x_won not in (0, 1):
            raise ValueError(f"Invalid H1 match for {qid!r}")
        if questions.setdefault(qid, (x, y, event)) != (x, y, event):
            raise ValueError(f"Inconsistent H1 question {qid!r}")
        votes[qid].append(x_won)
        for lang, other in ((x, y), (y, x)):
            opponents[lang].add(other)
            events[lang].add(event)
    if not questions:
        return {}

    langs = sorted(opponents)
    index = {lang: i for i, lang in enumerate(langs)}
    event_ids = sorted(set().union(*events.values()), key=str)
    event_index = {e: i for i, e in enumerate(event_ids)}
    design = np.zeros((len(questions), len(langs) + 1))
    target = np.empty(len(questions))
    group = np.empty(len(questions), dtype=int)
    for i, qid in enumerate(sorted(questions, key=str)):
        x, y, event = questions[qid]
        design[i, [index[x], index[y], -1]] = (1, -1, 1)
        target[i] = np.mean(votes[qid])
        group[i] = event_index[event]

    n = len(event_ids)
    weights = [np.ones((1, n))]
    if n > 1:
        weights.append(1 - np.eye(n))
    scores = _scores(design, target, np.vstack(weights)[:, group])
    batches = [scores]
    if n > 1 and bootstrap:
        rng = np.random.default_rng(seed)
        for i in range(0, bootstrap, 128):
            draws = rng.exponential(size=(min(128, bootstrap - i), n))
            draws *= n / draws.sum(axis=1, keepdims=True)
            batches.append(_scores(design, target, draws[:, group]))
    ranks = rankdata(-np.round(np.vstack(batches), 8), method="average", axis=1)
    result = {}
    for i, lang in enumerate(langs):
        loo = ci = None
        if len(events[lang]) > 1:
            omitted = ranks[1:n + 1, i]
            loo = (float(omitted.min()), float(omitted.max()))
            if bootstrap:
                # Use observed ranks rather than interpolating between ranks.
                low, high = np.quantile(ranks[n + 1:, i], [.025, .975], method="nearest")
                ci = (float(low), float(high))
        result[lang] = Rating(float(ranks[0, i]), float(scores[0, i]), len(opponents[lang]), loo, ci)
    return result
