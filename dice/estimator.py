from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from .data import ChoiceDataset
from .spec import ModelSpec


@dataclass(slots=True)
class FitResult:
    spec: ModelSpec
    params: np.ndarray
    success: bool
    message: str
    ll_train: float
    ll_val: float
    score: float
    complexity: int
    probabilities: np.ndarray
    posterior: np.ndarray
    class_prob: np.ndarray
    optimizer_runs: list[dict]


def fit_lccm(
    data: ChoiceDataset,
    spec: ModelSpec,
    lambda_complexity: float = 0.5,
    maxiter: int = 250,
    seed: int = 13,
    init_params: np.ndarray | None = None,
    n_starts: int = 1,
) -> FitResult:
    rng = np.random.default_rng(seed)
    n_params = count_params(spec)
    if init_params is None or len(init_params) != n_params:
        init_params = rng.normal(0.0, 0.03, size=n_params)
        init_params[: len(spec.alternatives) - 1] = 0.0

    def objective(theta: np.ndarray) -> float:
        return -log_likelihood(theta, data, spec, data.train_idx)

    runs = []
    best_opt = None
    starts = max(1, n_starts)
    for start_id in range(starts):
        if start_id == 0:
            start = init_params.copy()
        else:
            start = init_params + rng.normal(0.0, 0.15, size=n_params)
            start[: len(spec.alternatives) - 1] = init_params[: len(spec.alternatives) - 1]
        opt = minimize(objective, start, method="L-BFGS-B", options={"maxiter": maxiter, "maxls": 30})
        train_ll = -float(opt.fun)
        runs.append(
            {
                "start_id": start_id,
                "success": bool(opt.success),
                "ll_train": train_ll,
                "message": str(opt.message),
            }
        )
        if best_opt is None or train_ll > -float(best_opt.fun):
            best_opt = opt
    opt = best_opt
    if opt is None:
        raise RuntimeError("No optimizer run was executed")
    theta = opt.x
    ll_train = log_likelihood(theta, data, spec, data.train_idx)
    ll_val = log_likelihood(theta, data, spec, data.val_idx)
    probs, posterior, class_prob = predict(theta, data, spec)
    complexity = n_params
    score = ll_val - lambda_complexity * complexity
    return FitResult(
        spec=spec,
        params=theta,
        success=bool(opt.success),
        message=str(opt.message),
        ll_train=float(ll_train),
        ll_val=float(ll_val),
        score=float(score),
        complexity=complexity,
        probabilities=probs,
        posterior=posterior,
        class_prob=class_prob,
        optimizer_runs=runs,
    )


def count_params(spec: ModelSpec) -> int:
    j = len(spec.alternatives)
    k = spec.num_classes
    asc = k * (j - 1)
    utility = sum(1 if term.target_class is not None else k for term in spec.utility_terms)
    membership = (k - 1) * (1 + len(spec.membership_vars))
    return asc + utility + membership


def unpack(theta: np.ndarray, spec: ModelSpec):
    j = len(spec.alternatives)
    k = spec.num_classes
    p = len(spec.utility_terms)
    pos = 0
    asc = np.zeros((k, j))
    asc[:, 1:] = theta[pos : pos + k * (j - 1)].reshape(k, j - 1)
    pos += k * (j - 1)
    beta = np.zeros((k, p))
    for term_idx, term in enumerate(spec.utility_terms):
        if term.target_class is None:
            beta[:, term_idx] = theta[pos : pos + k]
            pos += k
        else:
            beta[term.target_class, term_idx] = theta[pos]
            pos += 1
    mem = theta[pos:].reshape(k - 1, 1 + len(spec.membership_vars))
    return asc, beta, mem


def pack(asc: np.ndarray, beta: np.ndarray, mem: np.ndarray, spec: ModelSpec) -> np.ndarray:
    parts: list[np.ndarray] = [asc[:, 1:].reshape(-1)]
    for term_idx, term in enumerate(spec.utility_terms):
        if term.target_class is None:
            parts.append(beta[:, term_idx].reshape(-1))
        else:
            parts.append(np.array([beta[term.target_class, term_idx]], dtype=float))
    parts.append(mem.reshape(-1))
    return np.concatenate(parts) if parts else np.zeros(0, dtype=float)


def class_membership_logits(theta: np.ndarray, data: ChoiceDataset, spec: ModelSpec) -> np.ndarray:
    k = spec.num_classes
    _, _, mem = unpack(theta, spec)
    x = np.column_stack([np.ones(len(data.frame)), data.membership])
    logits = np.zeros((len(data.frame), k))
    logits[:, 1:] = x @ mem.T
    return logits


def utilities(theta: np.ndarray, data: ChoiceDataset, spec: ModelSpec) -> np.ndarray:
    asc, beta, _ = unpack(theta, spec)
    n = len(data.frame)
    j = len(spec.alternatives)
    util = np.zeros((n, spec.num_classes, j), dtype=float)
    for c in range(spec.num_classes):
        util[:, c, :] = asc[c][None, :]
        for t_idx, arr in enumerate(data.term_arrays):
            util[:, c, :] += beta[c, t_idx] * arr
    unavailable = data.availability <= 0
    util[:, :, :] = np.where(unavailable[:, None, :], -1e9, util)
    return util


def predict(theta: np.ndarray, data: ChoiceDataset, spec: ModelSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    util = utilities(theta, data, spec)
    log_p_choice_class = util - logsumexp(util, axis=2, keepdims=True)
    class_prob = softmax(class_membership_logits(theta, data, spec), axis=1)
    mix_prob = np.sum(class_prob[:, :, None] * np.exp(log_p_choice_class), axis=1)
    posterior = panel_posterior(log_p_choice_class, class_prob, data, np.arange(len(data.y)))
    return mix_prob, posterior, class_prob


def log_likelihood(theta: np.ndarray, data: ChoiceDataset, spec: ModelSpec, idx: np.ndarray) -> float:
    util = utilities(theta, data, spec)[idx]
    y = data.y[idx]
    log_p_choice_class = util - logsumexp(util, axis=2, keepdims=True)
    class_prob = softmax(class_membership_logits(theta, data, spec)[idx], axis=1)
    if data.id_values is None:
        chosen = log_p_choice_class[np.arange(len(idx))[:, None], np.arange(spec.num_classes)[None, :], y[:, None]]
        return float(np.sum(logsumexp(np.log(class_prob + 1e-300) + chosen, axis=1)))
    chosen = log_p_choice_class[np.arange(len(idx))[:, None], np.arange(spec.num_classes)[None, :], y[:, None]]
    ids = data.id_values[idx]
    unique_ids, inverse = np.unique(ids, return_inverse=True)
    panel_chosen = np.zeros((len(unique_ids), spec.num_classes), dtype=float)
    np.add.at(panel_chosen, inverse, chosen)
    first_rows = np.zeros(len(unique_ids), dtype=int)
    for gid in range(len(unique_ids)):
        first_rows[gid] = int(np.flatnonzero(inverse == gid)[0])
    panel_prior = class_prob[first_rows]
    return float(np.sum(logsumexp(np.log(panel_prior + 1e-300) + panel_chosen, axis=1)))


def panel_posterior(
    log_p_choice_class: np.ndarray,
    class_prob: np.ndarray,
    data: ChoiceDataset,
    idx: np.ndarray,
) -> np.ndarray:
    if data.id_values is None:
        chosen = log_p_choice_class[np.arange(len(idx))[:, None], np.arange(data.spec.num_classes)[None, :], data.y[idx, None]]
        return softmax(np.log(class_prob[idx] + 1e-300) + chosen, axis=1)
    local_log_p = log_p_choice_class[idx]
    y = data.y[idx]
    chosen = local_log_p[np.arange(len(idx))[:, None], np.arange(data.spec.num_classes)[None, :], y[:, None]]
    ids = data.id_values[idx]
    unique_ids, inverse = np.unique(ids, return_inverse=True)
    panel_chosen = np.zeros((len(unique_ids), data.spec.num_classes), dtype=float)
    np.add.at(panel_chosen, inverse, chosen)
    first_rows = np.zeros(len(unique_ids), dtype=int)
    for gid in range(len(unique_ids)):
        first_rows[gid] = int(np.flatnonzero(inverse == gid)[0])
    panel_prior = class_prob[idx[first_rows]]
    panel_q = softmax(np.log(panel_prior + 1e-300) + panel_chosen, axis=1)
    posterior = np.zeros((len(data.y), data.spec.num_classes), dtype=float)
    posterior[idx] = panel_q[inverse]
    return posterior


def transfer_params(source, target_spec: ModelSpec) -> np.ndarray:
    source_asc, source_beta, source_mem = unpack(source.params, source.spec)
    target_asc = np.zeros((target_spec.num_classes, len(target_spec.alternatives)))
    common_classes = min(source.spec.num_classes, target_spec.num_classes)
    common_alts = min(len(source.spec.alternatives), len(target_spec.alternatives))
    target_asc[:common_classes, :common_alts] = source_asc[:common_classes, :common_alts]
    target_beta = np.zeros((target_spec.num_classes, len(target_spec.utility_terms)))
    source_terms = {
        (term.alternative, term.variable, term.target_class): idx for idx, term in enumerate(source.spec.utility_terms)
    }
    source_fallback = {(term.alternative, term.variable): idx for idx, term in enumerate(source.spec.utility_terms)}
    for target_idx, term in enumerate(target_spec.utility_terms):
        source_idx = source_terms.get((term.alternative, term.variable, term.target_class))
        if source_idx is None:
            source_idx = source_fallback.get((term.alternative, term.variable))
        if source_idx is not None:
            target_beta[:common_classes, target_idx] = source_beta[:common_classes, source_idx]
    target_mem = np.zeros((target_spec.num_classes - 1, 1 + len(target_spec.membership_vars)))
    if source_mem.size:
        target_mem[: min(source_mem.shape[0], target_mem.shape[0]), 0] = source_mem[: min(source_mem.shape[0], target_mem.shape[0]), 0]
        source_vars = {var: idx + 1 for idx, var in enumerate(source.spec.membership_vars)}
        for target_var_idx, var in enumerate(target_spec.membership_vars, start=1):
            source_var_idx = source_vars.get(var)
            if source_var_idx is not None:
                rows = min(source_mem.shape[0], target_mem.shape[0])
                target_mem[:rows, target_var_idx] = source_mem[:rows, source_var_idx]
    return pack(target_asc, target_beta, target_mem, target_spec)
