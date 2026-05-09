from __future__ import annotations

import logging
from dataclasses import asdict
from dataclasses import replace
from pathlib import Path

import pandas as pd
import numpy as np

from .data import ChoiceDataset, rebuild_terms, write_json
from .diagnostics import diagnostics_payload, top_residual_patterns
from .estimator import FitResult, count_params, fit_lccm, pack
from .proposer import apply_proposal, proposal_key, propose_edit, write_combined_llm_trace
from .reporting import write_fit_artifacts
from .spec import ModelSpec


def run_search(
    data: ChoiceDataset,
    spec: ModelSpec,
    chatbot,
    output_dir: str | Path,
    rounds: int,
    patience: int,
    lambda_complexity: float,
    maxiter: int,
    seed: int,
    n_starts: int,
    logger: logging.Logger,
) -> FitResult:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rejected: set[tuple[str, str]] = set()
    history: list[dict] = []
    mnl_spec = replace(spec, num_classes=1, membership_vars=[])
    mnl_data = rebuild_terms(data, mnl_spec)
    mnl = fit_lccm(mnl_data, mnl_spec, lambda_complexity, maxiter, seed, n_starts=max(1, min(n_starts, 2)))
    logger.info(
        "mnl_baseline success=%s ll_train=%.3f ll_val=%.3f complexity=%d adjusted=%.3f",
        mnl.success,
        mnl.ll_train,
        mnl.ll_val,
        mnl.complexity,
        mnl.score,
    )
    current_data = data
    init = initialize_lccm_from_mnl(mnl, spec)
    current = fit_lccm(current_data, spec, lambda_complexity, maxiter, seed, init_params=init, n_starts=n_starts)
    initial_lccm_summary = {
        "ll_train": current.ll_train,
        "ll_val": current.ll_val,
        "complexity": current.complexity,
        "adjusted_score": current.score,
        "success": current.success,
        "message": current.message,
        "optimizer_runs": current.optimizer_runs,
    }
    no_improve = 0
    logger.info(
        "initial_lccm success=%s ll_train=%.3f ll_val=%.3f complexity=%d adjusted=%.3f",
        current.success,
        current.ll_train,
        current.ll_val,
        current.complexity,
        current.score,
    )

    for round_id in range(1, rounds + 1):
        patterns = top_residual_patterns(current_data, current)
        logger.info("round=%d top_diagnostics=%s", round_id, diagnostics_payload(patterns[:3]))
        proposal = propose_edit(
            current.spec,
            patterns,
            rejected,
            chatbot,
            logger,
            round_id=round_id,
            trace_dir=output_dir / "llm_traces",
        )
        if proposal is None:
            logger.info("round=%d stop=no_valid_proposal", round_id)
            break
        logger.info("round=%d proposal=%s", round_id, asdict(proposal))
        cand_spec = apply_proposal(current.spec, proposal)
        cand_data = rebuild_terms(current_data, cand_spec)
        candidate = fit_lccm(cand_data, cand_spec, lambda_complexity, maxiter, seed + round_id, n_starts=n_starts)
        delta = candidate.score - current.score
        delta_ll_train = candidate.ll_train - current.ll_train
        delta_ll_val = candidate.ll_val - current.ll_val
        delta_complexity = candidate.complexity - current.complexity
        accepted = delta > 1e-4
        reject_reason = "" if accepted else "validation_adjusted_score_decreased"
        logger.info(
            "round=%d candidate success=%s ll_train=%.3f ll_val=%.3f complexity=%d adjusted=%.3f delta=%.3f ll_train_delta=%.3f ll_val_delta=%.3f complexity_delta=%d accepted=%s reject_reason=%s best_start=%s",
            round_id,
            candidate.success,
            candidate.ll_train,
            candidate.ll_val,
            candidate.complexity,
            candidate.score,
            delta,
            delta_ll_train,
            delta_ll_val,
            delta_complexity,
            accepted,
            reject_reason,
            best_start(candidate.optimizer_runs),
        )
        history.append(
            {
                "round": round_id,
                "proposal": asdict(proposal),
                "accepted": accepted,
                "ll_train": candidate.ll_train,
                "ll_val": candidate.ll_val,
                "complexity": candidate.complexity,
                "adjusted_score": candidate.score,
                "delta_score": delta,
                "delta_ll_train": delta_ll_train,
                "delta_ll_val": delta_ll_val,
                "delta_complexity": delta_complexity,
                "reject_reason": reject_reason,
                "optimizer_runs": candidate.optimizer_runs,
                "diagnostics": diagnostics_payload(patterns),
            }
        )
        if accepted:
            current = candidate
            current_data = cand_data
            no_improve = 0
        else:
            rejected.add(proposal_key(proposal))
            no_improve += 1
            if no_improve >= patience:
                logger.info("round=%d stop=patience_exhausted patience=%d", round_id, patience)
                break

    write_json(
        output_dir / "history.json",
        {
            "mnl_baseline": {
                "ll_train": mnl.ll_train,
                "ll_val": mnl.ll_val,
                "complexity": mnl.complexity,
                "adjusted_score": mnl.score,
                "success": mnl.success,
                "message": mnl.message,
                "optimizer_runs": mnl.optimizer_runs,
            },
            "initial_lccm": initial_lccm_summary,
            "history": history,
            "best_terms": [asdict(t) for t in current.spec.utility_terms],
        },
    )
    pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)
    posterior = pd.DataFrame(current.posterior, columns=[f"class_{idx}" for idx in range(current.spec.num_classes)])
    posterior.to_csv(output_dir / "posterior.csv", index=False)
    write_fit_artifacts(output_dir, current_data, current)
    combined_trace = write_combined_llm_trace(output_dir / "llm_traces")
    if combined_trace is not None:
        logger.info("combined_llm_trace=%s", combined_trace)
    logger.info("best ll_train=%.3f ll_val=%.3f complexity=%d adjusted=%.3f", current.ll_train, current.ll_val, current.complexity, current.score)
    logger.info("outputs_dir=%s", output_dir)
    return current


def initialize_lccm_from_mnl(mnl: FitResult, spec: ModelSpec) -> np.ndarray:
    j = len(spec.alternatives)
    p = len(spec.utility_terms)
    asc = np.zeros((spec.num_classes, j), dtype=float)
    beta = np.zeros((spec.num_classes, p), dtype=float)
    mem = np.zeros((spec.num_classes - 1, 1 + len(spec.membership_vars)), dtype=float)
    mnl_asc = mnl.params[: j - 1]
    mnl_p = len(mnl.spec.utility_terms)
    mnl_beta = mnl.params[j - 1 : j - 1 + mnl_p]
    mnl_beta_by_key = {
        (term.alternative, term.variable): float(mnl_beta[idx])
        for idx, term in enumerate(mnl.spec.utility_terms)
    }
    for klass in range(spec.num_classes):
        asc[klass, 1:] = mnl_asc
        class_beta = np.zeros(p, dtype=float)
        for idx, term in enumerate(spec.utility_terms):
            key = (term.alternative, term.variable)
            class_beta[idx] = mnl_beta_by_key.get(key, 0.0)
            if term.variable == "__GENERIC_CO__":
                class_beta[idx] *= 1.25 if klass == 0 else 0.75
            if term.variable == "__GENERIC_TT__":
                class_beta[idx] *= 0.75 if klass == 0 else 1.25
        beta[klass, :] = class_beta
    return pack(asc, beta, mem, spec)


def best_start(runs: list[dict]) -> dict:
    if not runs:
        return {}
    return max(runs, key=lambda item: item.get("ll_train", float("-inf")))
