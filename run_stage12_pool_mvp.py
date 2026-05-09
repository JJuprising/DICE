from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

import pandas as pd

from dice.action_controller import build_action_request
from dice.data import load_swissmetro_repair_mvp, write_json
from dice.dataset_profiles import get_dataset_profile
from dice.mechanism_transition import analyze_mechanism_transition, mechanism_prompt_digest
from dice.proposer import make_chatbot
from dice.reporting import write_fit_artifacts
from dice.spec import default_swissmetro_spec
from run_stage12_llm_skeleton_mvp import (
    ALTERNATIVE_TOKENS,
    MEMBERSHIP_CANDIDATES,
    UTILITY_VARIABLE_CANDIDATES,
    SkeletonEval,
    SkeletonProposal,
    build_iteration_feedback,
    diagnose_failure_structure,
    eval_payload,
    evaluate_fit,
    failure_mode_labels,
    fit_skeleton,
    flatten_eval_rows,
    flow_screening_features,
    instantiate_skeleton,
    public_targeted_flow_recall,
    round_prompt_numbers,
    safe_token,
    selection_key,
    summarize_class_failures,
)

MAX_UTILITY_BACKBONE_TERMS = 8


@dataclass(slots=True)
class PoolElement:
    uid: str
    evaluation: SkeletonEval
    judgment: dict[str, Any]
    mechanism_transition: dict[str, Any]
    origin: str
    mode: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage12 pool-based MVP with explore/improve and LLM judgment.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--provider", default="mock", choices=["mock", "ollama", "deepseek", "gptsapi"])
    parser.add_argument("--model", default=None)
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--init-proposals", type=int, default=3)
    parser.add_argument("--improve-proposals", type=int, default=2)
    parser.add_argument("--explore-proposals", type=int, default=1)
    parser.add_argument("--pool-size", type=int, default=3)
    parser.add_argument("--max-classes", type=int, default=4)
    parser.add_argument("--lambda-complexity", type=float, default=0.5)
    parser.add_argument("--screen-maxiter", type=int, default=120)
    parser.add_argument("--screen-n-starts", type=int, default=2)
    parser.add_argument("--final-maxiter", type=int, default=250)
    parser.add_argument("--final-n-starts", type=int, default=3)
    parser.add_argument(
        "--screening-policy",
        default="balanced_v2",
        choices=["prediction_first", "calibration_first", "balanced", "balanced_v2"],
    )
    parser.add_argument(
        "--judgment-ablation",
        default="structured",
        choices=["none", "raw", "structured"],
        help="Control how judgment is used: none=pool only, raw=per-round judgment only, structured=judgment + memory bank.",
    )
    return parser.parse_args()


def setup_logger(output_dir: Path) -> logging.Logger:
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("stage12_pool_mvp")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    file_handler = logging.FileHandler(output_dir / "run.log", encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(stream)
    logger.addHandler(file_handler)
    return logger


def snapshot_chatbot_calls(chatbot) -> int:
    if chatbot is None:
        return 0
    return len(getattr(chatbot, "call_history", []))


def collect_llm_usage(chatbot, start_index: int) -> dict[str, Any]:
    if chatbot is None:
        return {
            "llm_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "llm_elapsed_seconds": 0.0,
            "estimated_call_count": 0,
            "models": [],
        }
    records = list(getattr(chatbot, "call_history", [])[start_index:])
    return {
        "llm_calls": len(records),
        "prompt_tokens": int(sum(int(item.get("prompt_tokens", 0) or 0) for item in records)),
        "completion_tokens": int(sum(int(item.get("completion_tokens", 0) or 0) for item in records)),
        "total_tokens": int(sum(int(item.get("total_tokens", 0) or 0) for item in records)),
        "llm_elapsed_seconds": round(sum(float(item.get("elapsed_seconds", 0.0) or 0.0) for item in records), 3),
        "estimated_call_count": int(sum(1 for item in records if item.get("used_estimate"))),
        "models": sorted({str(item.get("model", "")) for item in records if item.get("model")}),
    }


def build_llm_phase_record(
    *,
    phase: str,
    started_at: float,
    chatbot,
    start_index: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    record = {
        "phase": phase,
        "wall_clock_seconds": round(time.perf_counter() - started_at, 3),
        **collect_llm_usage(chatbot, start_index),
    }
    if extra:
        record.update(extra)
    return record


def summarize_llm_phase_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "llm_calls": int(sum(int(item.get("llm_calls", 0) or 0) for item in records)),
        "prompt_tokens": int(sum(int(item.get("prompt_tokens", 0) or 0) for item in records)),
        "completion_tokens": int(sum(int(item.get("completion_tokens", 0) or 0) for item in records)),
        "total_tokens": int(sum(int(item.get("total_tokens", 0) or 0) for item in records)),
        "llm_elapsed_seconds": round(sum(float(item.get("llm_elapsed_seconds", 0.0) or 0.0) for item in records), 3),
        "wall_clock_seconds": round(sum(float(item.get("wall_clock_seconds", 0.0) or 0.0) for item in records), 3),
        "estimated_call_count": int(sum(int(item.get("estimated_call_count", 0) or 0) for item in records)),
    }


def main() -> None:
    args = parse_args()
    run_started_at = time.perf_counter()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir or f"runs/stage12_pool_mvp_seed{args.seed}_{stamp}")
    logger = setup_logger(output_dir)
    logger.info("args=%s", vars(args))

    base_spec = default_swissmetro_spec()
    data = load_swissmetro_repair_mvp(args.data_dir, base_spec, seed=args.seed)
    chatbot = make_chatbot(args.provider, args.model)

    baseline_spec = default_swissmetro_spec()
    baseline_fit = fit_skeleton(
        data,
        baseline_spec,
        seed=args.seed,
        lambda_complexity=args.lambda_complexity,
        maxiter=args.screen_maxiter,
        n_starts=args.screen_n_starts,
    )
    baseline_eval = evaluate_fit(0, "baseline_lcmnl2", "baseline", data, baseline_fit)
    baseline_mechanism = analyze_mechanism_transition(baseline_eval, baseline_eval, data)
    baseline_call_start = snapshot_chatbot_calls(chatbot)
    baseline_started_at = time.perf_counter()
    baseline_judgment = generate_judgment(
        chatbot,
        baseline_eval,
        baseline_eval,
        baseline_mechanism,
        output_dir / "judgment_traces",
        "baseline",
        args.judgment_ablation,
    )
    baseline_elem = PoolElement("baseline", baseline_eval, baseline_judgment, baseline_mechanism, "baseline", "baseline")
    write_fit_artifacts(output_dir / "baseline_fit", data, baseline_fit)
    write_json(output_dir / "baseline_eval.json", enrich_payload(baseline_elem))

    history_rows: list[dict[str, Any]] = [enrich_payload(baseline_elem, in_pool=True)]
    llm_phase_records: list[dict[str, Any]] = []
    llm_phase_records.append(
        build_llm_phase_record(
            phase="baseline_judgment",
            started_at=baseline_started_at,
            chatbot=chatbot,
            start_index=baseline_call_start,
            extra={"round": 0, "kind": "baseline_judgment"},
        )
    )

    init_call_start = snapshot_chatbot_calls(chatbot)
    init_started_at = time.perf_counter()
    init_proposals, init_payload, init_raw, init_system_prompt = request_init_proposals(
        chatbot=chatbot,
        baseline_eval=baseline_eval,
        init_count=args.init_proposals,
        max_classes=args.max_classes,
        seed=args.seed,
    )
    init_llm_meta = build_llm_phase_record(
        phase="init_round_00",
        started_at=init_started_at,
        chatbot=chatbot,
        start_index=init_call_start,
        extra={"round": 0, "kind": "init"},
    )
    llm_phase_records.append(init_llm_meta)
    write_trace(
        output_dir / "llm_traces",
        "init_round_00",
        chatbot_name(chatbot),
        init_system_prompt,
        init_payload,
        init_raw,
        init_proposals,
        llm_meta=init_llm_meta,
    )
    init_elems = evaluate_proposals(
        proposals=init_proposals,
        mode="init",
        base_spec=base_spec,
        data=data,
        baseline_eval=baseline_eval,
        seed=args.seed,
        round_index=0,
        lambda_complexity=args.lambda_complexity,
        maxiter=args.screen_maxiter,
        n_starts=args.screen_n_starts,
        logger=logger,
    )
    pool = select_pool([baseline_elem, *init_elems], args.pool_size, args.screening_policy)
    pool = ensure_judged(pool, chatbot, baseline_eval, output_dir / "judgment_traces", args.judgment_ablation)
    history_rows.extend(enrich_pool_rows(init_elems, selected_ids={elem.uid for elem in pool}))
    write_round_artifacts(output_dir, 0, pool, history_rows)
    round_memory: list[dict[str, Any]] = [
        {
            "round": 0,
            "best_proposal_id": pool[0].evaluation.proposal_id,
            "best_mode": pool[0].mode,
            "best_action_family": infer_action_family_from_specs(baseline_eval, pool[0].evaluation),
            "outcome_type": "initial_pool",
            "delta_val_accuracy": round(
                float(pool[0].evaluation.metrics_validation["accuracy"] - baseline_eval.metrics_validation["accuracy"]), 4
            ),
            "delta_val_cross_entropy": round(
                float(
                    pool[0].evaluation.metrics_validation["cross_entropy"]
                    - baseline_eval.metrics_validation["cross_entropy"]
                ),
                4,
            ),
            "delta_train_to_sm": round(
                float(pool[0].evaluation.targeted_flow_recall["TRAIN_to_SM"] - baseline_eval.targeted_flow_recall["TRAIN_to_SM"]),
                4,
            ),
            "delta_car_to_sm": round(
                float(pool[0].evaluation.targeted_flow_recall["CAR_to_SM"] - baseline_eval.targeted_flow_recall["CAR_to_SM"]),
                4,
            ),
            "llm_usage": init_llm_meta,
        }
    ]

    for round_index in range(1, args.rounds + 1):
        round_call_start = snapshot_chatbot_calls(chatbot)
        round_started_at = time.perf_counter()
        best_elem = pool[0]
        memory_bank = build_memory_bank(pool, args.judgment_ablation)
        action_request, action_meta = build_action_request(
            chatbot=chatbot,
            model_name=chatbot_name(chatbot),
            current_best=best_elem,
            baseline_eval=baseline_eval,
            pool=pool,
            memory_bank=memory_bank,
            round_memory=round_memory,
            allowed_membership_vars=MEMBERSHIP_CANDIDATES,
            allowed_utility_variables=UTILITY_VARIABLE_CANDIDATES,
        )
        write_json(output_dir / "controller_traces" / f"round_{round_index:02d}.json", {"action_request": action_request, **action_meta})
        logger.info(
            "round=%d best=%s val_acc=%.4f val_ce=%.4f pool_size=%d controller_primary=%s controller_mode=%s",
            round_index,
            best_elem.evaluation.proposal_id,
            best_elem.evaluation.metrics_validation["accuracy"],
            best_elem.evaluation.metrics_validation["cross_entropy"],
            len(pool),
            action_request.get("primary_action_family", ""),
            action_request.get("mode", ""),
        )

        improve_proposals, improve_payload, improve_raw, improve_system_prompt = request_improve_proposals(
            chatbot=chatbot,
            baseline_eval=baseline_eval,
            best_elem=best_elem,
            pool=pool,
            memory_bank=memory_bank,
            action_request=action_request,
            judgment_ablation=args.judgment_ablation,
            improve_count=args.improve_proposals,
            max_classes=args.max_classes,
            round_index=round_index,
            seed=args.seed,
        )
        write_trace(
            output_dir / "llm_traces",
            f"improve_round_{round_index:02d}",
            chatbot_name(chatbot),
            improve_system_prompt,
            improve_payload,
            improve_raw,
            improve_proposals,
            llm_meta=build_llm_phase_record(
                phase=f"improve_round_{round_index:02d}",
                started_at=round_started_at,
                chatbot=chatbot,
                start_index=round_call_start,
                extra={"round": round_index, "kind": "improve_trace_partial"},
            ),
        )
        improve_elems = evaluate_proposals(
            proposals=improve_proposals,
            mode="improve",
            base_spec=base_spec,
            data=data,
            baseline_eval=baseline_eval,
            seed=args.seed,
            round_index=round_index,
            lambda_complexity=args.lambda_complexity,
            maxiter=args.screen_maxiter,
            n_starts=args.screen_n_starts,
            logger=logger,
        )

        explore_proposals, explore_payload, explore_raw, explore_system_prompt = request_explore_proposals(
            chatbot=chatbot,
            baseline_eval=baseline_eval,
            pool=pool,
            memory_bank=memory_bank,
            action_request=action_request,
            judgment_ablation=args.judgment_ablation,
            explore_count=args.explore_proposals,
            max_classes=args.max_classes,
            round_index=round_index,
            seed=args.seed,
        )
        write_trace(
            output_dir / "llm_traces",
            f"explore_round_{round_index:02d}",
            chatbot_name(chatbot),
            explore_system_prompt,
            explore_payload,
            explore_raw,
            explore_proposals,
            llm_meta=build_llm_phase_record(
                phase=f"explore_round_{round_index:02d}",
                started_at=round_started_at,
                chatbot=chatbot,
                start_index=round_call_start,
                extra={"round": round_index, "kind": "explore_trace_partial"},
            ),
        )
        explore_elems = evaluate_proposals(
            proposals=explore_proposals,
            mode="explore",
            base_spec=base_spec,
            data=data,
            baseline_eval=baseline_eval,
            seed=args.seed,
            round_index=round_index,
            lambda_complexity=args.lambda_complexity,
            maxiter=args.screen_maxiter,
            n_starts=args.screen_n_starts,
            logger=logger,
        )

        merged = dedupe_pool(pool + improve_elems + explore_elems)
        pool = select_pool(merged, args.pool_size, args.screening_policy)
        pool = ensure_judged(pool, chatbot, baseline_eval, output_dir / "judgment_traces", args.judgment_ablation)
        history_rows.extend(enrich_pool_rows(improve_elems + explore_elems, selected_ids={elem.uid for elem in pool}))
        round_llm_meta = build_llm_phase_record(
            phase=f"round_{round_index:02d}",
            started_at=round_started_at,
            chatbot=chatbot,
            start_index=round_call_start,
            extra={"round": round_index, "kind": "search_round"},
        )
        llm_phase_records.append(round_llm_meta)
        write_round_artifacts(output_dir, round_index, pool, history_rows, memory_bank)
        round_memory.append(build_round_memory_entry(round_index, best_elem, pool[0], action_request, round_llm_meta))
        logger.info(
            "round=%d llm_calls=%d total_tokens=%d llm_elapsed=%.2fs wall_clock=%.2fs",
            round_index,
            round_llm_meta["llm_calls"],
            round_llm_meta["total_tokens"],
            round_llm_meta["llm_elapsed_seconds"],
            round_llm_meta["wall_clock_seconds"],
        )

    best_screened = pool[0]
    final_call_start = snapshot_chatbot_calls(chatbot)
    final_started_at = time.perf_counter()
    final_fit = fit_skeleton(
        data,
        best_screened.evaluation.spec,
        seed=args.seed + 9900,
        lambda_complexity=args.lambda_complexity,
        maxiter=args.final_maxiter,
        n_starts=args.final_n_starts,
    )
    final_eval = evaluate_fit(args.rounds + 1, best_screened.evaluation.proposal_id, best_screened.evaluation.source, data, final_fit)
    final_mechanism = analyze_mechanism_transition(baseline_eval, final_eval, data)
    final_judgment = generate_judgment(
        chatbot,
        final_eval,
        baseline_eval,
        final_mechanism,
        output_dir / "judgment_traces",
        f"final_refit_{best_screened.evaluation.proposal_id}",
        args.judgment_ablation,
    )
    final_elem = PoolElement("final_refit", final_eval, final_judgment, final_mechanism, best_screened.origin, best_screened.mode)
    write_fit_artifacts(output_dir / "final_fit", data, final_fit)
    write_json(output_dir / "final_eval.json", enrich_payload(final_elem))
    final_llm_meta = build_llm_phase_record(
        phase="final_refit",
        started_at=final_started_at,
        chatbot=chatbot,
        start_index=final_call_start,
        extra={"kind": "final_refit"},
    )
    llm_phase_records.append(final_llm_meta)

    summary = {
        "seed": args.seed,
        "baseline": enrich_payload(baseline_elem),
        "best_screened": enrich_payload(best_screened),
        "final_refit": enrich_payload(final_elem),
        "final_pool": [enrich_payload(elem) for elem in pool],
        "memory_bank_final": build_memory_bank(pool, args.judgment_ablation),
        "controller_history": round_memory,
        "history": history_rows,
        "llm_usage": {
            "phases": llm_phase_records,
            "totals": summarize_llm_phase_records(llm_phase_records),
        },
    }
    write_json(output_dir / "summary.json", summary)
    write_json(
        output_dir / "llm_usage_summary.json",
        {
            "provider": args.provider,
            "model": chatbot_name(chatbot),
            "run_wall_clock_seconds": round(time.perf_counter() - run_started_at, 3),
            "phases": llm_phase_records,
            "totals": summarize_llm_phase_records(llm_phase_records),
        },
    )
    pd.DataFrame(flatten_history_rows(history_rows)).to_csv(output_dir / "history.csv", index=False)
    logger.info(
        "final best=%s test_acc=%.4f test_ce=%.4f output_dir=%s",
        final_eval.proposal_id,
        final_eval.metrics_test["accuracy"],
        final_eval.metrics_test["cross_entropy"],
        output_dir,
    )


def evaluate_proposals(
    *,
    proposals: list[SkeletonProposal],
    mode: str,
    base_spec,
    data,
    baseline_eval: SkeletonEval,
    seed: int,
    round_index: int,
    lambda_complexity: float,
    maxiter: int,
    n_starts: int,
    logger,
) -> list[PoolElement]:
    elems: list[PoolElement] = []
    for rank, proposal in enumerate(proposals, start=1):
        spec = instantiate_skeleton(proposal, base_spec)
        fit = fit_skeleton(
            data,
            spec,
            seed=seed + round_index * 100 + (10 if mode == "explore" else 0) + rank,
            lambda_complexity=lambda_complexity,
            maxiter=maxiter,
            n_starts=n_starts,
        )
        evaluation = evaluate_fit(round_index, proposal.proposal_id, proposal.source, data, fit)
        uid = f"{mode}_r{round_index:02d}_{rank:02d}_{safe_token(proposal.proposal_id)}"
        logger.info(
            "round=%d mode=%s proposal=%s success=%s val_acc=%.4f val_ce=%.4f train_to_sm=%.4f car_to_sm=%.4f",
            round_index,
            mode,
            proposal.proposal_id,
            fit.success,
            evaluation.metrics_validation["accuracy"],
            evaluation.metrics_validation["cross_entropy"],
            evaluation.targeted_flow_recall["TRAIN_to_SM"],
            evaluation.targeted_flow_recall["CAR_to_SM"],
        )
        mechanism_transition = analyze_mechanism_transition(baseline_eval, evaluation, data)
        elems.append(PoolElement(uid, evaluation, {}, mechanism_transition, proposal.source, mode))
    return elems


def request_init_proposals(
    *,
    chatbot,
    baseline_eval: SkeletonEval,
    init_count: int,
    max_classes: int,
    seed: int,
    ) -> tuple[list[SkeletonProposal], dict[str, Any], str, str]:
    payload = {
        "task": "stage12_pool_mvp_init",
        "seed": seed,
        "phase": "init",
        "dataset_name": baseline_eval.spec.dataset,
        "domain_text": str(
            get_dataset_profile(baseline_eval.spec.dataset).get("domain_text") or "latent-class choice models"
        ),
        "allowed_num_classes": list(range(2, max_classes + 1)),
        "allowed_membership_vars": MEMBERSHIP_CANDIDATES,
        "allowed_alternatives": ALTERNATIVE_TOKENS,
        "allowed_utility_variables": UTILITY_VARIABLE_CANDIDATES,
        "budget_rules": {
            "max_membership_vars_per_skeleton": 3,
            "max_backbone_terms_per_skeleton": 3,
            "prefer_simple_skeletons": True,
        },
        "baseline_model": sanitized_feedback(baseline_eval),
        "instruction": (
            f"Return exactly {init_count} skeletons. Cover distinct hypothesis types when possible: "
            "membership_axis, class_resolution, and source_or_sink_fix. Use validation evidence only."
        ),
    }
    return propose_skeletons(chatbot, payload, init_count, max_classes, mode="init")


def request_improve_proposals(
    *,
    chatbot,
    baseline_eval: SkeletonEval,
    best_elem: PoolElement,
    pool: list[PoolElement],
    memory_bank: dict[str, Any],
    action_request: dict[str, Any],
    judgment_ablation: str,
    improve_count: int,
    max_classes: int,
    round_index: int,
    seed: int,
) -> tuple[list[SkeletonProposal], dict[str, Any], str, str]:
    anchor = proposer_anchor_snapshot(best_elem)
    payload = {
        "task": "stage12_pool_mvp_improve_executor",
        "seed": seed,
        "round": round_index,
        "phase": "improve",
        "allowed_num_classes": list(range(2, max_classes + 1)),
        "allowed_membership_vars": MEMBERSHIP_CANDIDATES,
        "allowed_alternatives": ALTERNATIVE_TOKENS,
        "allowed_utility_variables": UTILITY_VARIABLE_CANDIDATES,
        "anchor_skeleton": anchor,
        "action_request": action_request,
        "edit_contract": build_edit_contract(
            mode="improve",
            action_request=action_request,
            anchor_num_classes=best_elem.evaluation.spec.num_classes,
            anchor_membership_vars=best_elem.evaluation.spec.membership_vars,
            anchor_utility_signature=utility_signature(best_elem.evaluation.spec),
            max_classes=max_classes,
        ),
        "why_this_round": action_request.get("rationale", [])[:2],
        "instruction": (
            f"Return exactly {improve_count} improved skeletons around the anchor_skeleton. "
            "Treat action_request as binding and edit_contract as hard constraints. "
            "Proposal 1 must follow the primary_action_family. Proposal 2 should follow the secondary_action_family when it is not none. "
            "Do not re-interpret the search history; only execute the requested edit. Use validation evidence only."
        ),
    }
    if judgment_ablation == "structured":
        payload["memory_bank"] = memory_bank
        payload["retrieved_judgment_memory"] = retrieve_judgment_memory(pool=pool[1:], action_request=action_request, limit=3)
    return propose_skeletons(chatbot, payload, improve_count, max_classes, mode="improve")


def request_explore_proposals(
    *,
    chatbot,
    baseline_eval: SkeletonEval,
    pool: list[PoolElement],
    memory_bank: dict[str, Any],
    action_request: dict[str, Any],
    judgment_ablation: str,
    explore_count: int,
    max_classes: int,
    round_index: int,
    seed: int,
) -> tuple[list[SkeletonProposal], dict[str, Any], str, str]:
    anchor = proposer_anchor_snapshot(pool[0])
    payload = {
        "task": "stage12_pool_mvp_explore_executor",
        "seed": seed,
        "round": round_index,
        "phase": "explore",
        "allowed_num_classes": list(range(2, max_classes + 1)),
        "allowed_membership_vars": MEMBERSHIP_CANDIDATES,
        "allowed_alternatives": ALTERNATIVE_TOKENS,
        "allowed_utility_variables": UTILITY_VARIABLE_CANDIDATES,
        "anchor_skeleton": anchor,
        "action_request": action_request,
        "edit_contract": build_edit_contract(
            mode="explore",
            action_request=action_request,
            anchor_num_classes=pool[0].evaluation.spec.num_classes,
            anchor_membership_vars=pool[0].evaluation.spec.membership_vars,
            anchor_utility_signature=utility_signature(pool[0].evaluation.spec),
            max_classes=max_classes,
        ),
        "why_this_round": action_request.get("rationale", [])[:2],
        "existing_pool_signatures": proposer_pool_signatures(pool),
        "instruction": (
            f"Return exactly {explore_count} skeletons that make a directed jump away from the anchor_skeleton. "
            "Treat action_request as binding and edit_contract as hard constraints. "
            "The proposal must differ from existing_pool_signatures while staying compatible with the requested action family. "
            "Do not re-summarize prior rounds; just execute a distinct jump hypothesis."
        ),
    }
    if judgment_ablation == "structured":
        payload["memory_bank"] = memory_bank
        payload["retrieved_judgment_memory"] = retrieve_judgment_memory(pool=pool, action_request=action_request, limit=3)
    return propose_skeletons(chatbot, payload, explore_count, max_classes, mode="explore")


def propose_skeletons(
    chatbot,
    payload: dict[str, Any],
    count: int,
    max_classes: int,
    *,
    mode: str,
) -> tuple[list[SkeletonProposal], dict[str, Any], str, str]:
    if chatbot is None:
        proposals = mock_mode_proposals(payload, count, mode)
        raw = json.dumps({"skeletons": [asdict(item) for item in proposals]}, ensure_ascii=False, indent=2)
        return proposals, payload, raw, "mock system prompt"
    output_schema = {
        "skeletons": [
            {
                "proposal_id": "string",
                "num_classes": 3,
                "membership_vars": ["AGE", "GA"],
                "utility_backbone": [
                    {
                        "alternative": "GENERIC",
                        "variable": "__GENERIC_TT__",
                        "scope": "all_classes",
                    }
                ],
                "target_error_flows": ["TRAIN->SM"],
                "rationale": "one short explanation",
            }
        ]
    }
    domain_text = str(payload.get("domain_text") or "latent-class choice models")
    if mode == "init":
        role_prefix = (
            f"You help generate initial latent-class skeleton hypotheses for {domain_text}. "
            "Use validation-side evidence to cover distinct interpretable directions."
        )
    elif mode == "improve":
        role_prefix = (
            f"You are a controlled skeleton editor for {domain_text}. "
            "Do not re-plan the search. Execute the requested local improve edit around the anchor_skeleton."
        )
    else:
        role_prefix = (
            f"You are a controlled skeleton editor for {domain_text}. "
            "Do not re-plan the search. Execute the requested explore jump away from the anchor_skeleton."
        )
    system_prompt = (
        f"{role_prefix} "
        "Work only from validation-side evidence. Keep proposals interpretable and distinct. "
        "Treat action_request as binding and edit_contract as hard constraints when present. "
        "Return valid JSON only. "
        "The output must exactly match this schema shape: "
        f"{json.dumps(output_schema, ensure_ascii=False)} "
        "Top-level must be an object with key 'skeletons'. "
        "Each skeleton must use the keys proposal_id, num_classes, membership_vars, utility_backbone, target_error_flows, rationale. "
        "Do not return pool objects. Do not return utility_terms. Do not return hypothesis instead of rationale."
    )
    messages = [
        {
            "role": "system",
            "content": system_prompt,
        },
        {"role": "user", "content": json.dumps(round_prompt_numbers(payload), ensure_ascii=False)},
    ]
    last_error = ""
    raw = ""
    for attempt in range(1, 4):
        raw = chatbot.create(messages)
        try:
            proposals = parse_skeletons(raw, count, max_classes)
            if proposals:
                return proposals, payload, raw, system_prompt
            last_error = "Parser returned zero valid skeletons."
        except Exception as exc:
            last_error = str(exc)
        if attempt < 3:
            retry_messages = list(messages)
            retry_messages.append({"role": "assistant", "content": raw})
            retry_messages.append(
                {
                    "role": "user",
                    "content": (
                        "Your previous answer did not satisfy the required JSON schema. "
                        f"Reason: {last_error} "
                        "Please regenerate from scratch. "
                        "Return JSON only, with top-level {'skeletons': [...]} and each utility_backbone term using "
                        "scope exactly 'all_classes' or 'class_<integer>'."
                    ),
                }
            )
            messages = retry_messages
    raise ValueError(
        "Failed to parse LLM skeleton proposals after 3 attempts. "
        f"Mode={mode}. Last error={last_error}. Raw response:\n{raw}"
    )


def generate_judgment(
    chatbot,
    evaluation: SkeletonEval,
    baseline_eval: SkeletonEval,
    mechanism_transition: dict[str, Any],
    trace_dir: Path,
    trace_name: str,
    judgment_ablation: str,
) -> dict[str, Any]:
    trace_dir.mkdir(parents=True, exist_ok=True)
    if judgment_ablation == "none":
        write_json(trace_dir / f"{trace_name}.json", {"payload": {}, "raw_response": None, "parsed": {}, "llm_meta": collect_llm_usage(chatbot, snapshot_chatbot_calls(chatbot))})
        return {}
    payload = build_judgment_payload(evaluation, baseline_eval, mechanism_transition)
    if chatbot is None:
        judgment = heuristic_judgment(evaluation, baseline_eval)
        write_json(trace_dir / f"{trace_name}.json", {"payload": payload, "raw_response": judgment, "parsed": judgment, "llm_meta": collect_llm_usage(chatbot, snapshot_chatbot_calls(chatbot))})
        return judgment
    call_start = snapshot_chatbot_calls(chatbot)
    started_at = time.perf_counter()
    messages = [
        {
            "role": "system",
            "content": (
                "You analyze a latent-class skeleton candidate using validation evidence only. "
                "Your job is to compress mechanism evidence into a short judge summary that guides the next proposal step. "
                "Return JSON with exactly these keys: top_insights, primary_lever, secondary_lever, "
                "suggested_actions, do_not_repeat, unresolved_failure_modes, risk_flags."
            ),
        },
        {"role": "user", "content": json.dumps(round_prompt_numbers(payload), ensure_ascii=False)},
    ]
    raw = ""
    parsed = None
    last_error = ""
    for attempt in range(1, 4):
        raw = chatbot.create(messages)
        parsed = parse_judgment(raw)
        if parsed:
            break
        last_error = "Judgment parser returned invalid or empty JSON."
        if attempt < 3:
            retry_messages = list(messages)
            retry_messages.append({"role": "assistant", "content": raw})
            retry_messages.append(
                {
                    "role": "user",
                    "content": (
                        "Your previous answer was not valid for the required judgment schema. "
                        "Return JSON only with keys: top_insights, primary_lever, secondary_lever, "
                        "suggested_actions, do_not_repeat, unresolved_failure_modes, risk_flags."
                    ),
                }
            )
            messages = retry_messages
    if not parsed:
        parsed = heuristic_judgment(evaluation, baseline_eval)
    write_json(
        trace_dir / f"{trace_name}.json",
        {
            "payload": payload,
            "raw_response": raw,
            "parsed": parsed,
            "llm_meta": build_llm_phase_record(
                phase=f"judgment:{trace_name}",
                started_at=started_at,
                chatbot=chatbot,
                start_index=call_start,
                extra={"attempts": snapshot_chatbot_calls(chatbot) - call_start},
            ),
        },
    )
    return parsed


def build_judgment_payload(
    evaluation: SkeletonEval,
    baseline_eval: SkeletonEval,
    mechanism_transition: dict[str, Any],
) -> dict[str, Any]:
    baseline_flow = baseline_eval.targeted_flow_recall
    current_flow = evaluation.targeted_flow_recall
    diagnosis = diagnose_failure_structure(evaluation)
    labels = failure_mode_labels(evaluation.spec, evaluation.confusion)
    return {
        "task": "stage12_pool_mvp_judgment",
        "skeleton_spec": {
            "proposal_id": evaluation.proposal_id,
            "num_classes": evaluation.spec.num_classes,
            "membership_vars": evaluation.spec.membership_vars,
            "extra_utility_terms": [
                {
                    "alternative": term.alternative or "GENERIC",
                    "variable": term.variable,
                    "target_class": term.target_class,
                }
                for term in evaluation.spec.utility_terms
                if term.variable not in {"__GENERIC_TT__", "__GENERIC_CO__", "__GENERIC_HE__", "SM_SEATS"}
            ],
        },
        "validation_metrics": {
            "accuracy": float(evaluation.metrics_validation["accuracy"]),
            "f1_macro": float(evaluation.metrics_validation.get("f1_macro") or 0.0),
            "cross_entropy": float(evaluation.metrics_validation["cross_entropy"]),
            "auc_macro_ovr": float(evaluation.metrics_validation.get("auc_macro_ovr") or 0.0),
            "ll_validation": float(evaluation.ll_validation),
        },
        "deltas_vs_baseline": {
            "accuracy": float(evaluation.metrics_validation["accuracy"] - baseline_eval.metrics_validation["accuracy"]),
            "cross_entropy": float(evaluation.metrics_validation["cross_entropy"] - baseline_eval.metrics_validation["cross_entropy"]),
            "train_to_sm": float(current_flow["TRAIN_to_SM"] - baseline_flow["TRAIN_to_SM"]),
            "car_to_sm": float(current_flow["CAR_to_SM"] - baseline_flow["CAR_to_SM"]),
        },
        "dominant_error_flows": [
            {"flow": labels["primary_confusion"], "share": float(current_flow["TRAIN_to_SM"])},
            {"flow": labels["secondary_confusion"], "share": float(current_flow["CAR_to_SM"])},
        ],
        "failure_mode_labels": labels,
        "class_failure_notes": summarize_class_failures(evaluation.bad_classes),
        "failure_diagnosis": diagnosis,
        "mechanism_transition": mechanism_transition,
        "instruction": (
            "Return JSON only. Compress the mechanism evidence into a short judge summary. "
            "Identify the main lever for the next step, what not to repeat, and which failure modes remain unresolved. "
            "Use only validation evidence."
        ),
    }


def _coerce_text_list(value: Any, *, limit: int) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        parts = [part.strip(" -\n\t") for part in re.split(r"(?:\n+|(?<=[.!?])\s+)", text) if part.strip(" -\n\t")]
        if not parts:
            parts = [text]
        return parts[:limit]
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()][:limit]
    return [str(value).strip()][:limit]


def parse_judgment(raw: str | dict[str, Any]) -> dict[str, Any] | None:
    if isinstance(raw, dict):
        obj = raw
    else:
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if not match:
            return None
        try:
            obj = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    if not isinstance(obj, dict):
        return None
    term_memory_raw = obj.get("term_memory", [])
    term_memory: list[dict[str, Any]] = []
    if isinstance(term_memory_raw, dict):
        term_memory_raw = [term_memory_raw]
    if isinstance(term_memory_raw, str) and term_memory_raw.strip():
        term_memory = [{"pattern": term_memory_raw.strip(), "status": "mixed"}]
    elif isinstance(term_memory_raw, list):
        for item in term_memory_raw:
            if isinstance(item, dict):
                pattern = str(item.get("pattern", "") or item.get("term", "") or item.get("axis", "")).strip()
                status = str(item.get("status", "mixed")).strip() or "mixed"
                if pattern:
                    term_memory.append({"pattern": pattern, "status": status})
    return {
        "top_insights": _coerce_text_list(obj.get("top_insights", []), limit=4),
        "primary_lever": str(obj.get("primary_lever", "")).strip() or "utility_axis",
        "secondary_lever": str(obj.get("secondary_lever", "")).strip() or "class_resolution",
        "suggested_actions": _coerce_text_list(obj.get("suggested_actions", []), limit=4),
        "do_not_repeat": _coerce_text_list(obj.get("do_not_repeat", []), limit=4),
        "term_memory": term_memory[:6],
        "unresolved_failure_modes": _coerce_text_list(obj.get("unresolved_failure_modes", []), limit=4),
        "risk_flags": _coerce_text_list(obj.get("risk_flags", []), limit=6),
    }


def heuristic_judgment(evaluation: SkeletonEval, baseline_eval: SkeletonEval) -> dict[str, Any]:
    flow = evaluation.targeted_flow_recall
    base_flow = baseline_eval.targeted_flow_recall
    diagnosis = diagnose_failure_structure(evaluation)
    labels = failure_mode_labels(evaluation.spec, evaluation.confusion)
    membership_signature = "+".join(evaluation.spec.membership_vars) or "baseline_membership"
    top_insights: list[str] = []
    if flow["TRAIN_to_SM"] < base_flow["TRAIN_to_SM"]:
        top_insights.append(f"{labels['primary_confusion']} is reduced relative to baseline.")
    if flow["CAR_to_SM"] < base_flow["CAR_to_SM"]:
        top_insights.append(f"{labels['secondary_confusion']} is reduced relative to baseline.")
    if diagnosis["n_overconcentrated_classes"] > 0:
        top_insights.append(f"{labels['dominant_sink_choice']} remains unresolved in at least one class.")
    if not top_insights:
        top_insights.append("The skeleton remains close to baseline behavior and has limited structural gain.")
    suggested_actions: list[str] = []
    primary_lever = "utility_axis"
    secondary_lever = "class_resolution"
    if diagnosis["likely_membership_issue"]:
        suggested_actions.append("Try a different membership axis before adding more utility slots.")
        primary_lever = "membership_axis"
    if diagnosis["likely_utility_axis_issue"]:
        suggested_actions.append("Prefer source/sink-aware refinement over generic term growth.")
        primary_lever = "utility_axis"
    if flow["TRAIN_to_SM"] > 0.62 or flow["CAR_to_SM"] > 0.62:
        suggested_actions.append(f"Increase class resolution or contrastive separation against {labels['dominant_sink_choice']}.")
        secondary_lever = "class_resolution"
    if not suggested_actions:
        suggested_actions.append("Refine the current class structure conservatively.")
    term_memory = [{"pattern": membership_signature, "status": "useful" if flow["TRAIN_to_SM"] < base_flow["TRAIN_to_SM"] and flow["CAR_to_SM"] < base_flow["CAR_to_SM"] else "mixed"}]
    do_not_repeat: list[str] = []
    risk_flags: list[str] = []
    if diagnosis["one_sided_train_collapse"]:
        risk_flags.append("one_sided_train_fix")
        do_not_repeat.append(f"{labels['primary_confusion']}-only fixes that worsen balance")
    if diagnosis["one_sided_car_collapse"]:
        risk_flags.append("one_sided_car_fix")
        do_not_repeat.append(f"{labels['secondary_confusion']}-only fixes that worsen balance")
    if diagnosis["n_overconcentrated_classes"] > 0:
        risk_flags.append("class_overconcentration")
        do_not_repeat.append(f"3-class variants with unresolved {labels['dominant_sink_choice']}")
    unresolved = []
    if flow["TRAIN_to_SM"] > 0.58:
        unresolved.append(labels["primary_confusion"])
    if flow["CAR_to_SM"] > 0.62:
        unresolved.append(labels["secondary_confusion"])
    if not unresolved:
        unresolved.append("none_major")
    return {
        "top_insights": top_insights[:4],
        "primary_lever": primary_lever,
        "secondary_lever": secondary_lever,
        "suggested_actions": suggested_actions[:4],
        "do_not_repeat": do_not_repeat[:4],
        "term_memory": term_memory,
        "unresolved_failure_modes": unresolved[:4],
        "risk_flags": risk_flags[:6],
    }


def build_memory_bank(pool: list[PoolElement], judgment_ablation: str) -> dict[str, Any]:
    useful: dict[str, int] = {}
    risky: dict[str, int] = {}
    if judgment_ablation == "structured":
        for elem in pool:
            for item in elem.judgment.get("term_memory", []):
                pattern = str(item.get("pattern", "")).strip()
                status = str(item.get("status", "")).strip().lower()
                if not pattern:
                    continue
                if status in {"useful", "mixed"}:
                    useful[pattern] = useful.get(pattern, 0) + 1
                if status in {"risky", "mixed"}:
                    risky[pattern] = risky.get(pattern, 0) + 1
            for item in elem.judgment.get("do_not_repeat", []):
                pattern = str(item).strip()
                if pattern:
                    risky[pattern] = risky.get(pattern, 0) + 1
            for flag in elem.judgment.get("risk_flags", []):
                risky[str(flag)] = risky.get(str(flag), 0) + 1
    best = pool[0]
    best_flow = best.evaluation.targeted_flow_recall
    labels = failure_mode_labels(best.evaluation.spec, best.evaluation.confusion)
    unresolved: list[str] = []
    if best_flow["TRAIN_to_SM"] > 0.58:
        unresolved.append(labels["primary_confusion"])
    if best_flow["CAR_to_SM"] > 0.62:
        unresolved.append(labels["secondary_confusion"])
    if not unresolved:
        unresolved.append("none_major")
    return {
        "useful_patterns": [{"pattern": k, "count": v} for k, v in sorted(useful.items(), key=lambda kv: (-kv[1], kv[0]))[:3]],
        "risky_patterns": [{"pattern": k, "count": v} for k, v in sorted(risky.items(), key=lambda kv: (-kv[1], kv[0]))[:3]],
        "unresolved_failure_modes": unresolved,
    }


def retrieve_judgment_memory(
    *,
    pool: list[PoolElement],
    action_request: dict[str, Any],
    limit: int,
) -> list[dict[str, Any]]:
    query_parts = [
        str(action_request.get("primary_action_family", "")),
        str(action_request.get("secondary_action_family", "")),
        str(action_request.get("target_failure_mode", "")),
        str(action_request.get("objective_profile", "")),
        " ".join(str(v) for v in action_request.get("preferred_variables", [])[:3]),
    ]
    query_tokens = {
        token.lower()
        for part in query_parts
        for token in re.split(r"[^A-Za-z0-9_]+", part)
        if token
    }
    if not query_tokens:
        query_tokens = {"primary", "secondary", "sink", "global"}

    retrieved: list[tuple[int, dict[str, Any]]] = []
    for elem in pool:
        judgment = elem.judgment or {}
        candidates = [
            ("top_insight", item) for item in judgment.get("top_insights", [])[:2]
        ] + [
            ("do_not_repeat", item) for item in judgment.get("do_not_repeat", [])[:2]
        ] + [
            ("unresolved_failure_mode", item) for item in judgment.get("unresolved_failure_modes", [])[:2]
        ] + [
            ("risk_flag", item) for item in judgment.get("risk_flags", [])[:2]
        ]
        primary = str(judgment.get("primary_lever", "")).strip()
        if primary:
            candidates.append(("primary_lever", primary))
        for item_type, text in candidates:
            text = str(text).strip()
            if not text:
                continue
            text_tokens = {
                token.lower()
                for token in re.split(r"[^A-Za-z0-9_]+", text)
                if token
            }
            overlap = len(query_tokens & text_tokens)
            if overlap <= 0 and item_type not in {"do_not_repeat", "unresolved_failure_mode"}:
                continue
            retrieved.append(
                (
                    overlap,
                    {
                        "proposal_id": elem.evaluation.proposal_id,
                        "mode": elem.mode,
                        "type": item_type,
                        "text": text,
                    },
                )
            )
    retrieved.sort(key=lambda item: (-item[0], item[1]["proposal_id"], item[1]["type"], item[1]["text"]))
    deduped: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for _, item in retrieved:
        key = (item["proposal_id"], item["type"], item["text"])
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
        if len(deduped) >= limit:
            break
    return deduped


def proposer_anchor_snapshot(elem: PoolElement) -> dict[str, Any]:
    evaluation = elem.evaluation
    return {
        "proposal_id": evaluation.proposal_id,
        "mode": elem.mode,
        "num_classes": evaluation.spec.num_classes,
        "membership_vars": evaluation.spec.membership_vars,
        "utility_signature": utility_signature(evaluation.spec),
        "validation_metrics": {
            "accuracy": round(float(evaluation.metrics_validation["accuracy"]), 4),
            "cross_entropy": round(float(evaluation.metrics_validation["cross_entropy"]), 4),
            "auc_macro_ovr": round(float(evaluation.metrics_validation.get("auc_macro_ovr") or 0.0), 4),
        },
        "targeted_flow_recall": public_targeted_flow_recall(evaluation.targeted_flow_recall),
    }


def proposer_pool_signatures(pool: list[PoolElement]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for elem in pool[:4]:
        evaluation = elem.evaluation
        rows.append(
            {
                "proposal_id": evaluation.proposal_id,
                "num_classes": evaluation.spec.num_classes,
                "membership_vars": evaluation.spec.membership_vars,
                "utility_signature": utility_signature(evaluation.spec),
            }
        )
    return rows


def build_edit_contract(
    *,
    mode: str,
    action_request: dict[str, Any],
    anchor_num_classes: int,
    anchor_membership_vars: list[str],
    anchor_utility_signature: list[str],
    max_classes: int,
) -> dict[str, Any]:
    primary = str(action_request.get("primary_action_family", "utility_axis"))
    secondary = str(action_request.get("secondary_action_family", "none"))
    contract: dict[str, Any] = {
        "mode": mode,
        "primary_action_family": primary,
        "secondary_action_family": secondary,
        "anchor_num_classes": anchor_num_classes,
        "anchor_membership_vars": list(anchor_membership_vars),
        "anchor_utility_signature": list(anchor_utility_signature),
        "max_new_utility_terms": 2,
        "max_membership_var_changes": 1,
        "must_respect_forbidden_moves": True,
    }
    if primary == "utility_axis":
        contract.update(
            {
                "must_keep_num_classes": True,
                "must_keep_membership_vars": True,
                "must_change_utility_signature": True,
                "preferred_change_budget": "utility_only",
            }
        )
    elif primary == "membership_axis":
        contract.update(
            {
                "must_keep_num_classes": True,
                "must_keep_utility_signature": True,
                "must_change_membership_vars": True,
                "preferred_change_budget": "membership_only",
            }
        )
    elif primary == "class_resolution":
        contract.update(
            {
                "must_change_num_classes": True,
                "allowed_num_classes_after_edit": sorted(
                    set(
                        klass
                        for klass in [anchor_num_classes - 1, anchor_num_classes + 1, anchor_num_classes, max_classes]
                        if 2 <= klass <= max_classes
                    )
                ),
                "preferred_change_budget": "class_resolution_first",
            }
        )
    else:
        contract.update(
            {
                "preferred_change_budget": "flexible",
            }
        )
    if mode == "explore":
        contract["must_differ_from_anchor"] = True
        contract["prefer_distinct_pool_signature"] = True
    return contract


def sanitized_feedback(evaluation: SkeletonEval) -> dict[str, Any]:
    feedback = build_iteration_feedback(evaluation)
    metrics = dict(feedback.get("metrics", {}))
    metrics.pop("test_accuracy", None)
    metrics.pop("test_cross_entropy", None)
    metrics.pop("ll_test", None)
    feedback["metrics"] = metrics
    return feedback


def utility_signature(spec) -> list[str]:
    rows: list[str] = []
    for term in spec.utility_terms:
        alt = term.alternative or "GENERIC"
        scope = "all" if term.target_class is None else f"class{int(term.target_class)}"
        rows.append(f"{alt}:{term.variable}@{scope}")
    return rows[:8]


def infer_action_family_from_specs(previous_eval: SkeletonEval, next_eval: SkeletonEval) -> str:
    previous_terms = {
        (term.alternative or "GENERIC", term.variable, term.target_class) for term in previous_eval.spec.utility_terms
    }
    next_terms = {(term.alternative or "GENERIC", term.variable, term.target_class) for term in next_eval.spec.utility_terms}
    if next_eval.spec.num_classes != previous_eval.spec.num_classes:
        return "class_resolution"
    if next_terms != previous_terms:
        return "utility_axis"
    if list(next_eval.spec.membership_vars) != list(previous_eval.spec.membership_vars):
        return "membership_axis"
    return "none"


def build_round_memory_entry(
    round_index: int,
    previous_best: PoolElement,
    new_best: PoolElement,
    action_request: dict[str, Any],
    llm_usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    prev_eval = previous_best.evaluation
    new_eval = new_best.evaluation
    delta_acc = float(new_eval.metrics_validation["accuracy"] - prev_eval.metrics_validation["accuracy"])
    delta_ce = float(new_eval.metrics_validation["cross_entropy"] - prev_eval.metrics_validation["cross_entropy"])
    delta_train = float(new_eval.targeted_flow_recall["TRAIN_to_SM"] - prev_eval.targeted_flow_recall["TRAIN_to_SM"])
    delta_car = float(new_eval.targeted_flow_recall["CAR_to_SM"] - prev_eval.targeted_flow_recall["CAR_to_SM"])
    if new_best.evaluation.proposal_id == previous_best.evaluation.proposal_id:
        outcome_type = "no_new_best"
    elif delta_acc > 0.002 or delta_ce < -0.002:
        outcome_type = "strong_gain"
    elif delta_acc > 0.0 or delta_ce < 0.0:
        outcome_type = "weak_gain"
    else:
        outcome_type = "tradeoff_or_regression"
    return {
        "round": round_index,
        "controller_mode": action_request.get("mode"),
        "controller_primary_action_family": action_request.get("primary_action_family"),
        "controller_target_failure_mode": action_request.get("target_failure_mode"),
        "best_proposal_id": new_eval.proposal_id,
        "best_mode": new_best.mode,
        "best_action_family": infer_action_family_from_specs(prev_eval, new_eval),
        "outcome_type": outcome_type,
        "delta_val_accuracy": round(delta_acc, 4),
        "delta_val_cross_entropy": round(delta_ce, 4),
        "delta_train_to_sm": round(delta_train, 4),
        "delta_car_to_sm": round(delta_car, 4),
        "llm_usage": llm_usage or {},
    }


def pool_digest(pool: list[PoolElement]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for elem in pool:
        evaluation = elem.evaluation
        diagnosis = diagnose_failure_structure(evaluation)
        public_flow = public_targeted_flow_recall(evaluation.targeted_flow_recall)
        rows.append(
            {
                "proposal_id": evaluation.proposal_id,
                "origin": elem.origin,
                "mode": elem.mode,
                "num_classes": evaluation.spec.num_classes,
                "membership_vars": evaluation.spec.membership_vars,
                "utility_signature": utility_signature(evaluation.spec),
                "validation_accuracy": round(float(evaluation.metrics_validation["accuracy"]), 4),
                "validation_cross_entropy": round(float(evaluation.metrics_validation["cross_entropy"]), 4),
                "validation_auc_macro_ovr": round(float(evaluation.metrics_validation.get("auc_macro_ovr") or 0.0), 4),
                "targeted_flow_recall": public_flow,
                "failure_diagnosis": {
                    "likely_membership_issue": bool(diagnosis.get("likely_membership_issue", False)),
                    "likely_utility_axis_issue": bool(diagnosis.get("likely_utility_axis_issue", False)),
                    "n_overconcentrated_classes": int(diagnosis.get("n_overconcentrated_classes", 0)),
                    "n_redundant_axes": int(diagnosis.get("n_redundant_axes", 0)),
                },
            }
        )
    return rows


def prompt_eval_snapshot(elem: PoolElement) -> dict[str, Any]:
    evaluation = elem.evaluation
    diagnosis = diagnose_failure_structure(evaluation)
    return {
        "proposal_id": evaluation.proposal_id,
        "origin": elem.origin,
        "mode": elem.mode,
        "num_classes": evaluation.spec.num_classes,
        "membership_vars": evaluation.spec.membership_vars,
        "utility_signature": utility_signature(evaluation.spec),
        "validation_metrics": {
            "accuracy": round(float(evaluation.metrics_validation["accuracy"]), 4),
            "cross_entropy": round(float(evaluation.metrics_validation["cross_entropy"]), 4),
            "auc_macro_ovr": round(float(evaluation.metrics_validation.get("auc_macro_ovr") or 0.0), 4),
            "ll_validation": round(float(evaluation.ll_validation), 4),
        },
        "targeted_flow_recall": public_targeted_flow_recall(evaluation.targeted_flow_recall),
        "failure_diagnosis": {
            "likely_membership_issue": bool(diagnosis.get("likely_membership_issue", False)),
            "likely_utility_axis_issue": bool(diagnosis.get("likely_utility_axis_issue", False)),
            "competition_focus": list(diagnosis.get("competition_focus", [])),
            "n_overconcentrated_classes": int(diagnosis.get("n_overconcentrated_classes", 0)),
            "n_redundant_axes": int(diagnosis.get("n_redundant_axes", 0)),
        },
        "class_failure_notes": summarize_class_failures(evaluation.bad_classes),
    }


def select_pool(candidates: list[PoolElement], pool_size: int, screening_policy: str) -> list[PoolElement]:
    ranked = sorted(candidates, key=lambda elem: selection_key(elem.evaluation, screening_policy), reverse=True)
    selected: list[PoolElement] = []
    seen = set()
    for elem in ranked:
        signature = (
            elem.evaluation.spec.num_classes,
            tuple(elem.evaluation.spec.membership_vars),
            tuple((t.alternative, t.variable, t.target_class) for t in elem.evaluation.spec.utility_terms),
        )
        if signature in seen:
            continue
        seen.add(signature)
        selected.append(elem)
        if len(selected) >= pool_size:
            break
    return selected


def dedupe_pool(candidates: list[PoolElement]) -> list[PoolElement]:
    best_by_signature: dict[tuple[Any, ...], PoolElement] = {}
    for elem in candidates:
        signature = (
            elem.evaluation.spec.num_classes,
            tuple(elem.evaluation.spec.membership_vars),
            tuple((t.alternative, t.variable, t.target_class) for t in elem.evaluation.spec.utility_terms),
        )
        previous = best_by_signature.get(signature)
        if previous is None or selection_key(elem.evaluation, "balanced_v2") > selection_key(previous.evaluation, "balanced_v2"):
            best_by_signature[signature] = elem
    return list(best_by_signature.values())


def ensure_judged(
    pool: list[PoolElement],
    chatbot,
    baseline_eval: SkeletonEval,
    trace_dir: Path,
    judgment_ablation: str,
) -> list[PoolElement]:
    trace_dir.mkdir(parents=True, exist_ok=True)
    judged: list[PoolElement] = []
    for elem in pool:
        if not elem.judgment:
            judgment = generate_judgment(
                chatbot,
                elem.evaluation,
                baseline_eval,
                elem.mechanism_transition,
                trace_dir,
                f"{elem.uid}",
                judgment_ablation,
            )
            judged.append(PoolElement(elem.uid, elem.evaluation, judgment, elem.mechanism_transition, elem.origin, elem.mode))
        else:
            judged.append(elem)
    return judged


def enrich_payload(elem: PoolElement, *, in_pool: bool | None = None) -> dict[str, Any]:
    payload = eval_payload(elem.evaluation)
    payload["origin"] = elem.origin
    payload["mode"] = elem.mode
    payload["judgment"] = elem.judgment
    payload["mechanism_transition"] = elem.mechanism_transition
    if in_pool is not None:
        payload["in_pool_after_selection"] = in_pool
    return payload


def enrich_pool_rows(elements: list[PoolElement], *, selected_ids: set[str]) -> list[dict[str, Any]]:
    return [enrich_payload(elem, in_pool=elem.uid in selected_ids) for elem in elements]


def flatten_history_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    flat = flatten_eval_rows(rows)
    for out_row, row in zip(flat, rows, strict=False):
        out_row["origin"] = row.get("origin")
        out_row["mode"] = row.get("mode")
        out_row["in_pool_after_selection"] = row.get("in_pool_after_selection")
        judgment = row.get("judgment", {})
        mechanism = row.get("mechanism_transition", {})
        pressure = mechanism.get("mechanism_pressure_delta", {}).get("delta_old_minus_new", {})
        out_row["judgment_top_insights"] = " | ".join(judgment.get("top_insights", []))
        out_row["judgment_primary_lever"] = judgment.get("primary_lever")
        out_row["judgment_secondary_lever"] = judgment.get("secondary_lever")
        out_row["judgment_suggested_actions"] = " | ".join(judgment.get("suggested_actions", []))
        out_row["judgment_risk_flags"] = " | ".join(judgment.get("risk_flags", []))
        out_row["mechanism_membership_pressure_delta"] = pressure.get("membership_axis_pressure")
        out_row["mechanism_utility_pressure_delta"] = pressure.get("utility_axis_pressure")
        out_row["mechanism_resolution_pressure_delta"] = pressure.get("class_resolution_pressure")
        out_row["mechanism_sm_sink_pressure_delta"] = pressure.get("sm_sink_pressure")
        out_row["mechanism_top_hint"] = " | ".join(mechanism.get("attribution_hints", [])[:2])
    return flat


def write_round_artifacts(output_dir: Path, round_index: int, pool: list[PoolElement], history_rows: list[dict[str, Any]], memory_bank: dict[str, Any] | None = None) -> None:
    round_dir = output_dir / "pool_rounds"
    round_dir.mkdir(parents=True, exist_ok=True)
    write_json(round_dir / f"round_{round_index:02d}_pool.json", {"rows": [enrich_payload(elem) for elem in pool], "memory_bank": memory_bank or {}})
    pd.DataFrame(flatten_history_rows(history_rows)).to_csv(output_dir / "history.csv", index=False)


def parse_skeletons(raw: str, proposals_per_iter: int, max_classes: int) -> list[SkeletonProposal]:
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not match:
        return []
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    items = obj.get("skeletons", [])
    if not isinstance(items, list):
        return []
    rows: list[SkeletonProposal] = []
    for idx, item in enumerate(items[:proposals_per_iter], start=1):
        if not isinstance(item, dict):
            continue
        num_classes = int(item.get("num_classes", 2))
        if num_classes < 2 or num_classes > max_classes:
            continue
        membership_vars = [str(x) for x in item.get("membership_vars", []) if str(x) in MEMBERSHIP_CANDIDATES]
        utility_backbone: list[dict[str, Any]] = []
        for term in item.get("utility_backbone", [])[:MAX_UTILITY_BACKBONE_TERMS]:
            if not isinstance(term, dict):
                continue
            alt = str(term.get("alternative", "GENERIC")).upper()
            var = str(term.get("variable", ""))
            scope = str(term.get("scope", "all_classes"))
            if alt not in ALTERNATIVE_TOKENS or var not in UTILITY_VARIABLE_CANDIDATES:
                continue
            if scope != "all_classes" and not re.fullmatch(r"class_\d+", scope):
                raise ValueError(
                    "Invalid utility_backbone scope in LLM proposal. "
                    f"Expected 'all_classes' or 'class_<integer>', got '{scope}'. "
                    f"Proposal={item.get('proposal_id')!r}, term={term!r}"
                )
            utility_backbone.append({"alternative": alt, "variable": var, "scope": scope})
        rows.append(
            SkeletonProposal(
                proposal_id=str(item.get("proposal_id") or f"{safe_token(str(item.get('hypothesis_type', 'skel')))}_{idx}"),
                num_classes=num_classes,
                membership_vars=membership_vars,
                utility_backbone=utility_backbone,
                target_error_flows=[str(x) for x in item.get("target_error_flows", [])][:3],
                rationale=str(item.get("rationale") or item.get("delta_from_current_best") or ""),
                source="llm",
            )
        )
    return rows


def mock_mode_proposals(payload: dict[str, Any], count: int, mode: str) -> list[SkeletonProposal]:
    dataset_name = str(payload.get("dataset_name") or "swissmetro")
    if dataset_name == "vaccine":
        vaccine_proposals = {
            "improve": [
                SkeletonProposal(
                    proposal_id="improve_trust_age_3c",
                    num_classes=3,
                    membership_vars=["age", "have_university_degree"],
                    utility_backbone=[],
                    target_error_flows=["UNVAX->VAX_NO_BOOSTER", "UNVAX->BOOSTER"],
                    rationale="Tighten the latent split around age and education before adding utility patches.",
                    source="mock",
                ),
                SkeletonProposal(
                    proposal_id="improve_income_trust_3c",
                    num_classes=3,
                    membership_vars=["income_below_median", "trust_science"],
                    utility_backbone=[],
                    target_error_flows=["UNVAX->BOOSTER"],
                    rationale="Use a compact trust and income segmentation to separate hesitant and boosted respondents.",
                    source="mock",
                ),
            ],
            "explore": [
                SkeletonProposal(
                    proposal_id="explore_healthcare_4c",
                    num_classes=4,
                    membership_vars=["healthcare_worker", "age"],
                    utility_backbone=[],
                    target_error_flows=["UNVAX->BOOSTER"],
                    rationale="Explore a healthcare-sensitive class expansion distinct from the current anchor.",
                    source="mock",
                )
            ],
            "init": [
                SkeletonProposal(
                    proposal_id="init_age_edu_3c",
                    num_classes=3,
                    membership_vars=["age", "have_university_degree"],
                    utility_backbone=[],
                    target_error_flows=["UNVAX->VAX_NO_BOOSTER", "UNVAX->BOOSTER"],
                    rationale="Separate broad uptake segments with age and education.",
                    source="mock",
                ),
                SkeletonProposal(
                    proposal_id="init_trust_income_3c",
                    num_classes=3,
                    membership_vars=["income_below_median", "trust_science"],
                    utility_backbone=[],
                    target_error_flows=["UNVAX->BOOSTER"],
                    rationale="Use trust and income to probe a compact vaccine-hesitancy segmentation.",
                    source="mock",
                ),
                SkeletonProposal(
                    proposal_id="init_healthcare_4c",
                    num_classes=4,
                    membership_vars=["healthcare_worker", "age", "gender"],
                    utility_backbone=[],
                    target_error_flows=["dominant_sink_choice", "UNVAX->BOOSTER"],
                    rationale="Use a richer class-resolution hypothesis to separate healthcare-linked uptake regimes.",
                    source="mock",
                ),
            ],
        }
        return vaccine_proposals["init" if mode not in {"improve", "explore"} else mode][:count]
    if dataset_name in {"energy_california", "energy_us_multi"}:
        energy_proposals = {
            "improve": [
                SkeletonProposal(
                    proposal_id="improve_state_price_3c",
                    num_classes=3,
                    membership_vars=["state"],
                    utility_backbone=[],
                    target_error_flows=["PLAN_A->PLAN_B", "PLAN_B->PLAN_A"],
                    rationale="Separate a compact price-versus-energy-mix split before adding richer utility patches.",
                    source="mock",
                ),
                SkeletonProposal(
                    proposal_id="improve_state_green_3c",
                    num_classes=3,
                    membership_vars=["state"],
                    utility_backbone=[],
                    target_error_flows=["PLAN_A->PLAN_B"],
                    rationale="Keep membership simple and probe a greener preference segmentation around the current anchor.",
                    source="mock",
                ),
            ],
            "explore": [
                SkeletonProposal(
                    proposal_id="explore_energy_mix_4c",
                    num_classes=4,
                    membership_vars=["state"],
                    utility_backbone=[],
                    target_error_flows=["PLAN_A->PLAN_B", "PLAN_B->PLAN_A"],
                    rationale="Explore a higher-resolution split between price-sensitive, pro-renewable, and anti-nuclear households.",
                    source="mock",
                )
            ],
            "init": [
                SkeletonProposal(
                    proposal_id="init_state_price_3c",
                    num_classes=3,
                    membership_vars=["state"],
                    utility_backbone=[],
                    target_error_flows=["PLAN_A->PLAN_B", "PLAN_B->PLAN_A"],
                    rationale="Probe a compact segmentation between price-sensitive and energy-mix-sensitive households.",
                    source="mock",
                ),
                SkeletonProposal(
                    proposal_id="init_state_green_3c",
                    num_classes=3,
                    membership_vars=["state"],
                    utility_backbone=[],
                    target_error_flows=["PLAN_A->PLAN_B"],
                    rationale="Use a simple state-conditioned split to search for a green-preference latent class.",
                    source="mock",
                ),
                SkeletonProposal(
                    proposal_id="init_energy_mix_4c",
                    num_classes=4,
                    membership_vars=["state"],
                    utility_backbone=[],
                    target_error_flows=["PLAN_A->PLAN_B", "PLAN_B->PLAN_A"],
                    rationale="Use a richer class-resolution hypothesis to separate price, renewable, and nuclear tradeoff regimes.",
                    source="mock",
                ),
            ],
        }
        return energy_proposals["init" if mode not in {"improve", "explore"} else mode][:count]
    if dataset_name == "stoves":
        stoves_proposals = {
            "improve": [
                SkeletonProposal(
                    proposal_id="improve_patience_risk_3c",
                    num_classes=3,
                    membership_vars=["mostpatient", "mostrisk"],
                    utility_backbone=[],
                    target_error_flows=["ALT1->ALT3", "ALT2->ALT3"],
                    rationale="Tighten the split between status-quo-prone households and households more open to improved stoves.",
                    source="mock",
                ),
                SkeletonProposal(
                    proposal_id="improve_exp_education_3c",
                    num_classes=3,
                    membership_vars=["total_exp", "educhh"],
                    utility_backbone=[],
                    target_error_flows=["ALT1->ALT3"],
                    rationale="Use expenditure and education to separate affordability-driven and awareness-driven adoption.",
                    source="mock",
                ),
            ],
            "explore": [
                SkeletonProposal(
                    proposal_id="explore_female_patience_4c",
                    num_classes=4,
                    membership_vars=["female_hh", "mostpatient", "total_exp"],
                    utility_backbone=[],
                    target_error_flows=["ALT1->ALT3", "ALT2->ALT3"],
                    rationale="Explore a richer split between smoke-sensitive households, patient adopters, and traditional-stove loyalists.",
                    source="mock",
                )
            ],
            "init": [
                SkeletonProposal(
                    proposal_id="init_patience_risk_3c",
                    num_classes=3,
                    membership_vars=["mostpatient", "mostrisk"],
                    utility_backbone=[],
                    target_error_flows=["ALT1->ALT3", "ALT2->ALT3"],
                    rationale="Probe a compact segmentation between patient adopters, risk-sensitive households, and status-quo users.",
                    source="mock",
                ),
                SkeletonProposal(
                    proposal_id="init_exp_education_3c",
                    num_classes=3,
                    membership_vars=["total_exp", "educhh"],
                    utility_backbone=[],
                    target_error_flows=["ALT1->ALT3"],
                    rationale="Use expenditure and education to search for affordability-driven improved-stove adoption.",
                    source="mock",
                ),
                SkeletonProposal(
                    proposal_id="init_female_patience_4c",
                    num_classes=4,
                    membership_vars=["female_hh", "mostpatient", "total_exp"],
                    utility_backbone=[],
                    target_error_flows=["ALT1->ALT3", "ALT2->ALT3"],
                    rationale="Use richer class resolution to separate smoke-sensitive households from strong traditional-stove inertia.",
                    source="mock",
                ),
            ],
        }
        return stoves_proposals["init" if mode not in {"improve", "explore"} else mode][:count]
    if dataset_name == "fish":
        fish_proposals = {
            "improve": [
                SkeletonProposal(
                    proposal_id="improve_sustainability_optout_3c",
                    num_classes=3,
                    membership_vars=["sust_concern", "no_optout"],
                    utility_backbone=[],
                    target_error_flows=["ALT1->NO_CHOICE", "ALT2->NO_CHOICE"],
                    rationale="Tighten the split between sustainability-sensitive buyers and opt-out prone consumers.",
                    source="mock",
                ),
                SkeletonProposal(
                    proposal_id="improve_ethnocentric_income_3c",
                    num_classes=3,
                    membership_vars=["CETSCALE", "high_income"],
                    utility_backbone=[],
                    target_error_flows=["ALT1->NO_CHOICE", "ALT2->NO_CHOICE"],
                    rationale="Use ethnocentrism and income to separate origin-sensitive product uptake.",
                    source="mock",
                ),
            ],
            "explore": [
                SkeletonProposal(
                    proposal_id="explore_consumption_degree_4c",
                    num_classes=4,
                    membership_vars=["high_cons", "degree"],
                    utility_backbone=[],
                    target_error_flows=["NO_CHOICE", "ALT1->NO_CHOICE"],
                    rationale="Explore a richer split between habitual fish consumers and more selective certified-product buyers.",
                    source="mock",
                )
            ],
            "init": [
                SkeletonProposal(
                    proposal_id="init_sustainability_optout_3c",
                    num_classes=3,
                    membership_vars=["sust_concern", "no_optout"],
                    utility_backbone=[],
                    target_error_flows=["ALT1->NO_CHOICE", "ALT2->NO_CHOICE"],
                    rationale="Separate broad product-vs-no-choice segments with sustainability concern and opt-out tendency.",
                    source="mock",
                ),
                SkeletonProposal(
                    proposal_id="init_ethnocentric_income_3c",
                    num_classes=3,
                    membership_vars=["CETSCALE", "high_income"],
                    utility_backbone=[],
                    target_error_flows=["ALT1->NO_CHOICE", "ALT2->NO_CHOICE"],
                    rationale="Probe an origin-sensitive segmentation using ethnocentrism and income.",
                    source="mock",
                ),
                SkeletonProposal(
                    proposal_id="init_consumption_degree_4c",
                    num_classes=4,
                    membership_vars=["high_cons", "degree", "female"],
                    utility_backbone=[],
                    target_error_flows=["NO_CHOICE", "ALT2->NO_CHOICE"],
                    rationale="Use richer class resolution to separate frequent consumers, certified-preference buyers, and opt-out behavior.",
                    source="mock",
                ),
            ],
        }
        return fish_proposals["init" if mode not in {"improve", "explore"} else mode][:count]
    if dataset_name == "drug":
        drug_proposals = {
            "improve": [
                SkeletonProposal(
                    proposal_id="improve_quality_regular_3c",
                    num_classes=3,
                    membership_vars=["attitude_quality", "regular_user"],
                    utility_backbone=[],
                    target_error_flows=["ALT1->ALT2", "ALT3->ALT4"],
                    rationale="Tighten the split between quality-sensitive respondents and price-sensitive regular users.",
                    source="mock",
                ),
                SkeletonProposal(
                    proposal_id="improve_patent_over50_3c",
                    num_classes=3,
                    membership_vars=["attitude_patent", "over_50"],
                    utility_backbone=[],
                    target_error_flows=["ALT1->ALT2"],
                    rationale="Use patent attitudes and age to separate brand-oriented respondents from value seekers.",
                    source="mock",
                ),
            ],
            "explore": [
                SkeletonProposal(
                    proposal_id="explore_ingredients_dominance_4c",
                    num_classes=4,
                    membership_vars=["attitude_ingredients", "attitude_dominance"],
                    utility_backbone=[],
                    target_error_flows=["ALT1->ALT2", "ALT3->ALT4"],
                    rationale="Explore a higher-resolution split between ingredient-sensitive, premium-brand, and value-oriented respondents.",
                    source="mock",
                )
            ],
            "init": [
                SkeletonProposal(
                    proposal_id="init_quality_regular_3c",
                    num_classes=3,
                    membership_vars=["attitude_quality", "regular_user"],
                    utility_backbone=[],
                    target_error_flows=["ALT1->ALT2", "ALT3->ALT4"],
                    rationale="Separate broad premium-versus-value preference segments with quality attitude and regular usage.",
                    source="mock",
                ),
                SkeletonProposal(
                    proposal_id="init_patent_over50_3c",
                    num_classes=3,
                    membership_vars=["attitude_patent", "over_50"],
                    utility_backbone=[],
                    target_error_flows=["ALT1->ALT2"],
                    rationale="Probe a compact segmentation around brand trust, patents, and age.",
                    source="mock",
                ),
                SkeletonProposal(
                    proposal_id="init_ingredients_dominance_4c",
                    num_classes=4,
                    membership_vars=["attitude_ingredients", "attitude_dominance", "university_educated"],
                    utility_backbone=[],
                    target_error_flows=["ALT1->ALT2", "ALT3->ALT4"],
                    rationale="Use richer class resolution to separate ingredient-sensitive, premium-brand, and value-oriented respondents.",
                    source="mock",
                ),
            ],
        }
        return drug_proposals["init" if mode not in {"improve", "explore"} else mode][:count]
    if dataset_name == "car":
        car_proposals = {
            "improve": [
                SkeletonProposal(
                    proposal_id="improve_college_commute_3c",
                    num_classes=3,
                    membership_vars=["college", "coml5"],
                    utility_backbone=[],
                    target_error_flows=["ALT1->ALT2", "ALT3->ALT2"],
                    rationale="Tighten the latent split around education and commute length before adding richer vehicle-attribute terms.",
                    source="mock",
                ),
                SkeletonProposal(
                    proposal_id="improve_household_commute_3c",
                    num_classes=3,
                    membership_vars=["hsg2", "coml5"],
                    utility_backbone=[],
                    target_error_flows=["ALT1->ALT2", "ALT3->ALT2"],
                    rationale="Separate household-size and commute-driven vehicle tradeoffs with a compact 3-class hypothesis.",
                    source="mock",
                ),
            ],
            "explore": [
                SkeletonProposal(
                    proposal_id="explore_college_household_4c",
                    num_classes=4,
                    membership_vars=["college", "hsg2"],
                    utility_backbone=[],
                    target_error_flows=["ALT1->ALT2", "ALT3->ALT2"],
                    rationale="Explore a higher-resolution split between education-linked and household-size-linked vehicle preferences.",
                    source="mock",
                )
            ],
            "init": [
                SkeletonProposal(
                    proposal_id="init_college_commute_3c",
                    num_classes=3,
                    membership_vars=["college", "coml5"],
                    utility_backbone=[],
                    target_error_flows=["ALT1->ALT2", "ALT3->ALT2"],
                    rationale="Probe a compact segmentation between short-commute and education-linked vehicle preferences.",
                    source="mock",
                ),
                SkeletonProposal(
                    proposal_id="init_household_commute_3c",
                    num_classes=3,
                    membership_vars=["hsg2", "coml5"],
                    utility_backbone=[],
                    target_error_flows=["ALT1->ALT2", "ALT3->ALT2"],
                    rationale="Use household size and commute length to differentiate practical versus performance-oriented vehicle choice patterns.",
                    source="mock",
                ),
                SkeletonProposal(
                    proposal_id="init_college_household_4c",
                    num_classes=4,
                    membership_vars=["college", "hsg2", "coml5"],
                    utility_backbone=[],
                    target_error_flows=["ALT1->ALT2", "ALT3->ALT2"],
                    rationale="Use richer class resolution to separate practical, low-commute, and performance-sensitive latent vehicle segments.",
                    source="mock",
                ),
            ],
        }
        return car_proposals["init" if mode not in {"improve", "explore"} else mode][:count]
    if mode == "improve":
        proposals = [
            SkeletonProposal(
                proposal_id="improve_age_ga_3c",
                num_classes=3,
                membership_vars=["AGE", "GA"],
                utility_backbone=[],
                target_error_flows=["TRAIN->SM", "CAR->SM"],
                rationale="Tighten the membership axis around AGE and GA before adding extra terms.",
                source="mock",
            ),
            SkeletonProposal(
                proposal_id="improve_income_ga_4c",
                num_classes=4,
                membership_vars=["AGE", "INCOME", "GA"],
                utility_backbone=[],
                target_error_flows=["TRAIN->SM", "CAR->SM"],
                rationale="Increase class resolution to separate remaining SM overpull.",
                source="mock",
            ),
        ]
        return proposals[:count]
    if mode == "explore":
        proposals = [
            SkeletonProposal(
                proposal_id="explore_luggage_ga_3c",
                num_classes=3,
                membership_vars=["LUGGAGE", "GA"],
                utility_backbone=[],
                target_error_flows=["CAR->SM", "TRAIN->SM"],
                rationale="Explore a luggage-sensitive competition axis distinct from the current best.",
                source="mock",
            )
        ]
        return proposals[:count]
    proposals = [
        SkeletonProposal(
            proposal_id="init_age_ga_3c",
            num_classes=3,
            membership_vars=["AGE", "GA"],
            utility_backbone=[],
            target_error_flows=["TRAIN->SM", "CAR->SM"],
            rationale="Separate major competition axes with a compact membership hypothesis.",
            source="mock",
        ),
        SkeletonProposal(
            proposal_id="init_luggage_ga_3c",
            num_classes=3,
            membership_vars=["LUGGAGE", "GA"],
            utility_backbone=[],
            target_error_flows=["CAR->SM"],
            rationale="Explore a luggage-sensitive latent segmentation.",
            source="mock",
        ),
        SkeletonProposal(
            proposal_id="init_income_ga_4c",
            num_classes=4,
            membership_vars=["AGE", "INCOME", "GA"],
            utility_backbone=[],
            target_error_flows=["SM_overpull", "TRAIN->SM", "CAR->SM"],
            rationale="Use a richer class-resolution hypothesis to relieve SM overpull.",
            source="mock",
        ),
    ]
    return proposals[:count]


def write_trace(
    trace_dir: Path,
    name: str,
    model: str,
    system_prompt: str,
    payload: dict[str, Any],
    raw_response: str,
    proposals: list[SkeletonProposal],
    llm_meta: dict[str, Any] | None = None,
) -> None:
    trace_dir.mkdir(parents=True, exist_ok=True)
    path = trace_dir / f"{name}.html"
    body = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        "<style>body{font-family:Segoe UI,Arial,sans-serif;line-height:1.45;margin:24px;max-width:1200px}pre{white-space:pre-wrap;background:#f6f8fa;border:1px solid #d0d7de;padding:12px;border-radius:6px}</style>",
        "</head><body>",
        f"<h1>{escape(name)}</h1>",
        f"<p><b>Model:</b> {escape(model)}</p>",
    ]
    if llm_meta:
        body.extend(
            [
                "<h2>LLM Usage</h2>",
                f"<pre>{escape(json.dumps(llm_meta, ensure_ascii=False, indent=2))}</pre>",
            ]
        )
    body.extend(
        [
            "<h2>System Prompt</h2>",
            f"<pre>{escape(system_prompt)}</pre>",
            "<h2>Prompt Payload</h2>",
            f"<pre>{escape(json.dumps(payload, ensure_ascii=False, indent=2))}</pre>",
            "<h2>Raw Response</h2>",
            f"<pre>{escape(raw_response)}</pre>",
            "<h2>Parsed Proposals</h2>",
            f"<pre>{escape(json.dumps([asdict(item) for item in proposals], ensure_ascii=False, indent=2))}</pre>",
            "</body></html>",
        ]
    )
    path.write_text("\n".join(body), encoding="utf-8")


def chatbot_name(chatbot) -> str:
    if chatbot is None:
        return "mock"
    return getattr(chatbot, "model", "llm")


if __name__ == "__main__":
    main()
