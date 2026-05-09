from __future__ import annotations

import argparse
import json
import logging
import re
from dataclasses import asdict, dataclass
from html import escape
from pathlib import Path
from typing import Any

import pandas as pd

from dice.action_controller import build_action_request
from dice.data import load_drug_mvp, load_swissmetro_repair_mvp, load_vaccine_mvp, write_json
from dice.dataset_profiles import get_dataset_profile
from dice.mechanism_transition import analyze_mechanism_transition
from dice.proposer import make_chatbot
from dice.reporting import write_fit_artifacts
from dice.spec import ModelSpec, UtilityTerm, default_drug_spec, default_swissmetro_spec, default_vaccine_spec
import run_stage12_llm_skeleton_mvp as stage12_core
import run_stage12_pool_mvp as stage12_pool
from run_stage12_llm_skeleton_mvp import (
    ALTERNATIVE_TOKENS,
    MEMBERSHIP_CANDIDATES,
    UTILITY_VARIABLE_CANDIDATES,
    SkeletonEval,
    SkeletonProposal,
    diagnose_failure_structure,
    eval_payload,
    evaluate_fit,
    fit_skeleton,
    flatten_eval_rows,
    public_targeted_flow_recall,
    round_prompt_numbers,
    safe_token,
    selection_key,
)
from run_stage12_pool_mvp import (
    PoolElement,
    build_edit_contract,
    build_memory_bank,
    chatbot_name,
    ensure_judged,
    enrich_payload,
    enrich_pool_rows,
    flatten_history_rows,
    generate_judgment,
    prompt_eval_snapshot,
    proposer_anchor_snapshot,
    proposer_pool_signatures,
    request_init_proposals,
    retrieve_judgment_memory,
    setup_logger,
    utility_signature,
    write_trace,
)


MAX_EDIT_UTILITY_TERMS = 2
MAX_EXECUTOR_VARIANTS_PER_EDIT = 3
PHASE_LABELS = {"improve": "refine", "explore": "probe"}


@dataclass(slots=True)
class LocalEditProposal:
    edit_id: str
    edit_family: str
    expected_gain_type: str
    target_failure_mode: str
    change_num_classes: int | None
    membership_add: list[str]
    membership_drop: list[str]
    utility_add: list[dict[str, Any]]
    rationale: str
    source: str


@dataclass(slots=True)
class ExecutedVariant:
    variant_id: str
    proposal_id: str
    mode: str
    edit_id: str
    edit_family: str
    components: list[str]
    source: str
    spec: ModelSpec
    edit_payload: dict[str, Any]


def apply_dataset_profile(profile: dict[str, Any]) -> None:
    membership_candidates = list(profile["membership_candidates"])
    utility_candidates = list(profile["utility_candidates"])
    alternative_tokens = list(profile["alternative_tokens"])

    globals()["MEMBERSHIP_CANDIDATES"] = membership_candidates
    globals()["UTILITY_VARIABLE_CANDIDATES"] = utility_candidates
    globals()["ALTERNATIVE_TOKENS"] = alternative_tokens

    stage12_core.MEMBERSHIP_CANDIDATES = membership_candidates
    stage12_core.UTILITY_VARIABLE_CANDIDATES = utility_candidates
    stage12_core.ALTERNATIVE_TOKENS = alternative_tokens
    stage12_pool.MEMBERSHIP_CANDIDATES = membership_candidates
    stage12_pool.UTILITY_VARIABLE_CANDIDATES = utility_candidates
    stage12_pool.ALTERNATIVE_TOKENS = alternative_tokens


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage12 pool executor with local edits, execution variants, and small Pareto buffer.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--dataset", default="swissmetro", choices=["swissmetro", "vaccine", "drug"])
    parser.add_argument("--selected-ids-path", default=None)
    parser.add_argument("--provider", default="mock", choices=["mock", "ollama", "deepseek", "gptsapi"])
    parser.add_argument("--model", default=None)
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--init-proposals", type=int, default=3)
    parser.add_argument("--improve-proposals", type=int, default=2)
    parser.add_argument("--explore-proposals", type=int, default=1)
    parser.add_argument("--buffer-size", type=int, default=4)
    parser.add_argument("--stability-top-k", type=int, default=3)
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
    )
    parser.add_argument("--ablation-controller", choices=["full", "none"], default="full")
    parser.add_argument("--ablation-proposer", choices=["local_edit", "full_skeleton"], default="local_edit")
    parser.add_argument("--ablation-executor", choices=["full", "single"], default="full")
    parser.add_argument("--ablation-stability", choices=["full", "none"], default="full")
    parser.add_argument("--ablation-buffer", choices=["small_pareto", "single_best"], default="small_pareto")
    parser.add_argument("--ablation-explore", choices=["full", "none", "soft"], default="full")
    parser.add_argument("--ablation-move-memory", choices=["full", "none"], default="full")
    return parser.parse_args()


def empty_move_memory() -> dict[str, Any]:
    return {"prefer_family": None, "avoid_family": None}


def public_phase_name(phase: str) -> str:
    return PHASE_LABELS.get(phase, phase)


def should_trigger_probe(round_index: int, round_memory: list[dict[str, Any]]) -> bool:
    if round_index == 1:
        return True
    recent = round_memory[-2:]
    if len(recent) < 2:
        return False
    return all(str(item.get("outcome_type", "")) in {"no_new_best", "weak_gain"} for item in recent)


def compact_executor_mode(arg_value: str) -> str:
    if arg_value == "single":
        return "single"
    return "compact"


def is_ablation_run(args: argparse.Namespace) -> bool:
    return any(
        [
            args.ablation_controller != "full",
            args.ablation_proposer != "local_edit",
            args.ablation_executor != "full",
            args.ablation_stability != "full",
            args.ablation_buffer != "small_pareto",
            args.ablation_explore != "full",
            args.ablation_move_memory != "full",
        ]
    )


def build_ablated_action_request(anchor: PoolElement) -> tuple[dict[str, Any], dict[str, Any]]:
    diagnosis = diagnose_failure_structure(anchor.evaluation)
    if diagnosis.get("likely_membership_issue", False):
        primary = "membership_axis"
        secondary = "class_resolution"
    elif diagnosis.get("likely_utility_axis_issue", False):
        primary = "utility_axis"
        secondary = "none"
    else:
        primary = "utility_axis"
        secondary = "none"
    action_request = {
        "mode": "refine",
        "primary_action_family": primary,
        "target_failure_mode": "primary_confusion",
        "target_scope": "none",
        "preferred_target_class": None,
        "preferred_variables": [],
        "forbidden_moves": [],
        "confidence": 0.0,
    }
    action_meta = {
        "controller_source": "ablated",
        "controller_used_fallback": True,
        "controller_fallback_reason": "ablation_controller_none",
        "controller_valid": True,
        "controller_raw_response": "",
        "controller_parsed_response": None,
        "controller_packet": {"ablated": True},
    }
    return action_request, action_meta


def select_buffer(
    candidates: list[PoolElement],
    buffer_size: int,
    screening_policy: str,
    buffer_mode: str,
) -> list[PoolElement]:
    if buffer_mode == "single_best":
        deduped = dedupe_by_signature(candidates, screening_policy)
        if not deduped:
            return []
        return [choose_balanced_anchor(deduped, screening_policy)]
    return update_small_buffer(candidates, buffer_size, screening_policy)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir or f"runs/stage12_pool_executor_seed{args.seed}")
    logger = setup_logger(output_dir)
    logger.info("args=%s", vars(args))

    profile = get_dataset_profile(args.dataset)
    apply_dataset_profile(profile)
    if args.dataset == "vaccine":
        base_spec = default_vaccine_spec()
        data = load_vaccine_mvp(
            args.data_dir,
            base_spec,
            seed=args.seed,
            selected_ids_path=args.selected_ids_path,
        )
        baseline_spec = default_vaccine_spec()
    elif args.dataset == "drug":
        base_spec = default_drug_spec()
        data = load_drug_mvp(args.data_dir, base_spec, seed=args.seed)
        baseline_spec = default_drug_spec()
    else:
        base_spec = default_swissmetro_spec()
        data = load_swissmetro_repair_mvp(args.data_dir, base_spec, seed=args.seed)
        baseline_spec = default_swissmetro_spec()
    chatbot = make_chatbot(args.provider, args.model)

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
    move_ledger: list[dict[str, Any]] = []

    init_proposals, init_payload, init_raw, init_system_prompt = request_init_proposals(
        chatbot=chatbot,
        baseline_eval=baseline_eval,
        init_count=args.init_proposals,
        max_classes=args.max_classes,
        seed=args.seed,
    )
    write_trace(
        output_dir / "llm_traces",
        "init_round_00",
        chatbot_name(chatbot),
        init_system_prompt,
        init_payload,
        init_raw,
        init_proposals,
    )

    init_elems = evaluate_proposals_like_pool(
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

    if is_ablation_run(args):
        # For ablations, start from the plain baseline instead of seeding the
        # initial buffer with the strongest init proposal. This keeps the
        # ablated search responsible for recovering from the same weaker start.
        buffer = [baseline_elem]
    else:
        buffer = select_buffer([baseline_elem, *init_elems], args.buffer_size, args.screening_policy, args.ablation_buffer)
    buffer = ensure_judged(buffer, chatbot, baseline_eval, output_dir / "judgment_traces", args.judgment_ablation)
    history_rows.extend(enrich_pool_rows(init_elems, selected_ids={elem.uid for elem in buffer}))
    round_memory = [
        {
            "round": 0,
            "anchor_proposal_id": choose_balanced_anchor(buffer, args.screening_policy).evaluation.proposal_id,
            "buffer_ids": [elem.evaluation.proposal_id for elem in buffer],
            "outcome_type": "initial_buffer_from_baseline" if is_ablation_run(args) else "initial_buffer",
        }
    ]
    write_executor_round_artifacts(output_dir, 0, buffer, history_rows, move_ledger)

    for round_index in range(1, args.rounds + 1):
        anchor = choose_balanced_anchor(buffer, args.screening_policy)
        memory_bank = build_memory_bank(buffer, args.judgment_ablation)
        move_memory = empty_move_memory() if args.ablation_move_memory == "none" else build_move_memory(move_ledger)
        if args.ablation_controller == "none":
            action_request, action_meta = build_ablated_action_request(anchor)
        else:
            action_request, action_meta = build_action_request(
                chatbot=chatbot,
                model_name=chatbot_name(chatbot),
                current_best=anchor,
                baseline_eval=baseline_eval,
                pool=buffer,
                memory_bank=memory_bank,
                round_memory=round_memory,
                allowed_membership_vars=MEMBERSHIP_CANDIDATES,
                allowed_utility_variables=UTILITY_VARIABLE_CANDIDATES,
            )
        write_json(
            output_dir / "controller_traces" / f"round_{round_index:02d}.json",
            {
                "action_request": action_request,
                "move_memory": move_memory,
                **action_meta,
            },
        )
        logger.info(
            "round=%d anchor=%s val_acc=%.4f val_ce=%.4f buffer_size=%d controller_primary=%s controller_mode=%s",
            round_index,
            anchor.evaluation.proposal_id,
            anchor.evaluation.metrics_validation["accuracy"],
            anchor.evaluation.metrics_validation["cross_entropy"],
            len(buffer),
            action_request.get("primary_action_family", ""),
            action_request.get("mode", ""),
        )
        run_probe = args.ablation_explore != "none" and should_trigger_probe(round_index, round_memory)

        if args.ablation_proposer == "full_skeleton":
            improve_props, improve_payload, improve_raw, improve_system_prompt = request_full_skeleton_ablation_proposals(
                chatbot=chatbot,
                baseline_eval=baseline_eval,
                count=args.improve_proposals,
                max_classes=args.max_classes,
                round_index=round_index,
                seed=args.seed,
                phase="improve",
            )
            improve_elems = evaluate_proposals_like_pool(
                proposals=improve_props,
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
            write_trace(
                output_dir / "llm_traces",
                f"{public_phase_name('improve')}_round_{round_index:02d}",
                chatbot_name(chatbot),
                improve_system_prompt,
                improve_payload,
                improve_raw,
                improve_props,
            )

            if not run_probe:
                explore_props: list[SkeletonProposal] = []
                explore_payload = {"phase": public_phase_name("explore"), "ablated": "none"}
                explore_raw = json.dumps({"skeletons": []}, ensure_ascii=False)
                explore_system_prompt = "probe skipped"
                explore_elems = []
            else:
                explore_props, explore_payload, explore_raw, explore_system_prompt = request_full_skeleton_ablation_proposals(
                    chatbot=chatbot,
                    baseline_eval=baseline_eval,
                    count=args.explore_proposals,
                    max_classes=args.max_classes,
                    round_index=round_index,
                    seed=args.seed,
                    phase="explore",
                )
                explore_elems = evaluate_proposals_like_pool(
                    proposals=explore_props,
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
                write_trace(
                    output_dir / "llm_traces",
                    f"{public_phase_name('explore')}_round_{round_index:02d}",
                    chatbot_name(chatbot),
                    explore_system_prompt,
                    explore_payload,
                    explore_raw,
                    explore_props,
                )
            merged = dedupe_by_signature(buffer + improve_elems + explore_elems, args.screening_policy)
            buffer = select_buffer(merged, args.buffer_size, args.screening_policy, args.ablation_buffer)
            buffer = ensure_judged(buffer, chatbot, baseline_eval, output_dir / "judgment_traces", args.judgment_ablation)
            history_rows.extend(enrich_pool_rows(improve_elems + explore_elems, selected_ids={elem.uid for elem in buffer}))
            round_moves = []
        else:
            improve_edits, improve_payload, improve_raw, improve_system_prompt = request_local_edit_proposals(
                chatbot=chatbot,
                anchor=anchor,
                pool=buffer,
                action_request=action_request,
                move_memory=move_memory,
                count=args.improve_proposals,
                max_classes=args.max_classes,
                round_index=round_index,
                seed=args.seed,
                mode="improve",
                explore_ablation=args.ablation_explore,
            )
            if not run_probe:
                explore_edits = []
                explore_payload = {"phase": public_phase_name("explore"), "ablated": "none"}
                explore_raw = json.dumps({"edits": []}, ensure_ascii=False)
                explore_system_prompt = "probe skipped"
            else:
                explore_edits, explore_payload, explore_raw, explore_system_prompt = request_local_edit_proposals(
                    chatbot=chatbot,
                    anchor=anchor,
                    pool=buffer,
                    action_request=action_request,
                    move_memory=move_memory,
                    count=args.explore_proposals,
                    max_classes=args.max_classes,
                    round_index=round_index,
                    seed=args.seed,
                    mode="explore",
                    explore_ablation=args.ablation_explore,
                )
            improve_variants: list[ExecutedVariant] = []
            for edit in improve_edits:
                improve_variants.extend(
                    execute_local_edit(
                        anchor,
                        edit,
                        args.max_classes,
                        source_mode="improve",
                        executor_mode=compact_executor_mode(args.ablation_executor),
                    )
                )
            explore_variants: list[ExecutedVariant] = []
            for edit in explore_edits:
                explore_variants.extend(
                    execute_local_edit(
                        anchor,
                        edit,
                        args.max_classes,
                        source_mode="explore",
                        executor_mode=compact_executor_mode(args.ablation_executor),
                    )
                )
            executed_variants = [*improve_variants, *explore_variants]

            write_edit_trace(
                output_dir / "llm_traces",
                f"{public_phase_name('improve')}_round_{round_index:02d}",
                chatbot_name(chatbot),
                improve_system_prompt,
                improve_payload,
                improve_raw,
                improve_edits,
                [compact_executed_variant(item) for item in improve_variants],
            )
            write_edit_trace(
                output_dir / "llm_traces",
                f"{public_phase_name('explore')}_round_{round_index:02d}",
                chatbot_name(chatbot),
                explore_system_prompt,
                explore_payload,
                explore_raw,
                explore_edits,
                [compact_executed_variant(item) for item in explore_variants],
            )

            executed_elems, executed_rows, round_moves = evaluate_executed_variants(
                executed_variants=executed_variants,
                anchor=anchor,
                data=data,
                baseline_eval=baseline_eval,
                seed=args.seed,
                round_index=round_index,
                lambda_complexity=args.lambda_complexity,
                maxiter=args.screen_maxiter,
                n_starts=args.screen_n_starts,
                logger=logger,
            )
            move_ledger.extend(round_moves)

            merged = dedupe_by_signature(buffer + executed_elems, args.screening_policy)
            buffer = select_buffer(merged, args.buffer_size, args.screening_policy, args.ablation_buffer)
            buffer = ensure_judged(buffer, chatbot, baseline_eval, output_dir / "judgment_traces", args.judgment_ablation)

            history_rows.extend(mark_buffer_rows(executed_rows, selected_ids={elem.uid for elem in buffer}))
        round_memory.append(
            build_executor_round_memory_entry(
                round_index=round_index,
                anchor=anchor,
                buffer=buffer,
                action_request=action_request,
                round_moves=round_moves,
                screening_policy=args.screening_policy,
            )
        )
        write_executor_round_artifacts(output_dir, round_index, buffer, history_rows, move_ledger)

    analysis_best = choose_balanced_anchor(buffer, args.screening_policy)
    verification_candidates: list[PoolElement] = []
    verification_checks: list[dict[str, Any]] = []
    verification_fits: dict[str, Any] = {}
    if args.ablation_stability == "none":
        stable_best = analysis_best
    else:
        verification_candidates, verification_checks, verification_fits = run_stability_check(
            candidates=buffer,
            top_k=args.stability_top_k,
            data=data,
            baseline_eval=baseline_eval,
            seed=args.seed,
            iteration=args.rounds + 1,
            lambda_complexity=args.lambda_complexity,
            maxiter=args.final_maxiter,
            n_starts=args.final_n_starts,
            screening_policy=args.screening_policy,
            logger=logger,
        )
        verification_candidates = ensure_judged(
            verification_candidates,
            chatbot,
            baseline_eval,
            output_dir / "judgment_traces",
            args.judgment_ablation,
        ) if verification_candidates else []
        stable_best = choose_balanced_anchor(verification_candidates, args.screening_policy) if verification_candidates else analysis_best
    write_json(output_dir / "stability_checks.json", {"rows": verification_checks})

    final_elem = PoolElement(
        "final_refit",
        stable_best.evaluation,
        stable_best.judgment,
        stable_best.mechanism_transition,
        stable_best.origin,
        stable_best.mode,
    )
    winning_fit = verification_fits.get(stable_best.uid)
    if winning_fit is not None:
        write_fit_artifacts(output_dir / "final_fit", data, winning_fit)
    write_json(output_dir / "final_eval.json", enrich_payload(final_elem))

    summary = {
        "seed": args.seed,
        "baseline": enrich_payload(baseline_elem),
        "analysis_best": enrich_payload(analysis_best),
        "best_screened": enrich_payload(analysis_best),
        "stable_best": enrich_payload(stable_best),
        "final_refit": enrich_payload(final_elem),
        "pareto_buffer": [enrich_payload(elem) for elem in buffer],
        "stability_checks": verification_checks,
        "final_verification_candidates": [enrich_payload(elem) for elem in verification_candidates],
        "memory_bank_final": build_memory_bank(buffer, args.judgment_ablation),
        "move_memory_final": build_move_memory(move_ledger),
        "move_ledger": move_ledger,
        "controller_history": round_memory,
        "history": history_rows,
    }
    write_json(output_dir / "summary.json", summary)
    pd.DataFrame(flatten_executor_history_rows(history_rows)).to_csv(output_dir / "history.csv", index=False)
    logger.info(
        "analysis_best=%s stable_best=%s final_best=%s val_acc=%.4f val_ce=%.4f test_acc=%.4f output_dir=%s",
        analysis_best.evaluation.proposal_id,
        stable_best.evaluation.proposal_id,
        final_elem.evaluation.proposal_id,
        final_elem.evaluation.metrics_validation["accuracy"],
        final_elem.evaluation.metrics_validation["cross_entropy"],
        final_elem.evaluation.metrics_test["accuracy"],
        output_dir,
    )


def evaluate_proposals_like_pool(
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
        spec = instantiate_from_base(proposal, base_spec)
        fit = fit_skeleton(
            data,
            spec,
            seed=seed + round_index * 100 + rank,
            lambda_complexity=lambda_complexity,
            maxiter=maxiter,
            n_starts=n_starts,
        )
        evaluation = evaluate_fit(round_index, proposal.proposal_id, proposal.source, data, fit)
        uid = f"{mode}_r{round_index:02d}_{rank:02d}_{safe_token(proposal.proposal_id)}"
        mechanism_transition = analyze_mechanism_transition(baseline_eval, evaluation, data)
        logger.info(
            "round=%d mode=%s proposal=%s val_acc=%.4f val_ce=%.4f train_to_sm=%.4f car_to_sm=%.4f",
            round_index,
            mode,
            proposal.proposal_id,
            evaluation.metrics_validation["accuracy"],
            evaluation.metrics_validation["cross_entropy"],
            evaluation.targeted_flow_recall["TRAIN_to_SM"],
            evaluation.targeted_flow_recall["CAR_to_SM"],
        )
        elems.append(PoolElement(uid, evaluation, {}, mechanism_transition, proposal.source, mode))
    return elems


def instantiate_from_base(proposal: SkeletonProposal, base_spec: ModelSpec) -> ModelSpec:
    from run_stage12_llm_skeleton_mvp import instantiate_skeleton

    return instantiate_skeleton(proposal, base_spec)


def request_local_edit_proposals(
    *,
    chatbot,
    anchor: PoolElement,
    pool: list[PoolElement],
    action_request: dict[str, Any],
    move_memory: dict[str, Any],
    count: int,
    max_classes: int,
    round_index: int,
    seed: int,
    mode: str,
    explore_ablation: str = "full",
) -> tuple[list[LocalEditProposal], dict[str, Any], str, str]:
    domain_text = str(get_dataset_profile(anchor.evaluation.spec.dataset).get("domain_text") or "latent-class choice models")
    control_memo = build_proposer_control_memo(
        mode=mode,
        action_request=action_request,
        anchor=anchor,
        pool=pool,
        move_memory=move_memory,
    )
    edit_contract = build_edit_contract(
        mode=mode,
        action_request=action_request,
        anchor_num_classes=anchor.evaluation.spec.num_classes,
        anchor_membership_vars=list(anchor.evaluation.spec.membership_vars),
        anchor_utility_signature=utility_signature(anchor.evaluation.spec),
        max_classes=max_classes,
    )
    if mode == "explore" and explore_ablation != "soft":
        edit_contract["must_change_topology_or_membership"] = True
        edit_contract["forbid_utility_only_local_patch"] = True
        edit_contract["preferred_jump_family"] = control_memo.get("action_family", "class_resolution")
    payload = {
        "task": "stage12_pool_executor_edit_propose",
        "seed": seed,
        "round": round_index,
        "phase": public_phase_name(mode),
        "dataset_name": anchor.evaluation.spec.dataset,
        "domain_text": domain_text,
        "allowed_num_classes": list(range(2, max_classes + 1)),
        "allowed_membership_vars": MEMBERSHIP_CANDIDATES,
        "allowed_alternatives": ALTERNATIVE_TOKENS,
        "allowed_utility_variables": UTILITY_VARIABLE_CANDIDATES,
        "allowed_scopes": allowed_scope_values(max_classes),
        "anchor_skeleton": proposer_anchor_snapshot(anchor),
        "pool_signatures": proposer_pool_signatures(pool),
        "control_memo": control_memo,
        "edit_contract": edit_contract,
        "move_memory_digest": compact_move_memory_for_proposer(move_memory),
        "instruction": (
            f"Return exactly {count} local edit hypotheses. "
            "Do not return full free-form redesigns. "
            "Treat control_memo as the only decision authority and edit_contract as hard constraints. "
            "Prefer edits that can be executed and compared via component ablations."
        ),
    }
    return propose_local_edits(chatbot, payload, count, max_classes, mode=mode)


def request_full_skeleton_ablation_proposals(
    *,
    chatbot,
    baseline_eval: SkeletonEval,
    count: int,
    max_classes: int,
    round_index: int,
    seed: int,
    phase: str,
) -> tuple[list[SkeletonProposal], dict[str, Any], str, str]:
    proposals, payload, raw, system_prompt = request_init_proposals(
        chatbot=chatbot,
        baseline_eval=baseline_eval,
        init_count=count,
        max_classes=max_classes,
        seed=seed + round_index * 1000 + (100 if phase == "explore" else 0),
    )
    payload = dict(payload)
    payload["phase"] = public_phase_name(phase)
    payload["ablation_mode"] = "full_skeleton"
    return proposals, payload, raw, system_prompt


def propose_local_edits(
    chatbot,
    payload: dict[str, Any],
    count: int,
    max_classes: int,
    *,
    mode: str,
) -> tuple[list[LocalEditProposal], dict[str, Any], str, str]:
    if chatbot is None:
        edits = mock_local_edits(payload, count)
        raw = json.dumps({"edits": [asdict(item) for item in edits]}, ensure_ascii=False, indent=2)
        return edits, payload, raw, "mock system prompt"

    output_schema = {
        "edits": [
            {
                "edit_id": "string",
                "edit_family": "membership_axis | utility_axis | class_resolution",
                "expected_gain_type": "fit_gain | repair_gain | synergy_test",
                "target_failure_mode": "primary_confusion | secondary_confusion | dominant_sink_choice | global_fit_gap",
                "change_num_classes": 4,
                "membership_add": ["INCOME"],
                "membership_drop": ["AGE"],
                "utility_add": [
                    {
                        "alternative": "CAR",
                        "variable": "__I_LUGGAGE_GT0__",
                        "scope": "class_2",
                    }
                ],
                "rationale": "one short explanation",
            }
        ]
    }
    if mode == "improve":
        role_prefix = (
            f"You are a local edit proposer for {payload.get('domain_text', 'latent-class choice models')}. "
            "Stay close to the anchor skeleton and refine it with bounded local edits only."
        )
    else:
        role_prefix = (
            f"You are a local edit proposer for {payload.get('domain_text', 'latent-class choice models')}. "
            "Propose bounded jump edits that probe a different direction from the current pool while still respecting the edit contract. "
            "A valid jump must change class topology or membership partition, not just add another utility-only patch on the same anchor neighborhood."
        )
    system_prompt = (
        f"{role_prefix} "
        "Use only validation-side evidence. "
        "The control_memo is the only decision authority for what kind of edit to propose. "
        "Do not re-diagnose the model from other context. "
        "Return valid JSON only. "
        "The output must exactly match this schema shape: "
        f"{json.dumps(output_schema, ensure_ascii=False)} "
        "Top-level must be an object with key 'edits'. "
        "Each edit must be executable on top of the anchor skeleton and must use only the provided allowed_scopes. "
        "Do not return full candidate analyses or full skeleton explanations."
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": json.dumps(round_prompt_numbers(payload), ensure_ascii=False)},
    ]
    last_error = ""
    raw = ""
    for attempt in range(1, 4):
        raw = chatbot.create(messages)
        try:
            edits = parse_local_edits(raw, count, max_classes, payload["anchor_skeleton"]["num_classes"])
            edits, validation_error = filter_local_edits_against_payload(edits, payload, mode=mode)
            if edits:
                return edits, payload, raw, system_prompt
            last_error = validation_error or "Parser returned zero valid edits."
        except Exception as exc:
            last_error = str(exc)
        if attempt < 3:
            messages = [
                *messages,
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": (
                        "Your previous answer did not satisfy the required edit schema. "
                        f"Reason: {last_error}. "
                        "Return JSON only with top-level {'edits': [...]}."
                    ),
                },
            ]
    raise ValueError(
        "Failed to parse local edit proposals after 3 attempts. "
        f"Mode={mode}. Last error={last_error}. Raw response:\n{raw}"
    )


def parse_local_edits(raw: str, count: int, max_classes: int, anchor_num_classes: int) -> list[LocalEditProposal]:
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not match:
        return []
    obj = json.loads(match.group(0))
    items = obj.get("edits", [])
    if not isinstance(items, list):
        return []
    rows: list[LocalEditProposal] = []
    for idx, item in enumerate(items[:count], start=1):
        if not isinstance(item, dict):
            continue
        family = str(item.get("edit_family", "")).strip()
        if family not in {"membership_axis", "utility_axis", "class_resolution"}:
            continue
        target_failure_mode = str(item.get("target_failure_mode", "")).strip() or "primary_confusion"
        expected_gain_type = str(item.get("expected_gain_type", "")).strip() or "repair_gain"
        change_num_classes_raw = item.get("change_num_classes")
        change_num_classes = None if change_num_classes_raw in (None, "", "null") else int(change_num_classes_raw)
        if change_num_classes is not None and (change_num_classes < 2 or change_num_classes > max_classes):
            continue
        membership_add = [str(x) for x in item.get("membership_add", []) if str(x) in MEMBERSHIP_CANDIDATES]
        membership_drop = [str(x) for x in item.get("membership_drop", []) if str(x) in MEMBERSHIP_CANDIDATES]
        effective_num_classes = change_num_classes or anchor_num_classes
        utility_add: list[dict[str, Any]] = []
        for term in item.get("utility_add", [])[:MAX_EDIT_UTILITY_TERMS]:
            if not isinstance(term, dict):
                continue
            alt = str(term.get("alternative", "GENERIC")).upper()
            var = str(term.get("variable", ""))
            scope = str(term.get("scope", "all_classes")).strip()
            if scope == "all_class":
                scope = "all_classes"
            if alt not in ALTERNATIVE_TOKENS or var not in UTILITY_VARIABLE_CANDIDATES:
                continue
            if scope == "all_classes":
                utility_add.append({"alternative": alt, "variable": var, "scope": scope})
                continue
            if re.fullmatch(r"class_\d+", scope):
                klass = int(scope.split("_", 1)[1])
                if 0 <= klass < effective_num_classes:
                    utility_add.append({"alternative": alt, "variable": var, "scope": scope})
                continue
        if change_num_classes is None and not membership_add and not membership_drop and not utility_add:
            continue
        rows.append(
            LocalEditProposal(
                edit_id=str(item.get("edit_id") or f"edit_{idx}"),
                edit_family=family,
                expected_gain_type=expected_gain_type,
                target_failure_mode=target_failure_mode,
                change_num_classes=change_num_classes,
                membership_add=membership_add,
                membership_drop=membership_drop,
                utility_add=utility_add,
                rationale=str(item.get("rationale", "") or "").strip(),
                source="llm",
            )
        )
    return rows


def filter_local_edits_against_payload(
    edits: list[LocalEditProposal],
    payload: dict[str, Any],
    *,
    mode: str,
) -> tuple[list[LocalEditProposal], str]:
    if not edits:
        return [], "Parser returned zero valid edits."
    if mode != "explore":
        return edits, ""

    contract = payload.get("edit_contract", {})
    anchor = payload.get("anchor_skeleton", {})
    anchor_num_classes = int(anchor.get("num_classes", 0) or 0)
    required_family = str(contract.get("preferred_jump_family", "")).strip()
    enforce_jump = bool(contract.get("must_change_topology_or_membership"))
    forbid_utility_only = bool(contract.get("forbid_utility_only_local_patch"))

    filtered: list[LocalEditProposal] = []
    for edit in edits:
        membership_changed = bool(edit.membership_add or edit.membership_drop)
        class_changed = edit.change_num_classes is not None and edit.change_num_classes != anchor_num_classes
        topology_jump = class_changed or membership_changed

        if enforce_jump and not topology_jump:
            continue
        if forbid_utility_only and edit.edit_family == "utility_axis" and not topology_jump:
            continue
        if required_family and edit.edit_family != required_family:
            continue
        filtered.append(edit)

    if filtered:
        return filtered, ""
    if required_family:
        return [], (
            "Explore jump contract rejected the edits because none matched the required jump family "
            f"'{required_family}' with a real topology or membership change."
        )
    return [], "Explore jump contract rejected the edits because they stayed in the same local topology."


def allowed_scope_values(max_classes: int) -> list[str]:
    return ["all_classes", *[f"class_{idx}" for idx in range(max_classes)]]


def compact_move_memory_for_proposer(move_memory: dict[str, Any]) -> dict[str, Any]:
    return {
        "prefer_family": move_memory.get("prefer_family"),
        "avoid_family": move_memory.get("avoid_family"),
    }


def build_proposer_control_memo(
    *,
    mode: str,
    action_request: dict[str, Any],
    anchor: PoolElement,
    pool: list[PoolElement],
    move_memory: dict[str, Any],
) -> dict[str, Any]:
    search_mode = "jump" if mode == "explore" else str(action_request.get("mode", "refine"))
    primary_family = str(action_request.get("primary_action_family", "utility_axis"))
    action_family = primary_family
    if mode == "explore":
        if primary_family in {"utility_axis", "membership_axis"}:
            action_family = "class_resolution"
        if search_mode != "jump":
            search_mode = "jump"
    target_scope = str(action_request.get("target_scope", "none")).strip()
    if target_scope == "all_class":
        target_scope = "all_classes"
    if target_scope not in {"all_classes", "class_targeted", "subgroup_targeted", "none"}:
        target_scope = "none"
    memo = {
        "phase": public_phase_name(mode),
        "search_mode": search_mode,
        "action_family": action_family,
        "target_failure_mode": str(action_request.get("target_failure_mode", "global_fit_gap")),
        "target_scope": target_scope,
        "preferred_target_class": action_request.get("preferred_target_class"),
        "preferred_variables": list(action_request.get("preferred_variables", []))[:3],
        "forbidden_moves": list(action_request.get("forbidden_moves", []))[:3],
        "anchor_signature": {
            "proposal_id": anchor.evaluation.proposal_id,
            "num_classes": anchor.evaluation.spec.num_classes,
            "membership_vars": list(anchor.evaluation.spec.membership_vars),
            "utility_signature": utility_signature(anchor.evaluation.spec),
        },
        "recent_family_signal": compact_move_memory_for_proposer(move_memory),
    }
    if mode == "explore":
        memo["jump_policy"] = "cross_family_or_topology"
        memo["must_change_at_least_one_of"] = ["num_classes", "membership_vars"]
        memo["must_avoid_local_only_utility_patch"] = True
        memo["must_differ_from_primary_refine_family"] = primary_family
    return memo


def mock_local_edits(payload: dict[str, Any], count: int) -> list[LocalEditProposal]:
    action_request = payload.get("action_request", {})
    primary = str(action_request.get("primary_action_family", "utility_axis"))
    preferred = list(action_request.get("preferred_variables", []))
    dataset_name = str(payload.get("dataset_name") or "swissmetro")
    if dataset_name == "vaccine":
        fallback_var = preferred[0] if preferred else "trust_science"
        class_resolution_membership = ["age"]
        membership_patch = ["have_university_degree"]
        utility_alt = "BOOSTER"
        class_resolution_rationale = "Expand one class and split older versus younger respondents."
    elif dataset_name == "drug":
        fallback_var = preferred[0] if preferred else "__GENERIC_PRICE__"
        class_resolution_membership = ["age"]
        membership_patch = ["treatment_duration"]
        utility_alt = "ALT2"
        class_resolution_rationale = "Expand one class and split cost-sensitive respondents from convenience-oriented treatment choosers."
    else:
        fallback_var = preferred[0] if preferred else "__I_LUGGAGE_GT0__"
        class_resolution_membership = ["INCOME"]
        membership_patch = ["LUGGAGE"]
        utility_alt = "CAR"
        class_resolution_rationale = "Expand one class and add INCOME to split the SM-heavy segment."
    edits = [
        LocalEditProposal(
            edit_id="mock_edit_class_income",
            edit_family="class_resolution",
            expected_gain_type="repair_gain",
            target_failure_mode=str(action_request.get("target_failure_mode", "primary_confusion")),
            change_num_classes=min(payload["anchor_skeleton"]["num_classes"] + 1, max(payload["allowed_num_classes"])),
            membership_add=class_resolution_membership,
            membership_drop=[],
            utility_add=[],
            rationale=class_resolution_rationale,
            source="mock",
        ),
        LocalEditProposal(
            edit_id="mock_edit_utility_car",
            edit_family="utility_axis" if primary != "membership_axis" else "membership_axis",
            expected_gain_type="repair_gain",
            target_failure_mode=str(action_request.get("target_failure_mode", "secondary_confusion")),
            change_num_classes=None,
            membership_add=[] if primary != "membership_axis" else membership_patch,
            membership_drop=[],
            utility_add=[] if primary == "membership_axis" else [{"alternative": utility_alt, "variable": fallback_var, "scope": "class_1"}],
            rationale="Add one bounded source/sink-aware edit near the anchor.",
            source="mock",
        ),
    ]
    return edits[:count]


def execute_local_edit(
    anchor: PoolElement,
    edit: LocalEditProposal,
    max_classes: int,
    *,
    source_mode: str,
    executor_mode: str = "full",
) -> list[ExecutedVariant]:
    public_source_mode = public_phase_name(source_mode)
    components_present = {
        "K": edit.change_num_classes is not None and edit.change_num_classes != anchor.evaluation.spec.num_classes,
        "M": bool(edit.membership_add or edit.membership_drop),
        "U": bool(edit.utility_add),
    }
    plans: list[tuple[str, list[str]]] = []
    if edit.edit_family == "class_resolution":
        if components_present["K"]:
            plans.append(("primary_only", ["K"]))
        if components_present["K"] and components_present["M"]:
            plans.append(("support_pair", ["K", "M"]))
        elif components_present["K"] and components_present["U"]:
            plans.append(("support_pair", ["K", "U"]))
    elif edit.edit_family == "membership_axis":
        if components_present["M"]:
            plans.append(("primary_only", ["M"]))
        if components_present["M"] and components_present["U"]:
            plans.append(("support_pair", ["M", "U"]))
    else:
        if components_present["U"]:
            plans.append(("primary_only", ["U"]))
        if components_present["M"] and components_present["U"]:
            plans.append(("support_pair", ["M", "U"]))
        if components_present["K"] and components_present["U"]:
            plans.append(("support_pair", ["K", "U"]))
    all_components = [key for key, present in components_present.items() if present]
    if executor_mode == "full" and len(all_components) >= 2:
        plans.append(("full_combo", all_components))

    variants: list[ExecutedVariant] = []
    seen: set[tuple[Any, ...]] = set()
    for variant_rank, (variant_type, components) in enumerate(plans[:MAX_EXECUTOR_VARIANTS_PER_EDIT], start=1):
        spec = apply_edit_components(anchor.evaluation.spec, edit, components, max_classes)
        if spec is None:
            continue
        signature = spec_signature(spec)
        if signature in seen:
            continue
        seen.add(signature)
        variant_id = f"{public_source_mode}_{edit.edit_id}_{variant_type}_{''.join(components).lower()}"
        variants.append(
            ExecutedVariant(
                variant_id=variant_id,
                proposal_id=variant_id,
                mode=public_source_mode,
                edit_id=edit.edit_id,
                edit_family=edit.edit_family,
                components=components,
                source=edit.source,
                spec=spec,
                edit_payload={
                    "variant_type": variant_type,
                    "components": components,
                    "edit": asdict(edit),
                },
            )
        )
    if executor_mode == "single" and variants:
        return [variants[0]]
    if executor_mode == "compact":
        return variants[:2]
    return variants


def apply_edit_components(anchor_spec: ModelSpec, edit: LocalEditProposal, components: list[str], max_classes: int) -> ModelSpec | None:
    spec = clone_spec(anchor_spec)
    if "K" in components and edit.change_num_classes is not None:
        if not (2 <= edit.change_num_classes <= max_classes):
            return None
        spec.num_classes = edit.change_num_classes
    if "M" in components:
        membership = [var for var in spec.membership_vars if var not in set(edit.membership_drop)]
        for var in edit.membership_add:
            if var not in membership:
                membership.append(var)
        spec.membership_vars = membership
    if "U" in components:
        for idx, term in enumerate(edit.utility_add, start=1):
            alt = None if term["alternative"] == "GENERIC" else term["alternative"]
            variable = term["variable"]
            scope = term["scope"]
            if scope == "all_classes":
                if spec.has_term(alt, variable):
                    continue
                target_class = None
            else:
                klass = int(scope.split("_", 1)[1])
                if not (0 <= klass < spec.num_classes):
                    return None
                if spec.has_targeted_term(alt, variable, klass):
                    continue
                target_class = klass
            spec.utility_terms.append(
                UtilityTerm(
                    name=f"exec_{safe_token(edit.edit_id)}_{idx}_{safe_token((alt or 'generic') + '_' + variable)}",
                    alternative=alt,
                    variable=variable,
                    target_class=target_class,
                )
            )
    if not spec.membership_vars:
        return None
    if any(term.target_class is not None and term.target_class >= spec.num_classes for term in spec.utility_terms):
        return None
    return spec


def clone_spec(spec: ModelSpec) -> ModelSpec:
    return ModelSpec(
        dataset=spec.dataset,
        alternatives=list(spec.alternatives),
        choice_col=spec.choice_col,
        availability_cols=dict(spec.availability_cols),
        id_col=spec.id_col,
        utility_terms=[
            UtilityTerm(
                name=term.name,
                alternative=term.alternative,
                variable=term.variable,
                class_specific=term.class_specific,
                target_class=term.target_class,
            )
            for term in spec.utility_terms
        ],
        membership_vars=list(spec.membership_vars),
        num_classes=spec.num_classes,
        notes=dict(spec.notes),
    )


def spec_signature(spec: ModelSpec) -> tuple[Any, ...]:
    return (
        spec.num_classes,
        tuple(spec.membership_vars),
        tuple((term.alternative, term.variable, term.target_class) for term in spec.utility_terms),
    )


def evaluate_executed_variants(
    *,
    executed_variants: list[ExecutedVariant],
    anchor: PoolElement,
    data,
    baseline_eval: SkeletonEval,
    seed: int,
    round_index: int,
    lambda_complexity: float,
    maxiter: int,
    n_starts: int,
    logger,
) -> tuple[list[PoolElement], list[dict[str, Any]], list[dict[str, Any]]]:
    elems: list[PoolElement] = []
    rows: list[dict[str, Any]] = []
    moves: list[dict[str, Any]] = []
    for rank, variant in enumerate(executed_variants, start=1):
        fit = fit_skeleton(
            data,
            variant.spec,
            seed=seed + round_index * 1000 + rank,
            lambda_complexity=lambda_complexity,
            maxiter=maxiter,
            n_starts=n_starts,
        )
        evaluation = evaluate_fit(round_index, variant.proposal_id, variant.source, data, fit)
        uid = f"exec_r{round_index:02d}_{rank:02d}_{safe_token(variant.proposal_id)}"
        mechanism_transition = analyze_mechanism_transition(baseline_eval, evaluation, data)
        elem = PoolElement(uid, evaluation, {}, mechanism_transition, variant.source, variant.mode)
        elems.append(elem)
        objective = build_objective_vector(evaluation)
        row = enrich_payload(elem, in_pool=None)
        row["uid"] = elem.uid
        row["executor"] = {
            "edit_id": variant.edit_id,
            "edit_family": variant.edit_family,
            "components": list(variant.components),
            "variant_id": variant.variant_id,
            "edit_payload": variant.edit_payload,
            "objective_vector": objective,
            "anchor_proposal_id": anchor.evaluation.proposal_id,
        }
        rows.append(row)
        move = build_move_ledger_entry(round_index, anchor, evaluation, variant, objective)
        moves.append(move)
        logger.info(
            "round=%d variant=%s family=%s comps=%s val_acc=%.4f val_ce=%.4f train_to_sm=%.4f car_to_sm=%.4f",
            round_index,
            variant.variant_id,
            variant.edit_family,
            "+".join(variant.components),
            evaluation.metrics_validation["accuracy"],
            evaluation.metrics_validation["cross_entropy"],
            evaluation.targeted_flow_recall["TRAIN_to_SM"],
            evaluation.targeted_flow_recall["CAR_to_SM"],
        )
    return elems, rows, moves


def build_objective_vector(evaluation: SkeletonEval) -> dict[str, Any]:
    diagnosis = diagnose_failure_structure(evaluation)
    return {
        "val_accuracy": round(float(evaluation.metrics_validation["accuracy"]), 4),
        "val_cross_entropy": round(float(evaluation.metrics_validation["cross_entropy"]), 4),
        "val_auc_macro_ovr": round(float(evaluation.metrics_validation.get("auc_macro_ovr") or 0.0), 4),
        "train_to_sm": round(float(evaluation.targeted_flow_recall["TRAIN_to_SM"]), 4),
        "car_to_sm": round(float(evaluation.targeted_flow_recall["CAR_to_SM"]), 4),
        "train_recall": round(float(evaluation.targeted_flow_recall["TRAIN_recall"]), 4),
        "car_recall": round(float(evaluation.targeted_flow_recall["CAR_recall"]), 4),
        "n_overconcentrated_classes": int(diagnosis.get("n_overconcentrated_classes", 0)),
    }


def build_move_ledger_entry(
    round_index: int,
    anchor: PoolElement,
    evaluation: SkeletonEval,
    variant: ExecutedVariant,
    objective: dict[str, Any],
) -> dict[str, Any]:
    anchor_eval = anchor.evaluation
    delta_acc = float(evaluation.metrics_validation["accuracy"] - anchor_eval.metrics_validation["accuracy"])
    delta_ce = float(evaluation.metrics_validation["cross_entropy"] - anchor_eval.metrics_validation["cross_entropy"])
    delta_train = float(evaluation.targeted_flow_recall["TRAIN_to_SM"] - anchor_eval.targeted_flow_recall["TRAIN_to_SM"])
    delta_car = float(evaluation.targeted_flow_recall["CAR_to_SM"] - anchor_eval.targeted_flow_recall["CAR_to_SM"])
    if (delta_train < -0.02 or delta_car < -0.02) and delta_ce <= 0.01:
        outcome_type = "repair_gain"
    elif delta_ce < -0.003 or delta_acc > 0.004:
        outcome_type = "fit_gain"
    elif delta_ce > 0.01 and delta_train >= -0.01 and delta_car >= -0.01:
        outcome_type = "bad_move"
    else:
        outcome_type = "mixed_move"
    return {
        "round": round_index,
        "anchor_proposal_id": anchor_eval.proposal_id,
        "candidate_proposal_id": evaluation.proposal_id,
        "edit_id": variant.edit_id,
        "edit_family": variant.edit_family,
        "variant_id": variant.variant_id,
        "components": list(variant.components),
        "delta_val_accuracy": round(delta_acc, 4),
        "delta_val_cross_entropy": round(delta_ce, 4),
        "delta_train_to_sm": round(delta_train, 4),
        "delta_car_to_sm": round(delta_car, 4),
        "outcome_type": outcome_type,
        "objective_vector": objective,
    }


def build_move_memory(move_ledger: list[dict[str, Any]]) -> dict[str, Any]:
    prefer_family = dominant_family(
        [row for row in move_ledger if row.get("outcome_type") in {"repair_gain", "fit_gain"}]
    )
    avoid_family = dominant_family(
        [row for row in move_ledger if row.get("outcome_type") == "bad_move"]
    )
    return {
        "prefer_family": prefer_family,
        "avoid_family": avoid_family,
    }


def dominant_family(rows: list[dict[str, Any]]) -> str | None:
    counts: dict[str, int] = {}
    for row in rows:
        family = str(row.get("edit_family") or "").strip()
        if not family:
            continue
        counts[family] = counts.get(family, 0) + 1
    if not counts:
        return None
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]


def compact_move_memory_item(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "edit_id": row.get("edit_id"),
        "edit_family": row.get("edit_family"),
        "components": row.get("components"),
        "outcome_type": row.get("outcome_type"),
        "delta_val_accuracy": row.get("delta_val_accuracy"),
        "delta_val_cross_entropy": row.get("delta_val_cross_entropy"),
        "delta_train_to_sm": row.get("delta_train_to_sm"),
        "delta_car_to_sm": row.get("delta_car_to_sm"),
    }


def choose_balanced_anchor(buffer: list[PoolElement], screening_policy: str) -> PoolElement:
    return sorted(buffer, key=lambda elem: selection_key(elem.evaluation, screening_policy), reverse=True)[0]


def choose_stable_best(
    *,
    screened_candidates: list[PoolElement],
    stable_candidates: list[PoolElement],
    screening_policy: str,
) -> PoolElement:
    screened_by_proposal = {elem.evaluation.proposal_id: elem for elem in screened_candidates}

    def rank(elem: PoolElement) -> tuple[Any, ...]:
        screened = screened_by_proposal.get(elem.evaluation.proposal_id)
        gap_ce = 999.0
        gap_acc = 999.0
        gap_auc = 999.0
        gap_flow = 999.0
        if screened is not None:
            gap_ce = abs(float(elem.evaluation.metrics_validation["cross_entropy"]) - float(screened.evaluation.metrics_validation["cross_entropy"]))
            gap_acc = abs(float(elem.evaluation.metrics_validation["accuracy"]) - float(screened.evaluation.metrics_validation["accuracy"]))
            gap_auc = abs(
                float(elem.evaluation.metrics_validation.get("auc_macro_ovr") or 0.0)
                - float(screened.evaluation.metrics_validation.get("auc_macro_ovr") or 0.0)
            )
            gap_flow = abs(float(elem.evaluation.targeted_flow_recall["TRAIN_to_SM"]) - float(screened.evaluation.targeted_flow_recall["TRAIN_to_SM"])) + abs(
                float(elem.evaluation.targeted_flow_recall["CAR_to_SM"]) - float(screened.evaluation.targeted_flow_recall["CAR_to_SM"])
            )
        return (
            *selection_key(elem.evaluation, screening_policy),
            -gap_ce,
            -gap_acc,
            -gap_auc,
            -gap_flow,
        )

    return sorted(stable_candidates, key=rank, reverse=True)[0]


def update_small_buffer(candidates: list[PoolElement], buffer_size: int, screening_policy: str) -> list[PoolElement]:
    deduped = dedupe_by_signature(candidates, screening_policy)
    if not deduped:
        return []
    nondominated = [elem for elem in deduped if not any(dominates(other, elem) for other in deduped if other.uid != elem.uid)]
    representatives: list[PoolElement] = []
    fit_best = min(deduped, key=lambda elem: float(elem.evaluation.metrics_validation["cross_entropy"]))
    repair_best = min(
        deduped,
        key=lambda elem: (
            float(elem.evaluation.targeted_flow_recall["TRAIN_to_SM"] + elem.evaluation.targeted_flow_recall["CAR_to_SM"]),
            -float(elem.evaluation.targeted_flow_recall["TRAIN_recall"] + elem.evaluation.targeted_flow_recall["CAR_recall"]),
        ),
    )
    balanced_best = choose_balanced_anchor(deduped, screening_policy)
    for elem in [fit_best, repair_best, balanced_best]:
        if elem not in representatives:
            representatives.append(elem)

    selected: list[PoolElement] = []
    for elem in representatives + sorted(nondominated, key=lambda item: selection_key(item.evaluation, screening_policy), reverse=True):
        if any(spec_signature(other.evaluation.spec) == spec_signature(elem.evaluation.spec) for other in selected):
            continue
        selected.append(elem)
        if len(selected) >= buffer_size:
            break
    return selected


def run_stability_check(
    *,
    candidates: list[PoolElement],
    top_k: int,
    data,
    baseline_eval: SkeletonEval,
    seed: int,
    iteration: int,
    lambda_complexity: float,
    maxiter: int,
    n_starts: int,
    screening_policy: str,
    logger,
) -> tuple[list[PoolElement], list[dict[str, Any]], dict[str, Any]]:
    shortlisted = sorted(candidates, key=lambda elem: selection_key(elem.evaluation, screening_policy), reverse=True)[: max(1, top_k)]
    stable_elems: list[PoolElement] = []
    records: list[dict[str, Any]] = []
    fits_by_uid: dict[str, Any] = {}
    for rank, screened in enumerate(shortlisted, start=1):
        fit = fit_skeleton(
            data,
            screened.evaluation.spec,
            seed=seed + 7000 + rank,
            lambda_complexity=lambda_complexity,
            maxiter=maxiter,
            n_starts=n_starts,
        )
        evaluation = evaluate_fit(iteration, screened.evaluation.proposal_id, screened.evaluation.source, data, fit)
        mechanism_transition = analyze_mechanism_transition(baseline_eval, evaluation, data)
        stable_elem = PoolElement(
            f"stable_{rank:02d}_{safe_token(screened.evaluation.proposal_id)}",
            evaluation,
            {},
            mechanism_transition,
            screened.origin,
            screened.mode,
        )
        stable_elems.append(stable_elem)
        fits_by_uid[stable_elem.uid] = fit

        screen_acc = float(screened.evaluation.metrics_validation["accuracy"])
        screen_ce = float(screened.evaluation.metrics_validation["cross_entropy"])
        screen_auc = float(screened.evaluation.metrics_validation.get("auc_macro_ovr") or 0.0)
        stable_acc = float(evaluation.metrics_validation["accuracy"])
        stable_ce = float(evaluation.metrics_validation["cross_entropy"])
        stable_auc = float(evaluation.metrics_validation.get("auc_macro_ovr") or 0.0)
        screen_train = float(screened.evaluation.targeted_flow_recall["TRAIN_to_SM"])
        screen_car = float(screened.evaluation.targeted_flow_recall["CAR_to_SM"])
        stable_train = float(evaluation.targeted_flow_recall["TRAIN_to_SM"])
        stable_car = float(evaluation.targeted_flow_recall["CAR_to_SM"])
        records.append(
            {
                "proposal_id": screened.evaluation.proposal_id,
                "screen_mode": screened.mode,
                "screen_uid": screened.uid,
                "screen_metrics_validation": screened.evaluation.metrics_validation,
                "screen_targeted_flow_recall": public_targeted_flow_recall(screened.evaluation.targeted_flow_recall),
                "stability_metrics_validation": evaluation.metrics_validation,
                "stability_metrics_test": evaluation.metrics_test,
                "stability_targeted_flow_recall": public_targeted_flow_recall(evaluation.targeted_flow_recall),
                "delta_screen_to_stability": {
                    "val_accuracy": round(stable_acc - screen_acc, 4),
                    "val_cross_entropy": round(stable_ce - screen_ce, 4),
                    "val_auc_macro_ovr": round(stable_auc - screen_auc, 4),
                    "primary_confusion_share": round(stable_train - screen_train, 4),
                    "secondary_confusion_share": round(stable_car - screen_car, 4),
                },
            }
        )
        logger.info(
            "stability proposal=%s screen_val_acc=%.4f stable_val_acc=%.4f screen_val_ce=%.4f stable_val_ce=%.4f",
            screened.evaluation.proposal_id,
            screen_acc,
            stable_acc,
            screen_ce,
            stable_ce,
        )
    return stable_elems, records, fits_by_uid


def dominates(a: PoolElement, b: PoolElement) -> bool:
    a_eval = a.evaluation
    b_eval = b.evaluation
    a_diag = diagnose_failure_structure(a_eval)
    b_diag = diagnose_failure_structure(b_eval)
    comparisons = [
        float(a_eval.metrics_validation["accuracy"]) >= float(b_eval.metrics_validation["accuracy"]),
        float(a_eval.metrics_validation["cross_entropy"]) <= float(b_eval.metrics_validation["cross_entropy"]),
        float(a_eval.metrics_validation.get("auc_macro_ovr") or 0.0) >= float(b_eval.metrics_validation.get("auc_macro_ovr") or 0.0),
        float(a_eval.targeted_flow_recall["TRAIN_to_SM"]) <= float(b_eval.targeted_flow_recall["TRAIN_to_SM"]),
        float(a_eval.targeted_flow_recall["CAR_to_SM"]) <= float(b_eval.targeted_flow_recall["CAR_to_SM"]),
        float(a_eval.targeted_flow_recall["TRAIN_recall"]) >= float(b_eval.targeted_flow_recall["TRAIN_recall"]),
        float(a_eval.targeted_flow_recall["CAR_recall"]) >= float(b_eval.targeted_flow_recall["CAR_recall"]),
        int(a_diag.get("n_overconcentrated_classes", 0)) <= int(b_diag.get("n_overconcentrated_classes", 0)),
    ]
    strict = [
        float(a_eval.metrics_validation["accuracy"]) > float(b_eval.metrics_validation["accuracy"]),
        float(a_eval.metrics_validation["cross_entropy"]) < float(b_eval.metrics_validation["cross_entropy"]),
        float(a_eval.metrics_validation.get("auc_macro_ovr") or 0.0) > float(b_eval.metrics_validation.get("auc_macro_ovr") or 0.0),
        float(a_eval.targeted_flow_recall["TRAIN_to_SM"]) < float(b_eval.targeted_flow_recall["TRAIN_to_SM"]),
        float(a_eval.targeted_flow_recall["CAR_to_SM"]) < float(b_eval.targeted_flow_recall["CAR_to_SM"]),
        float(a_eval.targeted_flow_recall["TRAIN_recall"]) > float(b_eval.targeted_flow_recall["TRAIN_recall"]),
        float(a_eval.targeted_flow_recall["CAR_recall"]) > float(b_eval.targeted_flow_recall["CAR_recall"]),
        int(a_diag.get("n_overconcentrated_classes", 0)) < int(b_diag.get("n_overconcentrated_classes", 0)),
    ]
    return all(comparisons) and any(strict)


def dedupe_by_signature(candidates: list[PoolElement], screening_policy: str) -> list[PoolElement]:
    best_by_signature: dict[tuple[Any, ...], PoolElement] = {}
    for elem in candidates:
        signature = spec_signature(elem.evaluation.spec)
        previous = best_by_signature.get(signature)
        if previous is None or selection_key(elem.evaluation, screening_policy) > selection_key(previous.evaluation, screening_policy):
            best_by_signature[signature] = elem
    return list(best_by_signature.values())


def mark_buffer_rows(rows: list[dict[str, Any]], *, selected_ids: set[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        copied = dict(row)
        copied["in_pool_after_selection"] = row.get("uid") in selected_ids
        out.append(copied)
    return out


def compact_executed_variant(item: ExecutedVariant) -> dict[str, Any]:
    return {
        "variant_id": item.variant_id,
        "proposal_id": item.proposal_id,
        "mode": item.mode,
        "edit_id": item.edit_id,
        "edit_family": item.edit_family,
        "components": list(item.components),
        "spec_signature": {
            "num_classes": item.spec.num_classes,
            "membership_vars": list(item.spec.membership_vars),
            "utility_signature": utility_signature(item.spec),
        },
    }


def build_executor_round_memory_entry(
    *,
    round_index: int,
    anchor: PoolElement,
    buffer: list[PoolElement],
    action_request: dict[str, Any],
    round_moves: list[dict[str, Any]],
    screening_policy: str,
) -> dict[str, Any]:
    best = choose_balanced_anchor(buffer, screening_policy)
    good = sum(1 for row in round_moves if row.get("outcome_type") in {"repair_gain", "fit_gain"})
    bad = sum(1 for row in round_moves if row.get("outcome_type") == "bad_move")
    return {
        "round": round_index,
        "controller_mode": action_request.get("mode"),
        "controller_primary_action_family": action_request.get("primary_action_family"),
        "controller_target_failure_mode": action_request.get("target_failure_mode"),
        "anchor_proposal_id": anchor.evaluation.proposal_id,
        "best_proposal_id": best.evaluation.proposal_id,
        "best_mode": best.mode,
        "good_moves": good,
        "bad_moves": bad,
        "buffer_ids": [elem.evaluation.proposal_id for elem in buffer],
    }


def flatten_executor_history_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    flat = flatten_history_rows(rows)
    for out_row, row in zip(flat, rows, strict=False):
        executor = row.get("executor", {})
        out_row["edit_id"] = executor.get("edit_id")
        out_row["edit_family"] = executor.get("edit_family")
        out_row["execution_components"] = ",".join(executor.get("components", []))
        out_row["variant_id"] = executor.get("variant_id")
        objective = executor.get("objective_vector", {})
        out_row["obj_train_to_sm"] = objective.get("train_to_sm")
        out_row["obj_car_to_sm"] = objective.get("car_to_sm")
        out_row["obj_train_recall"] = objective.get("train_recall")
        out_row["obj_car_recall"] = objective.get("car_recall")
        out_row["obj_overconcentrated"] = objective.get("n_overconcentrated_classes")
    return flat


def write_executor_round_artifacts(
    output_dir: Path,
    round_index: int,
    buffer: list[PoolElement],
    history_rows: list[dict[str, Any]],
    move_ledger: list[dict[str, Any]],
) -> None:
    round_dir = output_dir / "buffer_rounds"
    round_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        round_dir / f"round_{round_index:02d}_buffer.json",
        {
            "rows": [enrich_payload(elem) for elem in buffer],
            "move_memory": build_move_memory(move_ledger),
        },
    )
    pd.DataFrame(flatten_executor_history_rows(history_rows)).to_csv(output_dir / "history.csv", index=False)


def write_edit_trace(
    trace_dir: Path,
    name: str,
    model: str,
    system_prompt: str,
    payload: dict[str, Any],
    raw_response: str,
    edits: list[LocalEditProposal],
    executed: list[dict[str, Any]],
) -> None:
    trace_dir.mkdir(parents=True, exist_ok=True)
    path = trace_dir / f"{name}.html"
    body = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        "<style>body{font-family:Segoe UI,Arial,sans-serif;line-height:1.45;margin:24px;max-width:1200px}pre{white-space:pre-wrap;background:#f6f8fa;border:1px solid #d0d7de;padding:12px;border-radius:6px}</style>",
        "</head><body>",
        f"<h1>{escape(name)}</h1>",
        f"<p><b>Model:</b> {escape(model)}</p>",
        "<h2>System Prompt</h2>",
        f"<pre>{escape(system_prompt)}</pre>",
        "<h2>Prompt Payload</h2>",
        f"<pre>{escape(json.dumps(payload, ensure_ascii=False, indent=2))}</pre>",
        "<h2>Raw Response</h2>",
        f"<pre>{escape(raw_response)}</pre>",
        "<h2>Parsed Edits</h2>",
        f"<pre>{escape(json.dumps([asdict(item) for item in edits], ensure_ascii=False, indent=2))}</pre>",
        "<h2>Executed Variants</h2>",
        f"<pre>{escape(json.dumps(executed, ensure_ascii=False, indent=2))}</pre>",
        "</body></html>",
    ]
    path.write_text("\n".join(body), encoding="utf-8")


if __name__ == "__main__":
    main()
