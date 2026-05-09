from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dice.data import load_swissmetro_repair_mvp, rebuild_terms, write_json
from dice.estimator import FitResult, fit_lccm, log_likelihood, predict
from dice.reporting import class_summary, write_fit_artifacts
from dice.search import initialize_lccm_from_mnl
from dice.spec import ModelSpec, UtilityTerm, default_swissmetro_spec
from dice.proposer import make_chatbot
from pipeline_metrics import predictive_metrics


MEMBERSHIP_CANDIDATES = ["AGE", "INCOME", "GA", "LUGGAGE"]
UTILITY_VARIABLE_CANDIDATES = [
    "__GENERIC_TT__",
    "__GENERIC_CO__",
    "__GENERIC_HE__",
    "SM_SEATS",
    "GA",
    "__I_LUGGAGE_GT0__",
    "__I_INCOME_HIGH__",
    "__I_PURPOSE_1__",
    "__I_PURPOSE_3__",
    "__GA_X_INCOME_HIGH__",
    "__GA_X_PURPOSE_1__",
]
ALTERNATIVE_TOKENS = ["TRAIN", "SM", "CAR", "GENERIC"]
MAX_UTILITY_BACKBONE_TERMS = 8


@dataclass(slots=True)
class SkeletonProposal:
    proposal_id: str
    num_classes: int
    membership_vars: list[str]
    utility_backbone: list[dict[str, Any]]
    target_error_flows: list[str]
    rationale: str
    source: str


@dataclass(slots=True)
class SkeletonEval:
    iteration: int
    proposal_id: str
    source: str
    spec: ModelSpec
    fit: FitResult
    ll_validation: float
    ll_test: float
    metrics_validation: dict[str, Any]
    metrics_test: dict[str, Any]
    confusion: list[dict[str, Any]]
    bad_classes: list[dict[str, Any]]
    targeted_flow_recall: dict[str, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LLM-proposed latent-class skeleton MVP with iterative elimination.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--provider", default="mock", choices=["mock", "ollama", "deepseek", "gptsapi"])
    parser.add_argument("--model", default=None)
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--proposals-per-iter", type=int, default=3)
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
    return parser.parse_args()


def setup_logger(output_dir: Path) -> logging.Logger:
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("stage12_llm_skeleton_mvp")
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


def main() -> None:
    args = parse_args()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir or f"runs/stage12_llm_skeleton_mvp_seed{args.seed}_{stamp}")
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
    logger.info(
        "baseline ll_val=%.3f ll_test=%.3f val_acc=%.4f val_ce=%.4f",
        baseline_eval.ll_validation,
        baseline_eval.ll_test,
        baseline_eval.metrics_validation["accuracy"],
        baseline_eval.metrics_validation["cross_entropy"],
    )
    write_fit_artifacts(output_dir / "baseline_fit", data, baseline_fit)
    write_json(output_dir / "baseline_eval.json", eval_payload(baseline_eval))

    history: list[dict[str, Any]] = [eval_payload(baseline_eval)]
    last_feedback = build_iteration_feedback(baseline_eval)
    current_best = baseline_eval

    for iteration in range(1, args.iterations + 1):
        logger.info("iteration=%d start best_so_far=%s", iteration, current_best.proposal_id)
        proposals, prompt_payload, raw_response = request_skeleton_proposals(
            chatbot=chatbot,
            baseline_eval=baseline_eval,
            current_best=current_best,
            feedback=last_feedback,
            iteration=iteration,
            seed=args.seed,
            max_classes=args.max_classes,
            proposals_per_iter=args.proposals_per_iter,
        )
        trace_path = write_llm_trace(
            output_dir / "llm_traces",
            iteration,
            chatbot.model if chatbot is not None else "mock",
            prompt_payload,
            raw_response,
            proposals,
        )
        logger.info("iteration=%d llm_trace=%s proposals=%d", iteration, trace_path, len(proposals))

        candidate_evals: list[SkeletonEval] = []
        for rank, proposal in enumerate(proposals, start=1):
            spec = instantiate_skeleton(proposal, base_spec)
            fit = fit_skeleton(
                data,
                spec,
                seed=args.seed + iteration * 100 + rank,
                lambda_complexity=args.lambda_complexity,
                maxiter=args.screen_maxiter,
                n_starts=args.screen_n_starts,
            )
            evaluation = evaluate_fit(iteration, proposal.proposal_id, proposal.source, data, fit)
            candidate_evals.append(evaluation)
            logger.info(
                "iteration=%d proposal=%s success=%s ll_val=%.3f ll_test=%.3f val_acc=%.4f val_ce=%.4f bad_classes=%s",
                iteration,
                proposal.proposal_id,
                fit.success,
                evaluation.ll_validation,
                evaluation.ll_test,
                evaluation.metrics_validation["accuracy"],
                evaluation.metrics_validation["cross_entropy"],
                evaluation.bad_classes,
            )

        candidate_evals.sort(key=lambda item: selection_key(item, args.screening_policy), reverse=True)
        iter_rows = [eval_payload(item) for item in candidate_evals]
        pd.DataFrame(flatten_eval_rows(iter_rows)).to_csv(output_dir / f"iteration_{iteration:02d}_screening.csv", index=False)
        write_json(output_dir / f"iteration_{iteration:02d}_screening.json", {"rows": iter_rows})

        winner = candidate_evals[0]
        if selection_key(winner, args.screening_policy) > selection_key(current_best, args.screening_policy):
            current_best = winner
            logger.info(
                "iteration=%d new_best=%s ll_val=%.3f val_acc=%.4f",
                iteration,
                winner.proposal_id,
                winner.ll_validation,
                winner.metrics_validation["accuracy"],
            )
        else:
            logger.info("iteration=%d no_new_best keep=%s", iteration, current_best.proposal_id)

        last_feedback = build_iteration_feedback(winner)
        history.extend(iter_rows)

    final_spec = current_best.spec
    final_fit = fit_skeleton(
        data,
        final_spec,
        seed=args.seed + 9900,
        lambda_complexity=args.lambda_complexity,
        maxiter=args.final_maxiter,
        n_starts=args.final_n_starts,
    )
    final_eval = evaluate_fit(args.iterations + 1, current_best.proposal_id, current_best.source, data, final_fit)
    write_fit_artifacts(output_dir / "final_fit", data, final_fit)
    write_json(output_dir / "final_eval.json", eval_payload(final_eval))
    write_json(
        output_dir / "summary.json",
        {
            "seed": args.seed,
            "baseline": eval_payload(baseline_eval),
            "best_screened": eval_payload(current_best),
            "final_refit": eval_payload(final_eval),
            "history": history,
        },
    )
    pd.DataFrame(flatten_eval_rows(history)).to_csv(output_dir / "history.csv", index=False)
    logger.info(
        "final proposal=%s ll_val=%.3f ll_test=%.3f test_acc=%.4f test_ce=%.4f output_dir=%s",
        final_eval.proposal_id,
        final_eval.ll_validation,
        final_eval.ll_test,
        final_eval.metrics_test["accuracy"],
        final_eval.metrics_test["cross_entropy"],
        output_dir,
    )


def fit_skeleton(
    data,
    spec: ModelSpec,
    seed: int,
    lambda_complexity: float,
    maxiter: int,
    n_starts: int,
) -> FitResult:
    mnl_spec = make_mnl_backbone_spec(spec)
    mnl_data = rebuild_terms(data, mnl_spec)
    mnl_fit = fit_lccm(
        mnl_data,
        mnl_spec,
        lambda_complexity=0.0,
        maxiter=maxiter,
        seed=seed,
        n_starts=1,
    )
    lccm_data = rebuild_terms(data, spec)
    init = initialize_lccm_from_mnl(mnl_fit, spec)
    return fit_lccm(
        lccm_data,
        spec,
        lambda_complexity=lambda_complexity,
        maxiter=maxiter,
        seed=seed,
        init_params=init,
        n_starts=n_starts,
    )


def evaluate_fit(iteration: int, proposal_id: str, source: str, data, fit: FitResult) -> SkeletonEval:
    rebuilt = rebuild_terms(data, fit.spec)
    probs, posterior, class_prob = predict(fit.params, rebuilt, fit.spec)
    val_idx = rebuilt.val_idx
    idx = rebuilt.test_idx
    ll_validation = float(log_likelihood(fit.params, rebuilt, fit.spec, val_idx))
    ll_test = float(log_likelihood(fit.params, rebuilt, fit.spec, idx))
    metrics_validation = predictive_metrics(rebuilt.y[val_idx], probs[val_idx], len(fit.spec.alternatives))
    metrics_test = predictive_metrics(rebuilt.y[idx], probs[idx], len(fit.spec.alternatives))
    confusion = confusion_rows(rebuilt.y[val_idx], probs[val_idx], fit.spec.alternatives)
    summary = class_summary(rebuilt, fit)
    bad_classes = identify_bad_classes(summary, fit.spec.alternatives)
    targeted = targeted_flow_stats(confusion, fit.spec)
    return SkeletonEval(
        iteration=iteration,
        proposal_id=proposal_id,
        source=source,
        spec=fit.spec,
        fit=fit,
        ll_validation=ll_validation,
        ll_test=ll_test,
        metrics_validation=metrics_validation,
        metrics_test=metrics_test,
        confusion=confusion,
        bad_classes=bad_classes,
        targeted_flow_recall=targeted,
    )


def confusion_rows(y_true: np.ndarray, probabilities: np.ndarray, alternatives: list[str]) -> list[dict[str, Any]]:
    pred = probabilities.argmax(axis=1)
    rows: list[dict[str, Any]] = []
    for i, true_alt in enumerate(alternatives):
        mask = y_true == i
        denom = max(1, int(mask.sum()))
        for j, pred_alt in enumerate(alternatives):
            count = int(np.sum(pred[mask] == j))
            rows.append(
                {
                    "true_choice": true_alt,
                    "pred_choice": pred_alt,
                    "count": count,
                    "row_share": float(count / denom),
                }
            )
    return rows


def identify_bad_classes(summary: dict[str, Any], alternatives: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    soft_sizes = summary["class_sizes_soft"]
    shares = summary["choice_shares_by_soft_class"]
    dominant_by_class = {}
    for class_name, alt_shares in shares.items():
        dominant_alt = max(alt_shares.items(), key=lambda kv: kv[1])[0]
        dominant_share = float(max(alt_shares.values()))
        dominant_by_class[class_name] = dominant_alt
        notes: list[str] = []
        if soft_sizes.get(class_name, 0.0) < 0.12:
            notes.append("tiny_class")
        if dominant_share > 0.80:
            notes.append(f"overconcentrated_on_{dominant_alt}")
        rows.append(
            {
                "class": class_name,
                "soft_size": float(soft_sizes.get(class_name, 0.0)),
                "dominant_alternative": dominant_alt,
                "dominant_share": dominant_share,
                "notes": notes,
            }
        )
    dominant_counts: dict[str, int] = {}
    for alt in dominant_by_class.values():
        dominant_counts[alt] = dominant_counts.get(alt, 0) + 1
    for row in rows:
        if dominant_counts.get(row["dominant_alternative"], 0) > 1:
            row["notes"] = [*row["notes"], f"redundant_axis_{row['dominant_alternative']}"]
    return rows


def _target_flow_aliases(spec: ModelSpec) -> dict[str, tuple[str, str]]:
    aliases = spec.notes.get("target_flow_aliases")
    if isinstance(aliases, dict) and aliases:
        return {str(k): (str(v[0]), str(v[1])) for k, v in aliases.items()}
    return {
        "TRAIN_to_SM": ("TRAIN", "SM"),
        "CAR_to_SM": ("CAR", "SM"),
        "TRAIN_recall": ("TRAIN", "TRAIN"),
        "CAR_recall": ("CAR", "CAR"),
    }


def _sorted_error_flows(confusion: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = [row for row in confusion if row["true_choice"] != row["pred_choice"]]
    return sorted(rows, key=lambda row: (-float(row["row_share"]), -int(row["count"]), row["true_choice"], row["pred_choice"]))


def _recall_for_choice(confusion: list[dict[str, Any]], choice: str) -> float:
    for row in confusion:
        if row["true_choice"] == choice and row["pred_choice"] == choice:
            return float(row["row_share"])
    return 0.0


def _dominant_sink_choice(confusion: list[dict[str, Any]]) -> str:
    totals: dict[str, float] = {}
    for row in confusion:
        if row["true_choice"] == row["pred_choice"]:
            continue
        totals[row["pred_choice"]] = totals.get(row["pred_choice"], 0.0) + float(row["count"])
    if not totals:
        return "dominant_sink_choice"
    return max(totals.items(), key=lambda kv: kv[1])[0]


def failure_mode_labels(spec: ModelSpec, confusion: list[dict[str, Any]] | None = None) -> dict[str, str]:
    labels = spec.notes.get("failure_mode_labels")
    if spec.dataset == "vaccine" and confusion:
        flows = _sorted_error_flows(confusion)
        primary = f"{flows[0]['true_choice']}->{flows[0]['pred_choice']}" if len(flows) >= 1 else "primary_confusion"
        secondary = f"{flows[1]['true_choice']}->{flows[1]['pred_choice']}" if len(flows) >= 2 else "secondary_confusion"
        return {
            "primary_confusion": primary,
            "secondary_confusion": secondary,
            "dominant_sink_choice": _dominant_sink_choice(confusion),
            "global_fit_gap": "global_fit_gap",
        }
    if isinstance(labels, dict) and labels:
        return {
            "primary_confusion": str(labels.get("primary_confusion", "primary_confusion")),
            "secondary_confusion": str(labels.get("secondary_confusion", "secondary_confusion")),
            "dominant_sink_choice": str(labels.get("dominant_sink_choice", "dominant_sink_choice")),
            "global_fit_gap": str(labels.get("global_fit_gap", "global_fit_gap")),
        }
    return {
        "primary_confusion": "TRAIN->SM",
        "secondary_confusion": "CAR->SM",
        "dominant_sink_choice": "SM_overconcentration",
        "global_fit_gap": "global_fit_gap",
    }


def targeted_flow_stats(confusion: list[dict[str, Any]], spec: ModelSpec) -> dict[str, float]:
    out = {
        "TRAIN_to_SM": 0.0,
        "CAR_to_SM": 0.0,
        "TRAIN_recall": 0.0,
        "CAR_recall": 0.0,
        "primary_confusion_share": 0.0,
        "secondary_confusion_share": 0.0,
        "primary_source_recall": 0.0,
        "secondary_source_recall": 0.0,
    }
    if spec.dataset == "vaccine":
        flows = _sorted_error_flows(confusion)
        if len(flows) >= 1:
            first = flows[0]
            out["primary_confusion_share"] = float(first["row_share"])
            out["TRAIN_to_SM"] = float(first["row_share"])
            out["primary_source_recall"] = _recall_for_choice(confusion, str(first["true_choice"]))
            out["TRAIN_recall"] = out["primary_source_recall"]
        if len(flows) >= 2:
            second = flows[1]
            out["secondary_confusion_share"] = float(second["row_share"])
            out["CAR_to_SM"] = float(second["row_share"])
            out["secondary_source_recall"] = _recall_for_choice(confusion, str(second["true_choice"]))
            out["CAR_recall"] = out["secondary_source_recall"]
        return out
    aliases = _target_flow_aliases(spec)
    for row in confusion:
        if row["true_choice"] == aliases["TRAIN_to_SM"][0] and row["pred_choice"] == aliases["TRAIN_to_SM"][1]:
            out["TRAIN_to_SM"] = float(row["row_share"])
            out["primary_confusion_share"] = float(row["row_share"])
        if row["true_choice"] == aliases["CAR_to_SM"][0] and row["pred_choice"] == aliases["CAR_to_SM"][1]:
            out["CAR_to_SM"] = float(row["row_share"])
            out["secondary_confusion_share"] = float(row["row_share"])
        if row["true_choice"] == aliases["TRAIN_recall"][0] and row["pred_choice"] == aliases["TRAIN_recall"][1]:
            out["TRAIN_recall"] = float(row["row_share"])
            out["primary_source_recall"] = float(row["row_share"])
        if row["true_choice"] == aliases["CAR_recall"][0] and row["pred_choice"] == aliases["CAR_recall"][1]:
            out["CAR_recall"] = float(row["row_share"])
            out["secondary_source_recall"] = float(row["row_share"])
    return out


def public_targeted_flow_recall(targeted_flow_recall: dict[str, float]) -> dict[str, float]:
    return {
        "primary_confusion_share": round(float(targeted_flow_recall.get("primary_confusion_share", targeted_flow_recall.get("TRAIN_to_SM", 0.0))), 4),
        "secondary_confusion_share": round(float(targeted_flow_recall.get("secondary_confusion_share", targeted_flow_recall.get("CAR_to_SM", 0.0))), 4),
        "primary_source_recall": round(float(targeted_flow_recall.get("primary_source_recall", targeted_flow_recall.get("TRAIN_recall", 0.0))), 4),
        "secondary_source_recall": round(float(targeted_flow_recall.get("secondary_source_recall", targeted_flow_recall.get("CAR_recall", 0.0))), 4),
    }


def build_iteration_feedback(evaluation: SkeletonEval) -> dict[str, Any]:
    class_failure_notes = summarize_class_failures(evaluation.bad_classes)
    failure_diagnosis = diagnose_failure_structure(evaluation)
    return {
        "proposal_id": evaluation.proposal_id,
        "metrics": {
            "validation_accuracy": round(float(evaluation.metrics_validation["accuracy"]), 4),
            "validation_cross_entropy": round(float(evaluation.metrics_validation["cross_entropy"]), 4),
            "validation_auc_macro_ovr": round(float(evaluation.metrics_validation.get("auc_macro_ovr") or 0.0), 4),
            "test_accuracy": round(float(evaluation.metrics_test["accuracy"]), 4),
            "test_cross_entropy": round(float(evaluation.metrics_test["cross_entropy"]), 4),
            "ll_test": round(float(evaluation.ll_test), 4),
            "ll_validation": round(float(evaluation.ll_validation), 4),
        },
        "dominant_error_flows": dominant_error_flow_rows(evaluation.targeted_flow_recall, evaluation.spec, evaluation.confusion),
        "targeted_flow_recall": public_targeted_flow_recall(evaluation.targeted_flow_recall),
        "bad_classes": evaluation.bad_classes,
        "class_failure_notes": class_failure_notes,
        "failure_diagnosis": failure_diagnosis,
        "skeleton": {
            "num_classes": evaluation.spec.num_classes,
            "membership_vars": evaluation.spec.membership_vars,
            "utility_terms": [
                {
                    "alternative": term.alternative or "GENERIC",
                    "variable": term.variable,
                    "target_class": term.target_class,
                }
                for term in evaluation.spec.utility_terms
                if term.variable not in {"__GENERIC_TT__", "__GENERIC_CO__", "__GENERIC_HE__", "SM_SEATS"}
            ],
        },
    }


def request_skeleton_proposals(
    chatbot,
    baseline_eval: SkeletonEval,
    current_best: SkeletonEval,
    feedback: dict[str, Any],
    iteration: int,
    seed: int,
    max_classes: int,
    proposals_per_iter: int,
) -> tuple[list[SkeletonProposal], dict[str, Any], str]:
    payload = build_skeleton_prompt_payload(
        baseline_eval=baseline_eval,
        current_best=current_best,
        feedback=feedback,
        iteration=iteration,
        seed=seed,
        max_classes=max_classes,
        proposals_per_iter=proposals_per_iter,
    )
    if chatbot is None:
        proposals = mock_skeleton_proposals(payload, proposals_per_iter)
        raw = json.dumps({"skeletons": [asdict(item) for item in proposals]}, ensure_ascii=False, indent=2)
        return proposals, payload, raw
    messages = [
        {
            "role": "system",
            "content": (
                "You propose bounded latent-class skeleton starts for Swissmetro. "
                "Use held-out predictive summaries and class-structure failures to revise the skeleton. "
                "Prefer skeletons that reduce one-sided collapse into a single alternative and keep TRAIN/CAR competition interpretable. "
                "Return valid JSON only. "
                "For each utility_backbone term, scope must be exactly 'all_classes' or 'class_<integer>' such as "
                "'class_0' or 'class_1'. Do not use ambiguous scope names like 'class_specific'."
            ),
        },
        {"role": "user", "content": json.dumps(round_prompt_numbers(payload), ensure_ascii=False)},
    ]
    last_error = ""
    raw = ""
    for attempt in range(1, 4):
        raw = chatbot.create(messages)
        try:
            proposals = parse_skeleton_response(raw, proposals_per_iter, max_classes)
            if proposals:
                return proposals, payload, raw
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
                        "Return JSON only with top-level {'skeletons': [...]} and each utility_backbone term using "
                        "scope exactly 'all_classes' or 'class_<integer>'."
                    ),
                }
            )
            messages = retry_messages
    raise ValueError(
        "Failed to parse LLM skeleton proposals after 3 attempts. "
        f"Last error={last_error}. Raw response:\n{raw}"
    )


def build_skeleton_prompt_payload(
    baseline_eval: SkeletonEval,
    current_best: SkeletonEval,
    feedback: dict[str, Any],
    iteration: int,
    seed: int,
    max_classes: int,
    proposals_per_iter: int,
) -> dict[str, Any]:
    feedback_mode = "prior_light" if iteration == 1 else "failure_aware"
    if iteration == 1:
        current_best_payload = {
            "proposal_id": feedback.get("proposal_id"),
            "metrics": feedback.get("metrics", {}),
            "bad_classes": feedback.get("bad_classes", []),
            "class_failure_notes": feedback.get("class_failure_notes", []),
            "failure_diagnosis": feedback.get("failure_diagnosis", {}),
            "skeleton": feedback.get("skeleton", {}),
        }
    else:
        current_best_payload = feedback
    payload = {
        "task": "latent_class_skeleton_search_mvp",
        "seed": seed,
        "iteration": iteration,
        "feedback_mode": feedback_mode,
        "goal": (
            "Propose multiple latent-class skeleton starts that may improve predictive performance over the current best skeleton. "
            "Reduce class degeneracy and improve held-out predictive quality with simple, interpretable latent-class skeleton changes."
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
        "baseline_model": {
            "metrics": {
                "validation_accuracy": round(float(baseline_eval.metrics_validation["accuracy"]), 4),
                "validation_cross_entropy": round(float(baseline_eval.metrics_validation["cross_entropy"]), 4),
                "validation_auc_macro_ovr": round(float(baseline_eval.metrics_validation.get("auc_macro_ovr") or 0.0), 4),
                "test_accuracy": round(float(baseline_eval.metrics_test["accuracy"]), 4),
                "ll_test": round(float(baseline_eval.ll_test), 4),
                "ll_validation": round(float(baseline_eval.ll_validation), 4),
            },
            "bad_classes": baseline_eval.bad_classes,
            "class_structure_summary": summarize_class_failures(baseline_eval.bad_classes),
        },
        "current_best": current_best_payload,
        "required_json_schema": {
            "skeletons": [
                {
                    "proposal_id": "short id",
                    "num_classes": "integer from allowed_num_classes",
                    "membership_vars": ["subset of allowed_membership_vars"],
                    "utility_backbone": [
                        {
                            "alternative": "one of allowed_alternatives",
                            "variable": "one of allowed_utility_variables",
                            "scope": "all_classes or class_0/class_1/class_2/class_3",
                        }
                    ],
                    "target_error_flows": ["TRAIN->SM", "CAR->SM", "TRAIN->CAR", "SM_overpull"],
                    "rationale": "one concise reason grounded in the failure pattern",
                }
            ]
        },
        "instruction": (
            f"Return exactly {proposals_per_iter} skeletons. "
            "In round 1, use only generic held-out model summary and class-structure issues. "
            "From round 2 onward, revise the skeleton using previous-round validation failure feedback."
        ),
    }
    if iteration > 1:
        payload["previous_round_feedback"] = {
            "proposal_id": feedback.get("proposal_id"),
            "metrics": feedback.get("metrics", {}),
            "dominant_error_flows": feedback.get("dominant_error_flows", []),
            "class_failure_notes": feedback.get("class_failure_notes", []),
            "failure_diagnosis": feedback.get("failure_diagnosis", {}),
            "bad_classes": feedback.get("bad_classes", []),
        }
    return payload


def mock_skeleton_proposals(payload: dict[str, Any], proposals_per_iter: int) -> list[SkeletonProposal]:
    dataset_name = str(payload.get("dataset_name") or "swissmetro")
    if dataset_name in {"energy_california", "energy_us_multi"}:
        rows = [
            SkeletonProposal(
                proposal_id="skel_state_price_axis",
                num_classes=3,
                membership_vars=["state"],
                utility_backbone=[
                    {"alternative": "GENERIC", "variable": "__GENERIC_USD__", "scope": "all_classes"},
                    {"alternative": "GENERIC", "variable": "__GENERIC_REN__", "scope": "class_1"},
                ],
                target_error_flows=["PLAN_A->PLAN_B", "PLAN_B->PLAN_A"],
                rationale="Use state to split price-sensitive and greener electricity-plan preferences.",
                source="mock",
            ),
            SkeletonProposal(
                proposal_id="skel_state_nuclear_mix",
                num_classes=4,
                membership_vars=["state"],
                utility_backbone=[
                    {"alternative": "GENERIC", "variable": "__GENERIC_NUC__", "scope": "class_0"},
                    {"alternative": "GENERIC", "variable": "__GENERIC_GAS__", "scope": "class_2"},
                ],
                target_error_flows=["PLAN_A->PLAN_B", "PLAN_B->PLAN_A"],
                rationale="Probe a richer split between nuclear-sensitive, gas-sensitive, and renewable-oriented households.",
                source="mock",
            ),
            SkeletonProposal(
                proposal_id="skel_state_price_simple",
                num_classes=3,
                membership_vars=["state"],
                utility_backbone=[
                    {"alternative": "GENERIC", "variable": "__GENERIC_USD__", "scope": "all_classes"},
                    {"alternative": "GENERIC", "variable": "__GENERIC_MDL__", "scope": "class_0"},
                ],
                target_error_flows=["PLAN_A->PLAN_B"],
                rationale="Keep the backbone compact while testing state-linked price and medium-load sensitivity.",
                source="mock",
            ),
        ]
        return rows[:proposals_per_iter]
    if dataset_name == "stoves":
        rows = [
            SkeletonProposal(
                proposal_id="skel_stove_status_quo_axis",
                num_classes=3,
                membership_vars=["mostpatient", "total_exp"],
                utility_backbone=[
                    {"alternative": "GENERIC", "variable": "__GENERIC_TRAD__", "scope": "all_classes"},
                    {"alternative": "GENERIC", "variable": "__GENERIC_PRICE__", "scope": "class_1"},
                ],
                target_error_flows=["ALT1->ALT3", "ALT2->ALT3"],
                rationale="Separate status-quo inertia from affordability-driven improved-stove adoption.",
                source="mock",
            ),
            SkeletonProposal(
                proposal_id="skel_stove_smoke_axis",
                num_classes=4,
                membership_vars=["female_hh", "mostpatient", "mostrisk"],
                utility_backbone=[
                    {"alternative": "GENERIC", "variable": "__GENERIC_SMOKE__", "scope": "class_0"},
                    {"alternative": "GENERIC", "variable": "__GENERIC_TRAD__", "scope": "class_2"},
                ],
                target_error_flows=["ALT1->ALT3", "ALT2->ALT3"],
                rationale="Probe a richer split between smoke-sensitive households and traditional-stove loyalists.",
                source="mock",
            ),
            SkeletonProposal(
                proposal_id="skel_stove_price_simple",
                num_classes=3,
                membership_vars=["total_exp", "educhh"],
                utility_backbone=[
                    {"alternative": "GENERIC", "variable": "__GENERIC_PRICE__", "scope": "all_classes"},
                    {"alternative": "GENERIC", "variable": "__GENERIC_FUEL__", "scope": "class_0"},
                ],
                target_error_flows=["ALT1->ALT3"],
                rationale="Keep the backbone compact while testing expenditure-linked price and fuel tradeoffs.",
                source="mock",
            ),
        ]
        return rows[:proposals_per_iter]
    rows = [
        SkeletonProposal(
            proposal_id="skel_train_car_axis",
            num_classes=3,
            membership_vars=["AGE", "GA"],
            utility_backbone=[
                {"alternative": "TRAIN", "variable": "GA", "scope": "class_0"},
                {"alternative": "CAR", "variable": "__I_LUGGAGE_GT0__", "scope": "class_1"},
            ],
            target_error_flows=["TRAIN->SM", "CAR->SM"],
            rationale="Separate TRAIN and CAR competition axes early to reduce pull into SM.",
            source="mock",
        ),
        SkeletonProposal(
            proposal_id="skel_income_purpose_split",
            num_classes=4,
            membership_vars=["AGE", "INCOME", "PURPOSE"] if "PURPOSE" in MEMBERSHIP_CANDIDATES else ["AGE", "INCOME", "GA"],
            utility_backbone=[
                {"alternative": "TRAIN", "variable": "__I_INCOME_HIGH__", "scope": "class_0"},
                {"alternative": "CAR", "variable": "__I_PURPOSE_1__", "scope": "class_2"},
            ],
            target_error_flows=["TRAIN->SM", "CAR->SM"],
            rationale="Use richer membership partitioning and alternative-specific subgroup utility slots.",
            source="mock",
        ),
        SkeletonProposal(
            proposal_id="skel_generic_plus_train",
            num_classes=3,
            membership_vars=["AGE", "LUGGAGE"],
            utility_backbone=[
                {"alternative": "TRAIN", "variable": "__I_LUGGAGE_GT0__", "scope": "all_classes"},
                {"alternative": "GENERIC", "variable": "__GENERIC_TT__", "scope": "all_classes"},
            ],
            target_error_flows=["TRAIN->SM"],
            rationale="Keep backbone simple while forcing a global TRAIN subgroup axis.",
            source="mock",
        ),
    ]
    return rows[:proposals_per_iter]


def parse_skeleton_response(raw: str, proposals_per_iter: int, max_classes: int) -> list[SkeletonProposal]:
    try:
        match_start = raw.find("{")
        match_end = raw.rfind("}")
        if match_start < 0 or match_end < 0:
            return []
        obj = json.loads(raw[match_start : match_end + 1])
    except json.JSONDecodeError:
        return []
    items = obj.get("skeletons", [])
    if not isinstance(items, list):
        return []
    proposals: list[SkeletonProposal] = []
    for idx, item in enumerate(items[:proposals_per_iter], start=1):
        if not isinstance(item, dict):
            continue
        num_classes = int(item.get("num_classes", 2))
        if num_classes < 2 or num_classes > max_classes:
            continue
        membership_vars = [str(x) for x in item.get("membership_vars", []) if str(x) in MEMBERSHIP_CANDIDATES]
        utility_backbone = []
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
                    f"Raw response snippet: {raw[:500]}"
                )
            utility_backbone.append({"alternative": alt, "variable": var, "scope": scope})
        proposals.append(
            SkeletonProposal(
                proposal_id=str(item.get("proposal_id") or f"llm_skel_{idx}"),
                num_classes=num_classes,
                membership_vars=membership_vars,
                utility_backbone=utility_backbone,
                target_error_flows=[str(x) for x in item.get("target_error_flows", [])][:3],
                rationale=str(item.get("rationale") or ""),
                source="llm",
            )
        )
    return proposals


def instantiate_skeleton(proposal: SkeletonProposal, base_spec: ModelSpec) -> ModelSpec:
    spec = ModelSpec(
        dataset=base_spec.dataset,
        alternatives=base_spec.alternatives,
        choice_col=base_spec.choice_col,
        availability_cols=base_spec.availability_cols,
        id_col=base_spec.id_col,
        utility_terms=list(base_spec.utility_terms),
        membership_vars=list(proposal.membership_vars),
        num_classes=proposal.num_classes,
        notes=base_spec.notes,
    )
    terms = list(spec.utility_terms)
    for idx, term in enumerate(proposal.utility_backbone):
        alt = None if term["alternative"] == "GENERIC" else term["alternative"]
        scope = term["scope"]
        variable = term["variable"]
        if scope == "all_classes":
            if not spec.has_term(alt, variable):
                terms.append(
                    UtilityTerm(
                        name=f"skel_{idx}_{(alt or 'generic').lower()}_{safe_token(variable)}",
                        alternative=alt,
                        variable=variable,
                        target_class=None,
                    )
                )
        elif re.fullmatch(r"class_\d+", scope):
            klass = int(scope.split("_", 1)[1])
            if klass < spec.num_classes and not spec.has_targeted_term(alt, variable, klass):
                terms.append(
                    UtilityTerm(
                        name=f"skel_{idx}_{(alt or 'generic').lower()}_{safe_token(variable)}_class{klass}",
                        alternative=alt,
                        variable=variable,
                        target_class=klass,
                    )
                )
        else:
            raise ValueError(
                f"Unsupported utility scope '{scope}' in proposal '{proposal.proposal_id}'. "
                "Expected 'all_classes' or 'class_<integer>'."
            )
    spec.utility_terms = terms
    return spec


def make_mnl_backbone_spec(spec: ModelSpec) -> ModelSpec:
    seen: set[tuple[str | None, str]] = set()
    utility_terms: list[UtilityTerm] = []
    for term in spec.utility_terms:
        key = (term.alternative, term.variable)
        if key in seen:
            continue
        seen.add(key)
        utility_terms.append(
            UtilityTerm(
                name=term.name,
                alternative=term.alternative,
                variable=term.variable,
                target_class=None,
            )
        )
    return ModelSpec(
        dataset=spec.dataset,
        alternatives=spec.alternatives,
        choice_col=spec.choice_col,
        availability_cols=spec.availability_cols,
        id_col=spec.id_col,
        utility_terms=utility_terms,
        membership_vars=[],
        num_classes=1,
        notes=spec.notes,
    )


def selection_key(item: SkeletonEval, policy: str) -> tuple[float, ...]:
    # Use LL only as a viability guardrail; ranking order depends on the ablation policy.
    ll_guardrail = 1.0 if item.ll_validation >= -460.0 else 0.0
    ce = -float(item.metrics_validation["cross_entropy"])
    auc = float(item.metrics_validation.get("auc_macro_ovr") or 0.0)
    acc = float(item.metrics_validation["accuracy"])
    f1 = float(item.metrics_validation.get("f1_macro") or 0.0)
    flow = flow_screening_features(item.targeted_flow_recall)
    if policy == "calibration_first":
        return (ce, auc, f1, ll_guardrail)
    if policy == "balanced":
        return (0.5 * (acc + f1), ce, auc, ll_guardrail)
    if policy == "balanced_v2":
        return (
            flow["guardrail_pass"],
            0.5 * (acc + f1),
            ce,
            auc,
            flow["recall_floor"],
            flow["worst_flow_score"],
            ll_guardrail,
        )
    return (ce, auc, acc, ll_guardrail)


def flow_screening_features(targeted_flow_recall: dict[str, float]) -> dict[str, float]:
    train_to_sm = float(targeted_flow_recall.get("primary_confusion_share", targeted_flow_recall.get("TRAIN_to_SM", 0.0)))
    car_to_sm = float(targeted_flow_recall.get("secondary_confusion_share", targeted_flow_recall.get("CAR_to_SM", 0.0)))
    train_recall = float(targeted_flow_recall.get("primary_source_recall", targeted_flow_recall.get("TRAIN_recall", 0.0)))
    car_recall = float(targeted_flow_recall.get("secondary_source_recall", targeted_flow_recall.get("CAR_recall", 0.0)))
    one_sided_train = train_to_sm <= 0.56 and car_to_sm >= 0.68 and (car_to_sm - train_to_sm) >= 0.14
    one_sided_car = car_to_sm <= 0.56 and train_to_sm >= 0.68 and (train_to_sm - car_to_sm) >= 0.14
    return {
        "train_to_sm": train_to_sm,
        "car_to_sm": car_to_sm,
        "train_recall": train_recall,
        "car_recall": car_recall,
        "guardrail_pass": 0.0 if (one_sided_train or one_sided_car) else 1.0,
        "recall_floor": min(train_recall, car_recall),
        "worst_flow_score": -max(train_to_sm, car_to_sm),
        "imbalance": abs(train_to_sm - car_to_sm),
        "one_sided_train_collapse": 1.0 if one_sided_train else 0.0,
        "one_sided_car_collapse": 1.0 if one_sided_car else 0.0,
    }


def summarize_class_failures(bad_classes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    notes: list[dict[str, Any]] = []
    for row in bad_classes:
        class_name = str(row.get("class", ""))
        dominant_alt = str(row.get("dominant_alternative", ""))
        dominant_share = float(row.get("dominant_share", 0.0))
        for note in row.get("notes", []):
            notes.append(
                {
                    "class": class_name,
                    "dominant_alternative": dominant_alt,
                    "dominant_share": round(dominant_share, 4),
                    "note": str(note),
                }
            )
    return notes


def dominant_error_flow_rows(
    targeted_flow_recall: dict[str, float], spec: ModelSpec, confusion: list[dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    aliases = _target_flow_aliases(spec)
    labels = failure_mode_labels(spec, confusion)
    if spec.dataset == "vaccine" and confusion:
        flows = _sorted_error_flows(confusion)
        mapping = []
        if len(flows) >= 1:
            mapping.append(("TRAIN_to_SM", flows[0]["true_choice"], flows[0]["pred_choice"], labels["primary_confusion"]))
        if len(flows) >= 2:
            mapping.append(("CAR_to_SM", flows[1]["true_choice"], flows[1]["pred_choice"], labels["secondary_confusion"]))
    else:
        mapping = [
            ("TRAIN_to_SM", aliases["TRAIN_to_SM"][0], aliases["TRAIN_to_SM"][1], labels["primary_confusion"]),
            ("CAR_to_SM", aliases["CAR_to_SM"][0], aliases["CAR_to_SM"][1], labels["secondary_confusion"]),
        ]
    rows: list[dict[str, Any]] = []
    for key, true_alt, pred_alt, flow_label in mapping:
        share = float(targeted_flow_recall.get(key, 0.0))
        rows.append(
            {
                "flow": flow_label,
                "true_choice": true_alt,
                "pred_choice": pred_alt,
                "row_share": round(share, 4),
            }
        )
    rows.sort(key=lambda item: item["row_share"], reverse=True)
    return rows


def diagnose_failure_structure(evaluation: SkeletonEval) -> dict[str, Any]:
    flows = flow_screening_features(evaluation.targeted_flow_recall)
    overconcentrated = [
        row for row in evaluation.bad_classes if any("overconcentrated_on_" in str(note) for note in row.get("notes", []))
    ]
    redundant = [
        row for row in evaluation.bad_classes if any("redundant_axis_" in str(note) for note in row.get("notes", []))
    ]
    likely_membership_issue = bool(len(overconcentrated) + len(redundant) >= 2 or max(flows["train_to_sm"], flows["car_to_sm"]) >= 0.72)
    likely_utility_axis_issue = bool(
        flows["one_sided_train_collapse"]
        or flows["one_sided_car_collapse"]
        or (flows["imbalance"] >= 0.12 and max(flows["train_to_sm"], flows["car_to_sm"]) >= 0.60)
    )
    if evaluation.spec.dataset == "vaccine":
        if flows["one_sided_train_collapse"]:
            competition_focus = ["BOOSTER_vs_VAX"]
        elif flows["one_sided_car_collapse"]:
            competition_focus = ["UNVAX_vs_VAX"]
        elif max(flows["train_to_sm"], flows["car_to_sm"]) >= 0.60:
            competition_focus = ["UNVAX_vs_VAX_AND_BOOSTER"]
        else:
            competition_focus = []
    else:
        if flows["one_sided_train_collapse"]:
            competition_focus = ["CAR_vs_SM"]
        elif flows["one_sided_car_collapse"]:
            competition_focus = ["TRAIN_vs_SM"]
        elif max(flows["train_to_sm"], flows["car_to_sm"]) >= 0.60:
            competition_focus = ["TRAIN_and_CAR_vs_SM"]
        else:
            competition_focus = []
    return {
        "likely_membership_issue": likely_membership_issue,
        "likely_utility_axis_issue": likely_utility_axis_issue,
        "competition_focus": competition_focus,
        "n_overconcentrated_classes": len(overconcentrated),
        "n_redundant_axes": len(redundant),
        "one_sided_train_collapse": bool(flows["one_sided_train_collapse"]),
        "one_sided_car_collapse": bool(flows["one_sided_car_collapse"]),
    }


def screening_reason(item: SkeletonEval) -> str:
    flow = flow_screening_features(item.targeted_flow_recall)
    diagnosis = diagnose_failure_structure(item)
    reasons: list[str] = []
    if not flow["guardrail_pass"]:
        if flow["one_sided_train_collapse"]:
            reasons.append("rejected_for_one_sided_car_collapse")
        if flow["one_sided_car_collapse"]:
            reasons.append("rejected_for_one_sided_train_collapse")
    else:
        reasons.append("kept_under_balanced_v2")
    if diagnosis["likely_membership_issue"]:
        reasons.append("membership_axis_still_stressed")
    if diagnosis["likely_utility_axis_issue"]:
        reasons.append("utility_axis_adjustment_needed")
    if flow["train_to_sm"] <= 0.58 and flow["car_to_sm"] <= 0.62:
        reasons.append("dual_flow_improvement")
    return ";".join(reasons)


def eval_payload(item: SkeletonEval) -> dict[str, Any]:
    failure_diagnosis = diagnose_failure_structure(item)
    flow_features = flow_screening_features(item.targeted_flow_recall)
    return {
        "iteration": item.iteration,
        "proposal_id": item.proposal_id,
        "source": item.source,
        "num_classes": item.spec.num_classes,
        "membership_vars": item.spec.membership_vars,
        "utility_terms": [
            {
                "alternative": term.alternative or "GENERIC",
                "variable": term.variable,
                "target_class": term.target_class,
            }
            for term in item.spec.utility_terms
        ],
        "success": item.fit.success,
        "message": item.fit.message,
        "ll_train": float(item.fit.ll_train),
        "ll_val": float(item.fit.ll_val),
        "ll_validation": float(item.ll_validation),
        "ll_test": float(item.ll_test),
        "score": float(item.fit.score),
        "complexity": int(item.fit.complexity),
        "metrics_validation": item.metrics_validation,
        "metrics_test": item.metrics_test,
        "confusion_validation": item.confusion,
        "bad_classes": item.bad_classes,
        "targeted_flow_recall": public_targeted_flow_recall(item.targeted_flow_recall),
        "failure_diagnosis": failure_diagnosis,
        "screening_reason": screening_reason(item),
        "screening_guardrail_pass": bool(flow_features["guardrail_pass"]),
    }


def flatten_eval_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        out.append(
            {
                "iteration": row["iteration"],
                "proposal_id": row["proposal_id"],
                "source": row["source"],
                "num_classes": row["num_classes"],
                "membership_vars": ",".join(row["membership_vars"]),
                "ll_validation": row["ll_validation"],
                "ll_test": row["ll_test"],
                "ll_val": row["ll_val"],
                "score": row["score"],
                "complexity": row["complexity"],
                "val_accuracy": row["metrics_validation"]["accuracy"],
                "val_cross_entropy": row["metrics_validation"]["cross_entropy"],
                "val_auc_macro_ovr": row["metrics_validation"].get("auc_macro_ovr"),
                "test_accuracy": row["metrics_test"]["accuracy"],
                "test_cross_entropy": row["metrics_test"]["cross_entropy"],
                "primary_confusion_share": row["targeted_flow_recall"].get("primary_confusion_share"),
                "secondary_confusion_share": row["targeted_flow_recall"].get("secondary_confusion_share"),
                "primary_source_recall": row["targeted_flow_recall"].get("primary_source_recall"),
                "secondary_source_recall": row["targeted_flow_recall"].get("secondary_source_recall"),
                "n_overconcentrated_classes": sum(
                    1 for item in row["bad_classes"] if any("overconcentrated_on_" in str(note) for note in item.get("notes", []))
                ),
                "n_redundant_axes": sum(
                    1 for item in row["bad_classes"] if any("redundant_axis_" in str(note) for note in item.get("notes", []))
                ),
                "likely_membership_issue": row.get("failure_diagnosis", {}).get("likely_membership_issue"),
                "likely_utility_axis_issue": row.get("failure_diagnosis", {}).get("likely_utility_axis_issue"),
                "competition_focus": ",".join(row.get("failure_diagnosis", {}).get("competition_focus", [])),
                "screening_reason": row.get("screening_reason"),
                "screening_guardrail_pass": row.get("screening_guardrail_pass"),
                "bad_classes": json.dumps(row["bad_classes"], ensure_ascii=False),
            }
        )
    return out


def round_prompt_numbers(obj: Any) -> Any:
    if isinstance(obj, float):
        return round(obj, 4)
    if isinstance(obj, dict):
        return {key: round_prompt_numbers(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [round_prompt_numbers(value) for value in obj]
    return obj


def safe_token(value: str) -> str:
    token = "".join(ch if ch.isalnum() else "_" for ch in value).strip("_").lower()
    while "__" in token:
        token = token.replace("__", "_")
    return token or "term"


def write_llm_trace(
    trace_dir: Path,
    iteration: int,
    model: str,
    payload: dict[str, Any],
    raw_response: str,
    proposals: list[SkeletonProposal],
) -> Path:
    trace_dir.mkdir(parents=True, exist_ok=True)
    path = trace_dir / f"skeleton_iter_{iteration:02d}.html"
    body = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        "<style>body{font-family:Segoe UI,Arial,sans-serif;line-height:1.45;margin:24px;max-width:1200px}pre{white-space:pre-wrap;background:#f6f8fa;border:1px solid #d0d7de;padding:12px;border-radius:6px}</style>",
        "</head><body>",
        f"<h1>Skeleton MVP Trace Iteration {iteration}</h1>",
        f"<p><b>Model:</b> {escape(model)}</p>",
        "<h2>Prompt Payload</h2>",
        f"<pre>{escape(json.dumps(payload, ensure_ascii=False, indent=2))}</pre>",
        "<h2>Raw Response</h2>",
        f"<pre>{escape(raw_response)}</pre>",
        "<h2>Parsed Proposals</h2>",
        f"<pre>{escape(json.dumps([asdict(item) for item in proposals], ensure_ascii=False, indent=2))}</pre>",
        "</body></html>",
    ]
    path.write_text("\n".join(body), encoding="utf-8")
    return path


if __name__ == "__main__":
    main()
