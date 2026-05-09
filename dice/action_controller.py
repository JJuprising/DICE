from __future__ import annotations

import json
import re
from typing import Any

from run_stage12_llm_skeleton_mvp import diagnose_failure_structure, failure_mode_labels, public_targeted_flow_recall

DEFAULT_UTILITY_TERMS = {"__GENERIC_TT__", "__GENERIC_CO__", "__GENERIC_HE__", "SM_SEATS"}
ACTION_FAMILIES = {"class_resolution", "membership_axis", "utility_axis", "none"}
MODES = {"refine", "jump"}
TARGET_FAILURE_MODES = {"primary_confusion", "secondary_confusion", "dominant_sink_choice", "global_fit_gap"}
TARGET_SCOPES = {"all_class", "class_targeted", "subgroup_targeted", "none"}


def build_action_request(
    *,
    chatbot,
    model_name: str,
    current_best,
    baseline_eval,
    pool: list[Any],
    memory_bank: dict[str, Any],
    round_memory: list[dict[str, Any]],
    allowed_membership_vars: list[str],
    allowed_utility_variables: list[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    packet, rules_fallback = build_controller_packet(
        current_best=current_best,
        baseline_eval=baseline_eval,
        pool=pool,
        memory_bank=memory_bank,
        round_memory=round_memory,
        allowed_membership_vars=allowed_membership_vars,
        allowed_utility_variables=allowed_utility_variables,
    )
    meta = {
        "controller_source": "rules",
        "controller_used_fallback": True,
        "controller_fallback_reason": "rules_only",
        "controller_valid": True,
        "controller_raw_response": "",
        "controller_parsed_response": None,
        "controller_packet": packet,
    }
    if chatbot is None:
        return rules_fallback, meta

    messages = [
        {
            "role": "system",
            "content": (
                "You are a bounded action controller for latent-class choice model search. "
                "Choose only the next compact search action using the structured packet. "
                "Respect the rules_fallback as a strong baseline, but you may override it if the evidence clearly supports it. "
                "Do not invent variables outside preferred_variables or allowed variables. "
                "Return valid JSON only."
            ),
        },
        {"role": "user", "content": json.dumps(packet, ensure_ascii=False)},
    ]
    raw = ""
    parsed = None
    last_reason = "parse_failed"
    try:
        for _ in range(3):
            raw = chatbot.create(messages)
            parsed = parse_action_request(raw)
            valid, reason = validate_action_request(
                parsed,
                num_classes=current_best.evaluation.spec.num_classes,
                allowed_membership_vars=allowed_membership_vars,
                allowed_utility_variables=allowed_utility_variables,
            )
            last_reason = reason
            if valid:
                meta.update(
                    {
                        "controller_source": model_name,
                        "controller_used_fallback": False,
                        "controller_fallback_reason": "",
                        "controller_valid": True,
                        "controller_raw_response": raw,
                        "controller_parsed_response": parsed,
                        "controller_llm_call": getattr(chatbot, "last_call", None),
                    }
                )
                return apply_rule_guardrails(parsed, rules_fallback), meta
            messages = [
                *messages,
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": (
                        "Your previous response did not satisfy the required schema or constraints. "
                        f"Reason: {reason}. "
                        "Return JSON only with keys: mode, primary_action_family, target_failure_mode, "
                        "target_scope, preferred_target_class, preferred_variables, forbidden_moves, confidence."
                    ),
                },
            ]
    except Exception as exc:  # pragma: no cover - preserve pipeline
        last_reason = f"exception:{type(exc).__name__}"
    meta.update(
        {
            "controller_source": "rules_fallback",
            "controller_used_fallback": True,
            "controller_fallback_reason": last_reason,
            "controller_valid": False,
            "controller_raw_response": raw,
            "controller_parsed_response": parsed,
            "controller_llm_call": getattr(chatbot, "last_call", None),
        }
    )
    return rules_fallback, meta


def build_controller_packet(
    *,
    current_best,
    baseline_eval,
    pool: list[Any],
    memory_bank: dict[str, Any],
    round_memory: list[dict[str, Any]],
    allowed_membership_vars: list[str],
    allowed_utility_variables: list[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    rules_fallback = rule_action_request(
        current_best=current_best,
        baseline_eval=baseline_eval,
        pool=pool,
        memory_bank=memory_bank,
        round_memory=round_memory,
        allowed_utility_variables=allowed_utility_variables,
    )
    packet = {
        "task": "stage12_pool_action_controller",
        "current_best": compact_current_best(current_best, baseline_eval),
        "pool_summary": [compact_pool_elem(elem) for elem in pool[:3]],
        "trajectory_memory": round_memory[-3:],
        "memory_bank": memory_bank,
        "allowed_action_families": sorted(item for item in ACTION_FAMILIES if item != "none"),
        "allowed_modes": sorted(MODES),
        "allowed_target_failure_modes": sorted(TARGET_FAILURE_MODES),
        "allowed_target_scopes": sorted(TARGET_SCOPES),
        "allowed_membership_vars": allowed_membership_vars,
        "allowed_utility_variables": allowed_utility_variables,
        "rules_fallback": rules_fallback,
        "required_json_schema": {
            "mode": "refine | jump",
            "primary_action_family": "class_resolution | membership_axis | utility_axis",
            "target_failure_mode": "primary_confusion | secondary_confusion | dominant_sink_choice | global_fit_gap",
            "target_scope": "all_class | class_targeted | subgroup_targeted | none",
            "preferred_target_class": "integer in [0, num_classes-1] or null",
            "preferred_variables": "list of variable keys",
            "forbidden_moves": "list of short strings",
            "confidence": "number in [0,1]",
        },
    }
    return packet, rules_fallback


def compact_current_best(current_best, baseline_eval) -> dict[str, Any]:
    evaluation = current_best.evaluation
    diagnosis = diagnose_failure_structure(evaluation)
    labels = failure_mode_labels(evaluation.spec, evaluation.confusion)
    public_flow = public_targeted_flow_recall(evaluation.targeted_flow_recall)
    return {
        "proposal_id": evaluation.proposal_id,
        "num_classes": evaluation.spec.num_classes,
        "membership_vars": list(evaluation.spec.membership_vars),
        "utility_signature": utility_signature(evaluation.spec),
        "validation_accuracy": round(float(evaluation.metrics_validation["accuracy"]), 4),
        "validation_cross_entropy": round(float(evaluation.metrics_validation["cross_entropy"]), 4),
        "validation_auc_macro_ovr": round(float(evaluation.metrics_validation.get("auc_macro_ovr") or 0.0), 4),
        "baseline_accuracy_gap": round(
            float(evaluation.metrics_validation["accuracy"] - baseline_eval.metrics_validation["accuracy"]), 4
        ),
        "baseline_ce_gap": round(
            float(evaluation.metrics_validation["cross_entropy"] - baseline_eval.metrics_validation["cross_entropy"]), 4
        ),
        "targeted_flow_recall": public_flow,
        "failure_mode_labels": labels,
        "failure_diagnosis": {
            "likely_membership_issue": bool(diagnosis.get("likely_membership_issue", False)),
            "likely_utility_axis_issue": bool(diagnosis.get("likely_utility_axis_issue", False)),
            "n_overconcentrated_classes": int(diagnosis.get("n_overconcentrated_classes", 0)),
            "n_redundant_axes": int(diagnosis.get("n_redundant_axes", 0)),
        },
        "judge_summary": {
            "primary_lever": current_best.judgment.get("primary_lever", ""),
            "secondary_lever": current_best.judgment.get("secondary_lever", ""),
            "unresolved_failure_modes": current_best.judgment.get("unresolved_failure_modes", []),
            "risk_flags": current_best.judgment.get("risk_flags", []),
        },
    }


def compact_pool_elem(elem) -> dict[str, Any]:
    evaluation = elem.evaluation
    diagnosis = diagnose_failure_structure(evaluation)
    labels = failure_mode_labels(evaluation.spec, evaluation.confusion)
    public_flow = public_targeted_flow_recall(evaluation.targeted_flow_recall)
    return {
        "proposal_id": evaluation.proposal_id,
        "mode": elem.mode,
        "num_classes": evaluation.spec.num_classes,
        "membership_vars": list(evaluation.spec.membership_vars),
        "utility_signature": utility_signature(evaluation.spec),
        "validation_accuracy": round(float(evaluation.metrics_validation["accuracy"]), 4),
        "validation_cross_entropy": round(float(evaluation.metrics_validation["cross_entropy"]), 4),
        "targeted_flow_recall": public_flow,
        "failure_mode_labels": labels,
        "failure_diagnosis": {
            "n_overconcentrated_classes": int(diagnosis.get("n_overconcentrated_classes", 0)),
            "n_redundant_axes": int(diagnosis.get("n_redundant_axes", 0)),
        },
        "judge_primary_lever": elem.judgment.get("primary_lever", ""),
    }


def utility_signature(spec) -> list[str]:
    rows: list[str] = []
    for term in spec.utility_terms:
        alt = term.alternative or "GENERIC"
        scope = "all" if term.target_class is None else f"class{int(term.target_class)}"
        rows.append(f"{alt}:{term.variable}@{scope}")
    return rows[:12]


def _norm(text: str) -> str:
    return text.strip().lower().replace(" ", "_").replace("->", "_to_")


def lever_to_family(value: str) -> str:
    text = _norm(value)
    if "class" in text or "resolution" in text:
        return "class_resolution"
    if "membership" in text:
        return "membership_axis"
    if "utility" in text or "term" in text or "interaction" in text:
        return "utility_axis"
    return "utility_axis"


def choose_failure_mode(current_best, baseline_eval) -> str:
    flow = current_best.evaluation.targeted_flow_recall
    base_flow = baseline_eval.targeted_flow_recall
    diagnosis = diagnose_failure_structure(current_best.evaluation)
    if diagnosis.get("n_overconcentrated_classes", 0) > 0:
        return "dominant_sink_choice"
    primary = float(flow.get("primary_confusion_share", flow["TRAIN_to_SM"]))
    base_primary = float(base_flow.get("primary_confusion_share", base_flow["TRAIN_to_SM"]))
    secondary = float(flow.get("secondary_confusion_share", flow["CAR_to_SM"]))
    base_secondary = float(base_flow.get("secondary_confusion_share", base_flow["CAR_to_SM"]))
    if primary > max(0.58, base_primary - 0.05):
        return "primary_confusion"
    if secondary > max(0.60, base_secondary - 0.03):
        return "secondary_confusion"
    return "global_fit_gap"


def choose_target_scope(current_best, primary_action_family: str) -> str:
    if primary_action_family != "utility_axis":
        return "none"
    diagnosis = diagnose_failure_structure(current_best.evaluation)
    targeted_terms = [term for term in current_best.evaluation.spec.utility_terms if term.target_class is not None]
    if targeted_terms or diagnosis.get("n_overconcentrated_classes", 0) > 0:
        return "class_targeted"
    return "subgroup_targeted"


def preferred_target_class(current_best) -> int | None:
    diagnosis = diagnose_failure_structure(current_best.evaluation)
    if diagnosis.get("n_overconcentrated_classes", 0) > 0:
        for row in current_best.evaluation.bad_classes:
            notes = row.get("notes", [])
            if any(str(note).startswith("overconcentrated_on_") for note in notes):
                class_name = str(row.get("class", ""))
                match = re.search(r"class_(\d+)", class_name)
                if match:
                    return int(match.group(1))
    targeted_terms = [term for term in current_best.evaluation.spec.utility_terms if term.target_class is not None]
    if targeted_terms:
        return int(targeted_terms[0].target_class)
    return None


def extract_preferred_variables(*, judgment: dict[str, Any], memory_bank: dict[str, Any], allowed_utility_variables: list[str]) -> list[str]:
    text_blobs: list[str] = []
    for key in ("suggested_actions", "top_insights", "do_not_repeat"):
        value = judgment.get(key, [])
        if isinstance(value, list):
            text_blobs.extend(str(item) for item in value)
        elif value:
            text_blobs.append(str(value))
    for item in memory_bank.get("useful_patterns", []):
        text_blobs.append(str(item.get("pattern", "")))
    hits: list[str] = []
    joined = " ".join(text_blobs)
    for variable in allowed_utility_variables:
        token = variable.lower()
        if token in joined.lower():
            hits.append(variable)
    if not hits:
        lever_text = " ".join(str(x) for x in judgment.get("suggested_actions", []))
        if "purpose" in lever_text.lower() and "__GENERIC_TT_X_PURPOSE_1__" in allowed_utility_variables:
            hits.append("__GENERIC_TT_X_PURPOSE_1__")
        if "income" in lever_text.lower() and "__GENERIC_CO_X_INCOME_LOW__" in allowed_utility_variables:
            hits.append("__GENERIC_CO_X_INCOME_LOW__")
    return hits[:3]


def recent_stagnation(round_memory: list[dict[str, Any]]) -> bool:
    recent = round_memory[-2:]
    if len(recent) < 2:
        return False
    return all(str(item.get("outcome_type", "")) in {"no_new_best", "weak_gain"} for item in recent)


def rule_action_request(
    *,
    current_best,
    baseline_eval,
    pool: list[Any],
    memory_bank: dict[str, Any],
    round_memory: list[dict[str, Any]],
    allowed_utility_variables: list[str],
) -> dict[str, Any]:
    judgment = current_best.judgment or {}
    diagnosis = diagnose_failure_structure(current_best.evaluation)
    primary = lever_to_family(str(judgment.get("primary_lever", "")))
    secondary = lever_to_family(str(judgment.get("secondary_lever", "")))
    if primary == secondary:
        secondary = "none"
    if diagnosis.get("n_overconcentrated_classes", 0) > 0:
        primary = "class_resolution"
        if secondary == "none":
            secondary = "utility_axis"
    mode = "refine"
    if (
        current_best.evaluation.metrics_validation["accuracy"] + 1e-9
        < baseline_eval.metrics_validation["accuracy"]
        or recent_stagnation(round_memory)
    ):
        mode = "jump"
    target_failure_mode = choose_failure_mode(current_best, baseline_eval)
    target_scope = choose_target_scope(current_best, primary)
    preferred_class = preferred_target_class(current_best)
    preferred_variables = extract_preferred_variables(
        judgment=judgment,
        memory_bank=memory_bank,
        allowed_utility_variables=allowed_utility_variables,
    )
    forbidden_moves = list(judgment.get("do_not_repeat", []))[:4]
    if recent_stagnation(round_memory):
        forbidden_moves.append("repeat_recent_stalled_direction")
    return {
        "mode": mode,
        "primary_action_family": primary if primary in ACTION_FAMILIES else "utility_axis",
        "target_failure_mode": target_failure_mode,
        "target_scope": target_scope,
        "preferred_target_class": preferred_class,
        "preferred_variables": preferred_variables,
        "forbidden_moves": forbidden_moves[:4],
        "confidence": 0.55 if mode == "jump" else 0.7,
    }


def parse_action_request(raw: str | dict[str, Any]) -> dict[str, Any] | None:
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
    return {
        "mode": str(obj.get("mode", "")).strip(),
        "primary_action_family": str(obj.get("primary_action_family", "")).strip(),
        "target_failure_mode": str(obj.get("target_failure_mode", "")).strip(),
        "target_scope": str(obj.get("target_scope", "")).strip() or "none",
        "preferred_target_class": obj.get("preferred_target_class"),
        "preferred_variables": [str(item) for item in obj.get("preferred_variables", []) if str(item).strip()],
        "forbidden_moves": [str(item) for item in obj.get("forbidden_moves", []) if str(item).strip()][:4],
        "confidence": obj.get("confidence", 0.0),
    }


def validate_action_request(
    response: dict[str, Any] | None,
    *,
    num_classes: int,
    allowed_membership_vars: list[str],
    allowed_utility_variables: list[str],
) -> tuple[bool, str]:
    if response is None:
        return False, "parse_failed"
    if response["mode"] not in MODES:
        return False, "invalid_mode"
    if response["primary_action_family"] not in ACTION_FAMILIES - {"none"}:
        return False, "invalid_primary_action_family"
    if response["target_failure_mode"] not in TARGET_FAILURE_MODES:
        return False, "invalid_target_failure_mode"
    if response["target_scope"] not in TARGET_SCOPES:
        return False, "invalid_target_scope"
    target_class = response.get("preferred_target_class")
    if target_class is not None:
        try:
            target_class = int(target_class)
        except Exception:
            return False, "invalid_preferred_target_class"
        if target_class < 0 or target_class >= num_classes:
            return False, "invalid_preferred_target_class"
        response["preferred_target_class"] = target_class
    for variable in response["preferred_variables"]:
        if variable not in allowed_utility_variables and variable not in allowed_membership_vars:
            return False, "invalid_preferred_variable"
    try:
        confidence = float(response.get("confidence", 0.0))
    except Exception:
        return False, "invalid_confidence"
    if confidence < 0.0 or confidence > 1.0:
        return False, "invalid_confidence"
    response["confidence"] = confidence
    return True, "ok"


def apply_rule_guardrails(response: dict[str, Any], rules_fallback: dict[str, Any]) -> dict[str, Any]:
    out = dict(response)
    if rules_fallback["mode"] == "jump" and response["mode"] == "refine":
        out["mode"] = "jump"
        out["forbidden_moves"] = [*out.get("forbidden_moves", []), "override_refine_under_stagnation"][:4]
    if "repeat_recent_stalled_direction" in rules_fallback.get("forbidden_moves", []):
        out["forbidden_moves"] = [*out.get("forbidden_moves", []), "repeat_recent_stalled_direction"][:4]
    if rules_fallback["primary_action_family"] == "class_resolution" and response["primary_action_family"] == "membership_axis":
        out["primary_action_family"] = "class_resolution"
    return out
