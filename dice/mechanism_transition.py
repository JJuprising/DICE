from __future__ import annotations

from typing import Any

import numpy as np

from .data import ChoiceDataset


SLICE_DEFINITIONS_BY_DATASET: dict[str, list[tuple[str, str]]] = {
    "swissmetro": [
        ("GA_eq_1", "GA == 1"),
        ("LUGGAGE_gt_0", "LUGGAGE > 0"),
        ("INCOME_high", "INCOME >= 3"),
        ("PURPOSE_1", "PURPOSE == 1"),
        ("PURPOSE_3", "PURPOSE == 3"),
    ],
    "vaccine": [
        ("trust_science_high", "trust_science >= 4"),
        ("vaccine_safe_high", "vaccine_safe_to_me >= 4"),
        ("family_exposure_yes", "have_covid_sick_family_member >= 0.5"),
        ("older_adults", "age >= 50"),
        ("healthcare_worker", "healthcare_worker >= 0.5"),
    ],
}


PROFILE_VARIABLES_BY_DATASET: dict[str, list[str]] = {
    "swissmetro": ["AGE", "INCOME", "GA", "LUGGAGE", "PURPOSE"],
    "vaccine": [
        "age",
        "gender",
        "have_university_degree",
        "income_below_median",
        "income_unknown",
        "trust_science",
        "vaccine_safe_to_me",
        "covid_threat",
    ],
}


def analyze_mechanism_transition(
    reference_eval: Any,
    candidate_eval: Any,
    data: ChoiceDataset,
    *,
    split: str = "validation",
) -> dict[str, Any]:
    idx = _resolve_split_idx(data, split)
    structure = _structure_delta(reference_eval.spec, candidate_eval.spec)
    transition = _class_transition_summary(reference_eval, candidate_eval, idx)
    profiles = _class_profile_delta(reference_eval, candidate_eval, data, idx)
    slice_delta = _flow_slice_delta(reference_eval, candidate_eval, data, idx)
    pressure_delta = _mechanism_pressure_delta(reference_eval, candidate_eval)
    attribution = _attribution_hints(structure, pressure_delta, slice_delta)
    return {
        "split": split,
        "structure_delta": structure,
        "class_transition_summary": transition,
        "class_profile_delta": profiles,
        "flow_slice_delta": slice_delta,
        "mechanism_pressure_delta": pressure_delta,
        "attribution_hints": attribution,
    }


def mechanism_prompt_digest(transition: dict[str, Any]) -> dict[str, Any]:
    pressure = transition.get("mechanism_pressure_delta", {})
    slices = transition.get("flow_slice_delta", [])
    return {
        "structure_delta": transition.get("structure_delta", {}),
        "pressure_delta": pressure,
        "top_slice_deltas": slices[:3],
        "attribution_hints": transition.get("attribution_hints", [])[:3],
    }


def _resolve_split_idx(data: ChoiceDataset, split: str) -> np.ndarray:
    if split == "validation":
        return data.val_idx
    if split == "diagnostic" and data.diag_idx is not None:
        return data.diag_idx
    if split == "test" and data.test_idx is not None:
        return data.test_idx
    return data.val_idx


def _structure_delta(reference_spec: Any, candidate_spec: Any) -> dict[str, Any]:
    ref_membership = list(reference_spec.membership_vars)
    cand_membership = list(candidate_spec.membership_vars)
    ref_terms = _term_keys(reference_spec)
    cand_terms = _term_keys(candidate_spec)
    return {
        "num_classes": {
            "old": int(reference_spec.num_classes),
            "new": int(candidate_spec.num_classes),
            "delta": int(candidate_spec.num_classes - reference_spec.num_classes),
        },
        "membership_vars_added": [item for item in cand_membership if item not in ref_membership],
        "membership_vars_removed": [item for item in ref_membership if item not in cand_membership],
        "membership_vars_retained": [item for item in cand_membership if item in ref_membership],
        "utility_terms_added": [item for item in cand_terms if item not in ref_terms][:6],
        "utility_terms_removed": [item for item in ref_terms if item not in cand_terms][:6],
    }


def _term_keys(spec: Any) -> list[str]:
    keys: list[str] = []
    for term in spec.utility_terms:
        alt = term.alternative or "GENERIC"
        if term.target_class is None:
            scope = "all_classes"
        else:
            scope = f"class_{int(term.target_class)}"
        keys.append(f"{alt}:{term.variable}:{scope}")
    return keys


def _class_transition_summary(reference_eval: Any, candidate_eval: Any, idx: np.ndarray) -> list[dict[str, Any]]:
    ref_post = reference_eval.fit.posterior[idx]
    cand_post = candidate_eval.fit.posterior[idx]
    ref_hard = ref_post.argmax(axis=1)
    rows: list[dict[str, Any]] = []
    for ref_class in range(reference_eval.spec.num_classes):
        mask = ref_hard == ref_class
        if int(mask.sum()) == 0:
            continue
        mean_new = cand_post[mask].mean(axis=0)
        order = np.argsort(-mean_new)
        transitions = [
            {"new_class": f"class_{int(new_class)}", "share": round(float(mean_new[new_class]), 4)}
            for new_class in order[: min(3, len(order))]
        ]
        rows.append(
            {
                "reference_class": f"class_{ref_class}",
                "n_rows": int(mask.sum()),
                "top_new_class": transitions[0]["new_class"],
                "top_new_share": transitions[0]["share"],
                "candidate_class_mix": transitions,
            }
        )
    return rows


def _class_profile_delta(reference_eval: Any, candidate_eval: Any, data: ChoiceDataset, idx: np.ndarray) -> dict[str, Any]:
    frame = data.frame.iloc[idx]
    dataset_name = str(getattr(reference_eval.spec, "dataset", "swissmetro") or "swissmetro").lower()
    variables = [var for var in PROFILE_VARIABLES_BY_DATASET.get(dataset_name, []) if var in frame.columns]
    return {
        "reference_profiles": _profile_rows(reference_eval, frame, idx, variables),
        "candidate_profiles": _profile_rows(candidate_eval, frame, idx, variables),
    }


def _profile_rows(evaluation: Any, frame, idx: np.ndarray, variables: list[str]) -> list[dict[str, Any]]:
    posterior = evaluation.fit.posterior[idx]
    rows: list[dict[str, Any]] = []
    dominant_map = {row["class"]: row for row in evaluation.bad_classes}
    for klass in range(evaluation.spec.num_classes):
        weights = posterior[:, klass]
        weight_sum = float(weights.sum())
        if weight_sum <= 1e-12:
            continue
        variable_summary = {
            var: round(float(np.average(frame[var].to_numpy(dtype=float), weights=weights)), 4)
            for var in variables
        }
        class_name = f"class_{klass}"
        bad_row = dominant_map.get(class_name, {})
        rows.append(
            {
                "class": class_name,
                "posterior_share": round(float(weight_sum / max(len(frame), 1)), 4),
                "dominant_alternative": str(bad_row.get("dominant_alternative", "")),
                "dominant_share": round(float(bad_row.get("dominant_share", 0.0)), 4),
                "covariate_means": variable_summary,
            }
        )
    return rows


def _flow_slice_delta(reference_eval: Any, candidate_eval: Any, data: ChoiceDataset, idx: np.ndarray) -> list[dict[str, Any]]:
    frame = data.frame.iloc[idx]
    y = data.y[idx]
    ref_probs = reference_eval.fit.probabilities[idx]
    cand_probs = candidate_eval.fit.probabilities[idx]
    dataset_name = str(getattr(reference_eval.spec, "dataset", "swissmetro") or "swissmetro").lower()
    slice_definitions = SLICE_DEFINITIONS_BY_DATASET.get(dataset_name, [])
    rows: list[dict[str, Any]] = []
    for label, rule in slice_definitions:
        mask = _slice_mask(frame, rule)
        n_rows = int(mask.sum())
        if n_rows < 25:
            continue
        ref_stats = _slice_flow_stats(y[mask], ref_probs[mask])
        cand_stats = _slice_flow_stats(y[mask], cand_probs[mask])
        improvement_score = (
            (ref_stats["TRAIN_to_SM"] - cand_stats["TRAIN_to_SM"])
            + (ref_stats["CAR_to_SM"] - cand_stats["CAR_to_SM"])
            + (cand_stats["TRAIN_recall"] - ref_stats["TRAIN_recall"])
            + (cand_stats["CAR_recall"] - ref_stats["CAR_recall"])
        )
        rows.append(
            {
                "slice": label,
                "rule": rule,
                "n_rows": n_rows,
                "train_to_sm_old": round(ref_stats["TRAIN_to_SM"], 4),
                "train_to_sm_new": round(cand_stats["TRAIN_to_SM"], 4),
                "car_to_sm_old": round(ref_stats["CAR_to_SM"], 4),
                "car_to_sm_new": round(cand_stats["CAR_to_SM"], 4),
                "train_recall_old": round(ref_stats["TRAIN_recall"], 4),
                "train_recall_new": round(cand_stats["TRAIN_recall"], 4),
                "car_recall_old": round(ref_stats["CAR_recall"], 4),
                "car_recall_new": round(cand_stats["CAR_recall"], 4),
                "improvement_score": round(float(improvement_score), 4),
            }
        )
    rows.sort(key=lambda item: abs(item["improvement_score"]), reverse=True)
    return rows[:4]


def _slice_mask(frame, rule: str) -> np.ndarray:
    if "GA" in frame.columns and rule == "GA == 1":
        return frame["GA"].to_numpy(dtype=float) >= 0.5
    if "LUGGAGE" in frame.columns and rule == "LUGGAGE > 0":
        return frame["LUGGAGE"].to_numpy(dtype=float) > 0.0
    if "INCOME" in frame.columns and rule == "INCOME >= 3":
        return frame["INCOME"].to_numpy(dtype=float) >= 3.0
    if "PURPOSE" in frame.columns and rule == "PURPOSE == 1":
        return frame["PURPOSE"].to_numpy(dtype=float) == 1.0
    if "PURPOSE" in frame.columns and rule == "PURPOSE == 3":
        return frame["PURPOSE"].to_numpy(dtype=float) == 3.0
    if "trust_science" in frame.columns and rule == "trust_science >= 4":
        return frame["trust_science"].to_numpy(dtype=float) >= 4.0
    if "vaccine_safe_to_me" in frame.columns and rule == "vaccine_safe_to_me >= 4":
        return frame["vaccine_safe_to_me"].to_numpy(dtype=float) >= 4.0
    if "have_covid_sick_family_member" in frame.columns and rule == "have_covid_sick_family_member >= 0.5":
        return frame["have_covid_sick_family_member"].to_numpy(dtype=float) >= 0.5
    if "age" in frame.columns and rule == "age >= 50":
        return frame["age"].to_numpy(dtype=float) >= 50.0
    if "healthcare_worker" in frame.columns and rule == "healthcare_worker >= 0.5":
        return frame["healthcare_worker"].to_numpy(dtype=float) >= 0.5
    return np.zeros(len(frame), dtype=bool)


def _slice_flow_stats(y_true: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    pred = probabilities.argmax(axis=1)
    return {
        "TRAIN_to_SM": _row_share(y_true, pred, 0, 1),
        "CAR_to_SM": _row_share(y_true, pred, 2, 1),
        "TRAIN_recall": _row_share(y_true, pred, 0, 0),
        "CAR_recall": _row_share(y_true, pred, 2, 2),
    }


def _row_share(y_true: np.ndarray, y_pred: np.ndarray, true_label: int, pred_label: int) -> float:
    mask = y_true == true_label
    denom = int(mask.sum())
    if denom == 0:
        return 0.0
    return float(np.mean(y_pred[mask] == pred_label))


def _mechanism_pressure_delta(reference_eval: Any, candidate_eval: Any) -> dict[str, Any]:
    ref_pressure = _pressure_scores(reference_eval)
    cand_pressure = _pressure_scores(candidate_eval)
    delta = {
        key: round(float(ref_pressure[key] - cand_pressure[key]), 4)
        for key in ref_pressure
    }
    return {
        "old": ref_pressure,
        "new": cand_pressure,
        "delta_old_minus_new": delta,
    }


def _pressure_scores(evaluation: Any) -> dict[str, float]:
    flow = evaluation.targeted_flow_recall
    n_over = sum(
        1
        for row in evaluation.bad_classes
        if any("overconcentrated_on_" in str(note) for note in row.get("notes", []))
    )
    n_redund = sum(
        1
        for row in evaluation.bad_classes
        if any("redundant_axis_" in str(note) for note in row.get("notes", []))
    )
    train_to_sm = float(flow.get("TRAIN_to_SM", 0.0))
    car_to_sm = float(flow.get("CAR_to_SM", 0.0))
    train_recall = float(flow.get("TRAIN_recall", 0.0))
    car_recall = float(flow.get("CAR_recall", 0.0))
    return {
        "membership_axis_pressure": round(min(1.0, 0.4 * abs(train_to_sm - car_to_sm) + 0.2 * n_over + 0.15 * n_redund), 4),
        "utility_axis_pressure": round(min(1.0, 0.5 * ((1.0 - train_recall) + (1.0 - car_recall))), 4),
        "class_resolution_pressure": round(min(1.0, 0.5 * max(train_to_sm, car_to_sm) + 0.2 * n_over + 0.15 * n_redund), 4),
        "sm_sink_pressure": round(max(train_to_sm, car_to_sm), 4),
        "train_source_pressure": round(train_to_sm, 4),
        "car_source_pressure": round(car_to_sm, 4),
    }


def _attribution_hints(
    structure_delta: dict[str, Any],
    pressure_delta: dict[str, Any],
    slice_delta: list[dict[str, Any]],
) -> list[str]:
    hints: list[str] = []
    pressure = pressure_delta.get("delta_old_minus_new", {})
    if structure_delta["num_classes"]["delta"] > 0 and pressure.get("class_resolution_pressure", 0.0) > 0.05:
        hints.append("Added class resolution appears to reduce class-resolution pressure.")
    if structure_delta["membership_vars_added"] or structure_delta["membership_vars_removed"]:
        if pressure.get("membership_axis_pressure", 0.0) > 0.03:
            hints.append("Membership-axis changes are associated with lower membership pressure.")
    if structure_delta["utility_terms_added"] and pressure.get("car_source_pressure", 0.0) > 0.03:
        hints.append("Added utility terms may be helping source recovery away from the dominant sink choice.")
    improved_slices = [row["slice"] for row in slice_delta if row["improvement_score"] > 0.05]
    if improved_slices:
        hints.append("Largest subgroup improvements appear on: " + ", ".join(improved_slices[:3]))
    if not hints:
        hints.append("No single mechanism shift dominates; changes look incremental.")
    return hints[:4]
