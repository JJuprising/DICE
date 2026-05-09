from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import ChoiceDataset
from .estimator import FitResult


@dataclass(slots=True)
class ErrorPattern:
    evidence_id: str
    alternative: str
    variable: str
    condition: str
    direction: str
    mean_residual: float
    actual_share: float
    predicted_share: float
    n: int
    description: str


def top_residual_patterns(data: ChoiceDataset, fit: FitResult, max_patterns: int = 8) -> list[ErrorPattern]:
    rows = data.val_idx
    y = data.y[rows]
    candidates = ["LUGGAGE", "GA", "INCOME", "AGE", "MALE", "PURPOSE", "WHO", "FIRST"]
    patterns: list[ErrorPattern] = []
    seen: set[tuple[str, str, str, str]] = set()
    for alt_idx, alt in enumerate(data.spec.alternatives):
        observed = (y == alt_idx).astype(float)
        residual = observed - fit.probabilities[rows, alt_idx]
        for var in candidates:
            if var not in data.frame.columns:
                continue
            values = data.frame.iloc[rows][var].to_numpy()
            masks = _candidate_masks(values)
            for label, mask in masks:
                if int(mask.sum()) < 30:
                    continue
                mean_resid = float(np.mean(residual[mask]))
                if abs(mean_resid) < 1e-6:
                    continue
                direction = "under_predicted" if mean_resid > 0 else "over_predicted"
                key = (alt, var, label, direction)
                if key in seen:
                    continue
                seen.add(key)
                actual_share = float(np.mean(observed[mask]))
                predicted_share = float(np.mean(fit.probabilities[rows, alt_idx][mask]))
                condition = describe_condition(var, label)
                action = "under-predicted" if mean_resid > 0 else "over-predicted"
                patterns.append(
                    ErrorPattern(
                        evidence_id="",
                        alternative=alt,
                        variable=var,
                        condition=condition,
                        direction=direction,
                        mean_residual=mean_resid,
                        actual_share=actual_share,
                        predicted_share=predicted_share,
                        n=int(mask.sum()),
                        description=f"{alt} is {action} for {condition}.",
                    )
                )
    patterns.sort(key=lambda item: abs(item.mean_residual) * np.sqrt(item.n), reverse=True)
    for idx, pattern in enumerate(patterns[:max_patterns], start=1):
        pattern.evidence_id = f"error_{idx:03d}"
    return patterns[:max_patterns]


def _candidate_masks(values: np.ndarray) -> list[tuple[str, np.ndarray]]:
    clean = values[~np.isnan(values)] if np.issubdtype(values.dtype, np.number) else values
    unique = np.unique(clean)
    masks: list[tuple[str, np.ndarray]] = []
    if len(unique) <= 6:
        for value in unique:
            masks.append((f"= {value:g}" if isinstance(value, (int, float, np.number)) else f"= {value}", values == value))
    elif np.issubdtype(values.dtype, np.number):
        q75 = np.nanquantile(values, 0.75)
        q25 = np.nanquantile(values, 0.25)
        masks.append((f">= {q75:g}", values >= q75))
        masks.append((f"<= {q25:g}", values <= q25))
    return masks


SWISSMETRO_VALUE_LABELS = {
    "AGE": {
        1: "age under 24",
        2: "age 24-39",
        3: "age 39-54",
        4: "age 54-65",
        5: "age over 65",
    },
    "INCOME": {
        0: "income unknown",
        1: "income under 50",
        2: "income 50-100",
        3: "income over 100",
        4: "income unknown/high missing code",
    },
    "LUGGAGE": {0: "without luggage", 1: "with one luggage item", 2: "with multiple luggage items"},
    "GA": {0: "without GA travelcard", 1: "with GA travelcard"},
    "MALE": {0: "female travelers", 1: "male travelers"},
    "FIRST": {0: "not first class", 1: "first class"},
    "PURPOSE": {
        1: "commute/business-purpose code 1",
        2: "purpose code 2",
        3: "purpose code 3",
        4: "purpose code 4",
        5: "purpose code 5",
        6: "purpose code 6",
        7: "purpose code 7",
        8: "purpose code 8",
        9: "purpose code 9",
    },
    "WHO": {
        1: "travelling alone or payer code 1",
        2: "travelling/payer code 2",
        3: "travelling/payer code 3",
    },
}


def describe_condition(variable: str, label: str) -> str:
    if label.startswith("= "):
        raw = label[2:].strip()
        try:
            value = int(float(raw))
        except ValueError:
            value = raw
        value_label = SWISSMETRO_VALUE_LABELS.get(variable, {}).get(value)
        if value_label:
            return f"{variable}={raw} ({value_label})"
    return f"{variable} {label}"


def diagnostics_payload(patterns: list[ErrorPattern]) -> list[dict]:
    return [
        {
            "evidence_id": item.evidence_id,
            "alternative": item.alternative,
            "variable": item.variable,
            "condition": item.condition,
            "direction": item.direction,
            "mean_residual": round(item.mean_residual, 6),
            "actual_share": round(item.actual_share, 6),
            "predicted_share": round(item.predicted_share, 6),
            "n": item.n,
            "description": item.description,
        }
        for item in patterns
    ]
