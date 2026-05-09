from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import ChoiceDataset, write_json
from .estimator import FitResult, unpack


def write_fit_artifacts(output_dir: str | Path, data: ChoiceDataset, fit: FitResult) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_parameters(output_dir / "parameters.csv", fit)
    summary = class_summary(data, fit)
    write_json(output_dir / "class_summary.json", summary)
    write_report(output_dir / "model_report.md", fit, summary)


def write_parameters(path: str | Path, fit: FitResult) -> None:
    asc, beta, mem = unpack(fit.params, fit.spec)
    rows = []
    for klass in range(fit.spec.num_classes):
        for alt_idx, alt in enumerate(fit.spec.alternatives):
            rows.append({"block": "utility", "class": klass, "term": f"ASC_{alt}", "value": asc[klass, alt_idx]})
        for term_idx, term in enumerate(fit.spec.utility_terms):
            alt = term.alternative or "GENERIC"
            rows.append(
                {
                    "block": "utility",
                    "class": klass,
                    "term": term.name,
                    "alternative": alt,
                    "variable": term.variable,
                    "value": beta[klass, term_idx],
                }
            )
    for klass in range(1, fit.spec.num_classes):
        offset = klass - 1
        rows.append({"block": "membership", "class": klass, "term": "intercept", "value": mem[offset, 0]})
        for var_idx, var in enumerate(fit.spec.membership_vars, start=1):
            rows.append({"block": "membership", "class": klass, "term": var, "variable": var, "value": mem[offset, var_idx]})
    pd.DataFrame(rows).to_csv(path, index=False)


def class_summary(data: ChoiceDataset, fit: FitResult) -> dict:
    asc, beta, _ = unpack(fit.params, fit.spec)
    class_sizes = fit.posterior.mean(axis=0)
    hard_class = np.argmax(fit.posterior, axis=1)
    choice_shares = {}
    for klass in range(fit.spec.num_classes):
        weights = fit.posterior[:, klass]
        denom = float(weights.sum())
        shares = {}
        for alt_idx, alt in enumerate(fit.spec.alternatives):
            shares[alt] = float(np.sum(weights * (data.y == alt_idx)) / max(denom, 1e-12))
        choice_shares[f"class_{klass}"] = shares
    sensitivity = {}
    for klass in range(fit.spec.num_classes):
        values = {}
        for term_idx, term in enumerate(fit.spec.utility_terms):
            values[term.name] = float(beta[klass, term_idx])
        sensitivity[f"class_{klass}"] = values
    return {
        "class_sizes_soft": {f"class_{idx}": float(value) for idx, value in enumerate(class_sizes)},
        "class_sizes_hard": {
            f"class_{idx}": int(np.sum(hard_class == idx)) for idx in range(fit.spec.num_classes)
        },
        "choice_shares_by_soft_class": choice_shares,
        "class_specific_coefficients": sensitivity,
        "asc": {
            f"class_{klass}": {
                alt: float(asc[klass, alt_idx]) for alt_idx, alt in enumerate(fit.spec.alternatives)
            }
            for klass in range(fit.spec.num_classes)
        },
    }


def write_report(path: str | Path, fit: FitResult, summary: dict) -> None:
    lines = [
        "# DICE Model Report",
        "",
        f"- LL train: {fit.ll_train:.3f}",
        f"- LL val: {fit.ll_val:.3f}",
        f"- Complexity: {fit.complexity}",
        f"- Adjusted score: {fit.score:.3f}",
        "",
        "## Terms",
    ]
    for term in fit.spec.utility_terms:
        alt = term.alternative or "GENERIC"
        lines.append(f"- {term.name}: {alt} x {term.variable}")
    lines.extend(["", "## Class Sizes"])
    for key, value in summary["class_sizes_soft"].items():
        lines.append(f"- {key}: {value:.3f}")
    lines.extend(["", "## Class Coefficients"])
    for klass, values in summary["class_specific_coefficients"].items():
        compact = ", ".join(f"{name}={coef:.3f}" for name, coef in values.items())
        lines.append(f"- {klass}: {compact}")
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def model_formula_rows(fit: FitResult) -> list[dict]:
    asc, beta, mem = unpack(fit.params, fit.spec)
    rows = []
    for klass in range(fit.spec.num_classes):
        for alt_idx, alt in enumerate(fit.spec.alternatives):
            terms = [f"{asc[klass, alt_idx]:+.6g}"]
            for term_idx, term in enumerate(fit.spec.utility_terms):
                if term.alternative is not None and term.alternative != alt:
                    continue
                coef = beta[klass, term_idx]
                if abs(coef) < 1e-12:
                    continue
                variable = display_variable_for_alt(fit, term.variable, alt)
                terms.append(f"{coef:+.6g}*{variable}")
            rows.append(
                {
                    "block": "utility",
                    "class": klass,
                    "alternative": alt,
                    "formula": f"V_{alt}|class_{klass} = " + " ".join(terms),
                }
            )
    for klass in range(1, fit.spec.num_classes):
        offset = klass - 1
        terms = [f"{mem[offset, 0]:+.6g}"]
        for var_idx, var in enumerate(fit.spec.membership_vars, start=1):
            coef = mem[offset, var_idx]
            if abs(coef) < 1e-12:
                continue
            terms.append(f"{coef:+.6g}*{var}")
        rows.append(
            {
                "block": "membership",
                "class": klass,
                "alternative": "",
                "formula": f"g_class_{klass} = " + " ".join(terms),
            }
        )
    rows.append(
        {
            "block": "membership",
            "class": 0,
            "alternative": "",
            "formula": "g_class_0 = 0  # reference class",
        }
    )
    return rows


def display_variable_for_alt(fit: FitResult, variable: str, alt: str) -> str:
    generic_map = fit.spec.notes.get("generic_map", {}) if fit.spec.notes else {}
    if variable in generic_map:
        return generic_map[variable].get(alt, f"{variable}[{alt}]")
    return variable


def write_model_formulas(path: str | Path, fit: FitResult) -> None:
    rows = model_formula_rows(fit)
    lines = ["# Final Model Formulas", ""]
    for row in rows:
        if row["block"] == "utility":
            lines.append(f"- `{row['formula']}`")
    lines.extend(["", "## Membership"])
    for row in rows:
        if row["block"] == "membership":
            lines.append(f"- `{row['formula']}`")
    Path(path).write_text("\n".join(lines), encoding="utf-8")
