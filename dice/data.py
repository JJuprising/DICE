from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .spec import ModelSpec


@dataclass(slots=True)
class ChoiceDataset:
    frame: pd.DataFrame
    spec: ModelSpec
    y: np.ndarray
    availability: np.ndarray
    term_arrays: list[np.ndarray]
    membership: np.ndarray
    train_idx: np.ndarray
    val_idx: np.ndarray
    diag_idx: np.ndarray | None = None
    test_idx: np.ndarray | None = None
    id_values: np.ndarray | None = None


def load_swissmetro(
    data_dir: str | Path,
    spec: ModelSpec,
    val_size: float,
    seed: int,
    history_window: int | None = None,
) -> ChoiceDataset:
    path = Path(data_dir) / "swissmetro" / "swissmetro_processed.csv"
    df = pd.read_csv(path)
    df = add_swissmetro_repair_columns(df, spec, history_window=history_window)
    df = df[df[spec.choice_col].isin([1, 2, 3])].copy()
    df[spec.choice_col] = df[spec.choice_col].astype(int) - 1
    df = df.reset_index(drop=True)
    y = df[spec.choice_col].to_numpy(dtype=np.int64)
    availability = np.column_stack(
        [df[spec.availability_cols[alt]].to_numpy(dtype=float) for alt in spec.alternatives]
    )
    train_idx, val_idx = split_rows_by_id(df, spec.id_col, val_size, seed)
    term_arrays = standardize_term_arrays([build_term_array(df, spec, term) for term in spec.utility_terms], train_idx)
    membership = standardize_by_train(df[spec.membership_vars].astype(float).to_numpy(), train_idx)
    id_values = df[spec.id_col].to_numpy() if spec.id_col and spec.id_col in df.columns else None
    return ChoiceDataset(df, spec, y, availability, term_arrays, membership, train_idx, val_idx, id_values=id_values)


def load_swissmetro_repair_mvp(
    data_dir: str | Path,
    spec: ModelSpec,
    seed: int,
    history_window: int | None = None,
    fit_size: float = 0.60,
    diagnostic_size: float = 0.15,
    validation_size: float = 0.15,
    test_size: float = 0.10,
) -> ChoiceDataset:
    _validate_split_sizes(fit_size, diagnostic_size, validation_size, test_size)
    path = Path(data_dir) / "swissmetro" / "swissmetro_processed.csv"
    df = pd.read_csv(path)
    df = add_swissmetro_repair_columns(df, spec, history_window=history_window)
    df = df[df[spec.choice_col].isin([1, 2, 3])].copy()
    df[spec.choice_col] = df[spec.choice_col].astype(int) - 1
    df = df.reset_index(drop=True)
    y = df[spec.choice_col].to_numpy(dtype=np.int64)
    availability = np.column_stack(
        [df[spec.availability_cols[alt]].to_numpy(dtype=float) for alt in spec.alternatives]
    )
    train_idx, diag_idx, val_idx, test_idx = split_four_ways_by_id(
        df=df,
        id_col=spec.id_col,
        fit_size=fit_size,
        diagnostic_size=diagnostic_size,
        validation_size=validation_size,
        seed=seed,
    )
    term_arrays = standardize_term_arrays([build_term_array(df, spec, term) for term in spec.utility_terms], train_idx)
    membership = (
        standardize_by_train(df[spec.membership_vars].astype(float).to_numpy(), train_idx)
        if spec.membership_vars
        else np.zeros((len(df), 0))
    )
    id_values = df[spec.id_col].to_numpy() if spec.id_col and spec.id_col in df.columns else None
    return ChoiceDataset(
        df,
        spec,
        y,
        availability,
        term_arrays,
        membership,
        train_idx,
        val_idx,
        diag_idx=diag_idx,
        test_idx=test_idx,
        id_values=id_values,
    )


def load_vaccine_mvp(
    data_dir: str | Path,
    spec: ModelSpec,
    seed: int,
    *,
    selected_ids_path: str | Path | None = None,
    fit_size: float = 0.60,
    diagnostic_size: float = 0.15,
    validation_size: float = 0.15,
    test_size: float = 0.10,
) -> ChoiceDataset:
    _validate_split_sizes(fit_size, diagnostic_size, validation_size, test_size)
    path = Path(data_dir) / "vaccine" / "vaccine_processed_3_1.csv"
    df = pd.read_csv(path)
    if selected_ids_path:
        selected_path = Path(selected_ids_path)
        selected_ids = [int(line.strip()) for line in selected_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        df = df[df["No."].isin(selected_ids)].copy()
    df = add_vaccine_repair_columns(df, spec)
    raw_choices = sorted(int(v) for v in df[spec.choice_col].dropna().unique().tolist())
    if set(raw_choices).issubset({0, 1, 2}):
        df = df[df[spec.choice_col].isin([0, 1, 2])].copy()
        df[spec.choice_col] = df[spec.choice_col].astype(int)
    elif set(raw_choices).issubset({1, 2, 3}):
        df = df[df[spec.choice_col].isin([1, 2, 3])].copy()
        df[spec.choice_col] = df[spec.choice_col].astype(int) - 1
    else:
        raise ValueError(
            f"Unexpected vaccine choice_idx values {raw_choices}. Expected either 0/1/2 or 1/2/3 encoding."
        )
    df = df.reset_index(drop=True)
    y = df[spec.choice_col].to_numpy(dtype=np.int64)
    availability = np.column_stack(
        [df[spec.availability_cols[alt]].to_numpy(dtype=float) for alt in spec.alternatives]
    )
    train_idx, diag_idx, val_idx, test_idx = split_four_ways_stratified_by_choice(
        y=y,
        fit_size=fit_size,
        diagnostic_size=diagnostic_size,
        validation_size=validation_size,
        test_size=test_size,
        seed=seed,
    )
    term_arrays = standardize_term_arrays([build_term_array(df, spec, term) for term in spec.utility_terms], train_idx)
    membership = (
        standardize_by_train(df[spec.membership_vars].astype(float).to_numpy(), train_idx)
        if spec.membership_vars
        else np.zeros((len(df), 0))
    )
    id_values = df[spec.id_col].to_numpy() if spec.id_col and spec.id_col in df.columns else None
    return ChoiceDataset(
        df,
        spec,
        y,
        availability,
        term_arrays,
        membership,
        train_idx,
        val_idx,
        diag_idx=diag_idx,
        test_idx=test_idx,
        id_values=id_values,
    )


def load_drug_mvp(
    data_dir: str | Path,
    spec: ModelSpec,
    seed: int,
    *,
    fit_size: float = 0.60,
    diagnostic_size: float = 0.15,
    validation_size: float = 0.15,
    test_size: float = 0.10,
) -> ChoiceDataset:
    _validate_split_sizes(fit_size, diagnostic_size, validation_size, test_size)
    path = Path(data_dir) / "Drug" / "apollo_drugChoiceData.csv"
    df = pd.read_csv(path)
    df = add_drug_repair_columns(df, spec)
    raw_choices = sorted(int(v) for v in df[spec.choice_col].dropna().unique().tolist())
    if not set(raw_choices).issubset({1, 2, 3, 4}):
        raise ValueError(f"Unexpected drug best values {raw_choices}. Expected 1/2/3/4 encoding.")
    df = df[df[spec.choice_col].isin([1, 2, 3, 4])].copy()
    df[spec.choice_col] = df[spec.choice_col].astype(int) - 1
    df = df.reset_index(drop=True)
    y = df[spec.choice_col].to_numpy(dtype=np.int64)
    availability = np.column_stack(
        [df[spec.availability_cols[alt]].to_numpy(dtype=float) for alt in spec.alternatives]
    )
    train_idx, diag_idx, val_idx, test_idx = split_four_ways_by_id(
        df=df,
        id_col=spec.id_col,
        fit_size=fit_size,
        diagnostic_size=diagnostic_size,
        validation_size=validation_size,
        seed=seed,
    )
    term_arrays = standardize_term_arrays([build_term_array(df, spec, term) for term in spec.utility_terms], train_idx)
    membership = (
        standardize_by_train(df[spec.membership_vars].astype(float).to_numpy(), train_idx)
        if spec.membership_vars
        else np.zeros((len(df), 0))
    )
    id_values = df[spec.id_col].to_numpy() if spec.id_col and spec.id_col in df.columns else None
    return ChoiceDataset(
        df,
        spec,
        y,
        availability,
        term_arrays,
        membership,
        train_idx,
        val_idx,
        diag_idx=diag_idx,
        test_idx=test_idx,
        id_values=id_values,
    )


def build_term_array(df: pd.DataFrame, spec: ModelSpec, term) -> np.ndarray:
    n = len(df)
    j = len(spec.alternatives)
    out = np.zeros((n, j), dtype=float)
    generic_map = spec.notes.get("generic_map", {})
    if term.variable in generic_map:
        for alt_idx, alt in enumerate(spec.alternatives):
            col = generic_map[term.variable].get(alt)
            if col is not None and col in df.columns:
                out[:, alt_idx] = df[col].astype(float).to_numpy()
    elif term.alternative is not None:
        alt_idx = spec.alternatives.index(term.alternative)
        out[:, alt_idx] = df[term.variable].astype(float).to_numpy()
    else:
        values = df[term.variable].astype(float).to_numpy()
        out[:] = values[:, None]
    return out


def rebuild_terms(dataset: ChoiceDataset, spec: ModelSpec) -> ChoiceDataset:
    if spec.membership_vars:
        membership = dataset.frame[spec.membership_vars].astype(float).to_numpy()
        membership = standardize_by_train(membership, dataset.train_idx)
    else:
        membership = np.zeros((len(dataset.frame), 0), dtype=float)
    return ChoiceDataset(
        frame=dataset.frame,
        spec=spec,
        y=dataset.y,
        availability=dataset.availability,
        term_arrays=standardize_term_arrays(
            [build_term_array(dataset.frame, spec, term) for term in spec.utility_terms],
            dataset.train_idx,
        ),
        membership=membership,
        train_idx=dataset.train_idx,
        val_idx=dataset.val_idx,
        diag_idx=dataset.diag_idx,
        test_idx=dataset.test_idx,
        id_values=dataset.id_values,
    )


def standardize_by_train(values: np.ndarray, train_idx: np.ndarray) -> np.ndarray:
    values = values.astype(float)
    if values.size == 0:
        return values
    train_values = values[train_idx]
    mean = np.nanmean(train_values, axis=0, keepdims=True)
    std = np.nanstd(train_values, axis=0, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    return np.nan_to_num((values - mean) / std)


def standardize_term_arrays(term_arrays: list[np.ndarray], train_idx: np.ndarray) -> list[np.ndarray]:
    return [standardize_by_train(arr, train_idx) for arr in term_arrays]


def write_json(path: str | Path, payload: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def add_swissmetro_repair_columns(
    df: pd.DataFrame,
    spec: ModelSpec,
    history_window: int | None = None,
) -> pd.DataFrame:
    df = df.copy()
    df["__I_LUGGAGE_GT0__"] = (df["LUGGAGE"].astype(float) > 0).astype(float)
    income_high = (df["INCOME"].astype(float) >= float(df["INCOME"].astype(float).median())).astype(float)
    df["__I_INCOME_HIGH__"] = income_high
    df["__I_PURPOSE_1__"] = (df["PURPOSE"].astype(float) == 1).astype(float)
    df["__I_PURPOSE_3__"] = (df["PURPOSE"].astype(float) == 3).astype(float)
    df["__GA_X_INCOME_HIGH__"] = df["GA"].astype(float) * df["__I_INCOME_HIGH__"]
    df["__GA_X_PURPOSE_1__"] = df["GA"].astype(float) * df["__I_PURPOSE_1__"]

    if history_window is None or history_window <= 0:
        return df

    ordered = df.sort_values(["ID", "GROUP"]).reset_index()
    history_rows = []
    for _, group in ordered.groupby("ID", sort=False):
        observed: list[int] = []
        for _, row in group.iterrows():
            choice = int(row["CHOICE"])
            window = observed[-history_window:] if history_window else observed
            counts = {1: 0, 2: 0, 3: 0}
            for item in window:
                counts[item] = counts.get(item, 0) + 1
            total = max(len(window), 1)
            freqs = {key: counts[key] / total for key in counts}
            last_choice = window[-1] if window else 0
            history_rows.append(
                {
                    "HIST_LAST_CHOICE": last_choice,
                    "HIST_COUNT_TRAIN": counts[1],
                    "HIST_COUNT_SM": counts[2],
                    "HIST_COUNT_CAR": counts[3],
                    "HIST_FREQ_TRAIN": freqs[1],
                    "HIST_FREQ_SM": freqs[2],
                    "HIST_FREQ_CAR": freqs[3],
                }
            )
            observed.append(choice)
    hist_df = pd.DataFrame(history_rows, index=ordered["index"].to_numpy())
    for col in hist_df.columns:
        df[col] = hist_df[col].reindex(df.index).fillna(0.0).to_numpy()
    return df


def add_vaccine_repair_columns(df: pd.DataFrame, spec: ModelSpec) -> pd.DataFrame:
    df = df.copy()
    df["__AV_UNVAX__"] = 1.0
    df["__AV_VAX_NO_BOOSTER__"] = 1.0
    df["__AV_BOOSTER__"] = 1.0
    df["__TRUST_SCIENCE_X_SAFE__"] = df["trust_science"].astype(float) * df["vaccine_safe_to_me"].astype(float)
    df["__RISK_GT_VAX_X_FAMILY__"] = (
        df["risk_of_covid_greater_than_vax"].astype(float) * df["have_covid_sick_family_member"].astype(float)
    )
    df["__TRUST_GOV_X_MORE_ATTENTION__"] = (
        df["trust_government"].astype(float) * df["more_attention_to_vax_info"].astype(float)
    )
    return df


def add_drug_repair_columns(df: pd.DataFrame, spec: ModelSpec) -> pd.DataFrame:
    df = df.copy()
    premium_brands = {"Artemis", "Novum"}
    value_brands = {"BestValue", "PainAway", "Supermarket"}
    brand_tokens = {
        "Artemis": "ARTEMIS",
        "Novum": "NOVUM",
        "BestValue": "BESTVALUE",
        "PainAway": "PAINAWAY",
        "Supermarket": "SUPERMARKET",
    }
    countries = ["USA", "Denmark", "Switzerland", "Brazil", "India", "Russia"]
    new_cols: dict[str, pd.Series] = {}
    regular_user = df["regular_user"].astype(float)
    attitude_quality = df["attitude_quality"].astype(float)
    attitude_dominance = df["attitude_dominance"].astype(float)
    price_cols: dict[str, pd.Series] = {}
    side_cols: dict[str, pd.Series] = {}
    brand_cols: dict[str, pd.Series] = {}
    country_cols: dict[str, pd.Series] = {}
    char_cols: dict[str, pd.Series] = {}
    for alt_idx, alt in enumerate(spec.alternatives, start=1):
        price = df[f"price_{alt_idx}"].astype(float)
        side_effects = df[f"side_effects_{alt_idx}"].astype(float)
        side_effects_log = np.log10(side_effects)
        char_values = df[f"char_{alt_idx}"].astype(str)
        brand_values = df[f"brand_{alt_idx}"].astype(str)
        country_values = df[f"country_{alt_idx}"].astype(str)
        fast_acting = (char_values == "fast acting").astype(float)
        double_strength = (char_values == "double strength").astype(float)
        standard = (char_values == "standard").astype(float)
        premium_brand = brand_values.isin(premium_brands).astype(float)
        value_brand = brand_values.isin(value_brands).astype(float)
        price_cols[alt] = price
        side_cols[alt] = side_effects
        brand_cols[alt] = brand_values
        country_cols[alt] = country_values
        char_cols[alt] = char_values

        new_cols[f"__AV_{alt}__"] = pd.Series(1.0, index=df.index)
        new_cols[f"{alt}_PRICE"] = price
        new_cols[f"{alt}_SIDE_EFFECTS"] = side_effects
        new_cols[f"{alt}_SIDE_EFFECTS_LOG"] = side_effects_log
        new_cols[f"{alt}_FAST_ACTING"] = fast_acting
        new_cols[f"{alt}_DOUBLE_STRENGTH"] = double_strength
        new_cols[f"{alt}_STANDARD"] = standard
        new_cols[f"{alt}_PREMIUM_BRAND"] = premium_brand
        new_cols[f"{alt}_VALUE_BRAND"] = value_brand
        new_cols[f"{alt}_PREMIUM_X_FAST"] = premium_brand * fast_acting
        new_cols[f"{alt}_PREMIUM_X_SIDE_EFFECTS_LOG"] = premium_brand * side_effects_log
        new_cols[f"{alt}_DOUBLE_X_REGULAR_USER"] = double_strength * regular_user
        new_cols[f"{alt}_FAST_X_ATTITUDE_QUALITY"] = fast_acting * attitude_quality
        new_cols[f"{alt}_PRICE_X_ATTITUDE_DOMINANCE"] = price * attitude_dominance
        for brand_name, token in brand_tokens.items():
            new_cols[f"{alt}_BRAND_{token}"] = (brand_values == brand_name).astype(float)
        for country in countries:
            token = country.upper()
            new_cols[f"{alt}_COUNTRY_{token}"] = (country_values == country).astype(float)

    price_frame = pd.DataFrame({alt: price_cols[alt] for alt in spec.alternatives}, index=df.index)
    side_frame = pd.DataFrame({alt: side_cols[alt] for alt in spec.alternatives}, index=df.index)
    price_rank = price_frame.rank(axis=1, method="average", ascending=True)
    side_rank = side_frame.rank(axis=1, method="average", ascending=True)
    price_mean = price_frame.mean(axis=1)
    side_mean = side_frame.mean(axis=1)
    min_price = price_frame.min(axis=1)
    min_side = side_frame.min(axis=1)
    for alt in spec.alternatives:
        new_cols[f"{alt}_OVERALL_PRICE_ADV"] = price_mean - price_cols[alt]
        new_cols[f"{alt}_OVERALL_SIDE_EFFECTS_ADV"] = side_mean - side_cols[alt]
        new_cols[f"{alt}_PRICE_RANK_BEST"] = (len(spec.alternatives) + 1) - price_rank[alt]
        new_cols[f"{alt}_SIDE_EFFECTS_RANK_BEST"] = (len(spec.alternatives) + 1) - side_rank[alt]
        new_cols[f"{alt}_CHEAPEST"] = (price_cols[alt] == min_price).astype(float)
        new_cols[f"{alt}_SAFEST"] = (side_cols[alt] == min_side).astype(float)

    pairings = [("ALT1", "ALT2"), ("ALT3", "ALT4")]
    for left, right in pairings:
        left_price = new_cols[f"{left}_PRICE"]
        right_price = new_cols[f"{right}_PRICE"]
        left_side = new_cols[f"{left}_SIDE_EFFECTS"]
        right_side = new_cols[f"{right}_SIDE_EFFECTS"]
        left_pair_price_adv = right_price - left_price
        right_pair_price_adv = left_price - right_price
        left_pair_side_adv = right_side - left_side
        right_pair_side_adv = left_side - right_side
        new_cols[f"{left}_PAIR_PRICE_ADV"] = left_pair_price_adv
        new_cols[f"{right}_PAIR_PRICE_ADV"] = right_pair_price_adv
        new_cols[f"{left}_PAIR_SIDE_EFFECTS_ADV"] = left_pair_side_adv
        new_cols[f"{right}_PAIR_SIDE_EFFECTS_ADV"] = right_pair_side_adv
        new_cols[f"{left}_PAIR_PRICE_WIN"] = (left_pair_price_adv > 0).astype(float)
        new_cols[f"{right}_PAIR_PRICE_WIN"] = (right_pair_price_adv > 0).astype(float)
        new_cols[f"{left}_PAIR_SIDE_EFFECTS_WIN"] = (left_pair_side_adv > 0).astype(float)
        new_cols[f"{right}_PAIR_SIDE_EFFECTS_WIN"] = (right_pair_side_adv > 0).astype(float)

    ordered = df.sort_values(["ID", "task"]).reset_index()
    history_brand_match = {alt: np.zeros(len(df), dtype=float) for alt in spec.alternatives}
    history_country_match = {alt: np.zeros(len(df), dtype=float) for alt in spec.alternatives}
    history_char_match = {alt: np.zeros(len(df), dtype=float) for alt in spec.alternatives}
    history_slot_group_match = {alt: np.zeros(len(df), dtype=float) for alt in spec.alternatives}
    last_brand_match = {alt: np.zeros(len(df), dtype=float) for alt in spec.alternatives}
    last_country_match = {alt: np.zeros(len(df), dtype=float) for alt in spec.alternatives}
    last_char_match = {alt: np.zeros(len(df), dtype=float) for alt in spec.alternatives}
    hist_price_closeness = {alt: np.zeros(len(df), dtype=float) for alt in spec.alternatives}
    hist_side_closeness = {alt: np.zeros(len(df), dtype=float) for alt in spec.alternatives}
    for _, group in ordered.groupby("ID", sort=False):
        brand_counts: dict[str, int] = {}
        country_counts: dict[str, int] = {}
        char_counts: dict[str, int] = {}
        front_count = 0
        back_count = 0
        chosen_price_sum = 0.0
        chosen_side_log_sum = 0.0
        last_brand = None
        last_country = None
        last_char = None
        seen = 0
        for idx in group["index"].to_numpy(dtype=int):
            if seen > 0:
                mean_chosen_price = chosen_price_sum / seen
                mean_chosen_side_log = chosen_side_log_sum / seen
                for alt in spec.alternatives:
                    brand_value = str(brand_cols[alt].iloc[idx])
                    country_value = str(country_cols[alt].iloc[idx])
                    char_value = str(char_cols[alt].iloc[idx])
                    history_brand_match[alt][idx] = brand_counts.get(brand_value, 0) / seen
                    history_country_match[alt][idx] = country_counts.get(country_value, 0) / seen
                    history_char_match[alt][idx] = char_counts.get(char_value, 0) / seen
                    slot_group_count = front_count if alt in {"ALT1", "ALT2"} else back_count
                    history_slot_group_match[alt][idx] = slot_group_count / seen
                    last_brand_match[alt][idx] = float(brand_value == last_brand)
                    last_country_match[alt][idx] = float(country_value == last_country)
                    last_char_match[alt][idx] = float(char_value == last_char)
                    hist_price_closeness[alt][idx] = -abs(float(price_cols[alt].iloc[idx]) - mean_chosen_price)
                    hist_side_closeness[alt][idx] = -abs(np.log10(float(side_cols[alt].iloc[idx])) - mean_chosen_side_log)
            chosen_alt_idx = int(df.iloc[idx]["best"])
            chosen_alt = spec.alternatives[chosen_alt_idx - 1]
            chosen_brand = str(brand_cols[chosen_alt].iloc[idx])
            chosen_country = str(country_cols[chosen_alt].iloc[idx])
            chosen_char = str(char_cols[chosen_alt].iloc[idx])
            chosen_price_sum += float(price_cols[chosen_alt].iloc[idx])
            chosen_side_log_sum += np.log10(float(side_cols[chosen_alt].iloc[idx]))
            brand_counts[chosen_brand] = brand_counts.get(chosen_brand, 0) + 1
            country_counts[chosen_country] = country_counts.get(chosen_country, 0) + 1
            char_counts[chosen_char] = char_counts.get(chosen_char, 0) + 1
            if chosen_alt in {"ALT1", "ALT2"}:
                front_count += 1
            else:
                back_count += 1
            last_brand = chosen_brand
            last_country = chosen_country
            last_char = chosen_char
            seen += 1
    for alt in spec.alternatives:
        new_cols[f"{alt}_HIST_BRAND_MATCH"] = pd.Series(history_brand_match[alt], index=df.index)
        new_cols[f"{alt}_HIST_COUNTRY_MATCH"] = pd.Series(history_country_match[alt], index=df.index)
        new_cols[f"{alt}_HIST_CHAR_MATCH"] = pd.Series(history_char_match[alt], index=df.index)
        new_cols[f"{alt}_HIST_SLOT_GROUP_MATCH"] = pd.Series(history_slot_group_match[alt], index=df.index)
        new_cols[f"{alt}_LAST_BRAND_MATCH"] = pd.Series(last_brand_match[alt], index=df.index)
        new_cols[f"{alt}_LAST_COUNTRY_MATCH"] = pd.Series(last_country_match[alt], index=df.index)
        new_cols[f"{alt}_LAST_CHAR_MATCH"] = pd.Series(last_char_match[alt], index=df.index)
        new_cols[f"{alt}_HIST_PRICE_CLOSENESS"] = pd.Series(hist_price_closeness[alt], index=df.index)
        new_cols[f"{alt}_HIST_SIDE_CLOSENESS"] = pd.Series(hist_side_closeness[alt], index=df.index)
    return pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)


def split_rows_by_id(df: pd.DataFrame, id_col: str | None, val_size: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if id_col is None or id_col not in df.columns:
        indices = np.arange(len(df))
        train_idx, val_idx = train_test_split(indices, test_size=val_size, random_state=seed)
        return np.sort(train_idx), np.sort(val_idx)
    ids = np.array(sorted(df[id_col].unique()))
    train_ids, val_ids = train_test_split(ids, test_size=val_size, random_state=seed)
    return rows_for_ids(df, id_col, train_ids), rows_for_ids(df, id_col, val_ids)


def split_four_ways_by_id(
    df: pd.DataFrame,
    id_col: str | None,
    fit_size: float,
    diagnostic_size: float,
    validation_size: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if id_col is None or id_col not in df.columns:
        rng = np.random.default_rng(seed)
        indices = np.arange(len(df))
        rng.shuffle(indices)
        n = len(indices)
        fit_end = int(round(fit_size * n))
        diag_end = fit_end + int(round(diagnostic_size * n))
        val_end = diag_end + int(round(validation_size * n))
        return (
            np.sort(indices[:fit_end]),
            np.sort(indices[fit_end:diag_end]),
            np.sort(indices[diag_end:val_end]),
            np.sort(indices[val_end:]),
        )
    rng = np.random.default_rng(seed)
    ids = np.array(sorted(df[id_col].unique()))
    rng.shuffle(ids)
    n = len(ids)
    fit_end = int(round(fit_size * n))
    diag_end = fit_end + int(round(diagnostic_size * n))
    val_end = diag_end + int(round(validation_size * n))
    return (
        rows_for_ids(df, id_col, ids[:fit_end]),
        rows_for_ids(df, id_col, ids[fit_end:diag_end]),
        rows_for_ids(df, id_col, ids[diag_end:val_end]),
        rows_for_ids(df, id_col, ids[val_end:]),
    )


def split_four_ways_stratified_by_choice(
    *,
    y: np.ndarray,
    fit_size: float,
    diagnostic_size: float,
    validation_size: float,
    test_size: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    proportions = np.array([fit_size, diagnostic_size, validation_size, test_size], dtype=float)
    proportions = proportions / proportions.sum()
    rng = np.random.default_rng(seed)
    split_buckets: list[list[int]] = [[], [], [], []]
    unique_labels = np.unique(y)
    for label in unique_labels:
        class_idx = np.flatnonzero(y == label)
        rng.shuffle(class_idx)
        counts = _allocate_stratified_counts(len(class_idx), proportions)
        start = 0
        for split_id, count in enumerate(counts):
            if count <= 0:
                continue
            stop = start + count
            split_buckets[split_id].extend(int(i) for i in class_idx[start:stop])
            start = stop
    return tuple(np.sort(np.array(bucket, dtype=int)) for bucket in split_buckets)  # type: ignore[return-value]


def _allocate_stratified_counts(class_count: int, proportions: np.ndarray) -> np.ndarray:
    counts = np.floor(proportions * class_count).astype(int)
    remainder = int(class_count - counts.sum())
    if remainder > 0:
        fractional = (proportions * class_count) - counts
        order = np.argsort(-fractional)
        for split_id in order[:remainder]:
            counts[int(split_id)] += 1

    priority_sets = {
        1: [0],
        2: [0, 2],
        3: [0, 2, 3],
    }
    if class_count in priority_sets:
        target = priority_sets[class_count]
        counts[:] = 0
        for split_id in target:
            counts[split_id] = 1
        return counts

    if class_count >= 4:
        deficits = [idx for idx, value in enumerate(counts) if value <= 0]
        for split_id in deficits:
            donor_candidates = [idx for idx, value in enumerate(counts) if value > 1]
            if not donor_candidates:
                break
            donor = max(donor_candidates, key=lambda idx: counts[idx] - proportions[idx])
            counts[donor] -= 1
            counts[split_id] += 1
    return counts


def rows_for_ids(df: pd.DataFrame, id_col: str, ids: np.ndarray) -> np.ndarray:
    mask = df[id_col].isin(set(ids))
    return np.flatnonzero(mask.to_numpy())


def _validate_split_sizes(fit_size: float, diagnostic_size: float, validation_size: float, test_size: float) -> None:
    total = fit_size + diagnostic_size + validation_size + test_size
    if not np.isclose(total, 1.0):
        raise ValueError("fit/diagnostic/validation/test sizes must sum to 1.0")
