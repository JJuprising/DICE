from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any


@dataclass(slots=True)
class UtilityTerm:
    name: str
    alternative: str | None
    variable: str
    class_specific: bool = True
    target_class: int | None = None


@dataclass(slots=True)
class ModelSpec:
    dataset: str
    alternatives: list[str]
    choice_col: str
    availability_cols: dict[str, str]
    id_col: str | None
    utility_terms: list[UtilityTerm]
    membership_vars: list[str]
    num_classes: int = 2
    notes: dict[str, Any] = field(default_factory=dict)

    def clone_with_term(self, term: UtilityTerm) -> "ModelSpec":
        return replace(self, utility_terms=[*self.utility_terms, term])

    def has_term(self, alternative: str | None, variable: str) -> bool:
        return any(
            term.alternative == alternative
            and term.variable == variable
            and term.target_class is None
            for term in self.utility_terms
        )

    def has_targeted_term(self, alternative: str | None, variable: str, target_class: int) -> bool:
        return any(
            term.alternative == alternative
            and term.variable == variable
            and term.target_class == target_class
            for term in self.utility_terms
        )

    @property
    def term_keys(self) -> set[tuple[str | None, str]]:
        return {(term.alternative, term.variable) for term in self.utility_terms}


def default_swissmetro_spec() -> ModelSpec:
    alternatives = ["TRAIN", "SM", "CAR"]
    return ModelSpec(
        dataset="swissmetro",
        alternatives=alternatives,
        choice_col="CHOICE",
        availability_cols={"TRAIN": "TRAIN_AV", "SM": "SM_AV", "CAR": "CAR_AV"},
        id_col="ID",
        num_classes=2,
        membership_vars=["AGE", "INCOME", "GA", "LUGGAGE"],
        utility_terms=[
            UtilityTerm("time", None, "__GENERIC_TT__", True),
            UtilityTerm("cost", None, "__GENERIC_CO__", True),
            UtilityTerm("headway", None, "__GENERIC_HE__", True),
            UtilityTerm("sm_seats", "SM", "SM_SEATS", True),
        ],
        notes={
            "generic_map": {
                "__GENERIC_TT__": {"TRAIN": "TRAIN_TT", "SM": "SM_TT", "CAR": "CAR_TT"},
                "__GENERIC_CO__": {"TRAIN": "TRAIN_CO", "SM": "SM_CO", "CAR": "CAR_CO"},
                "__GENERIC_HE__": {"TRAIN": "TRAIN_HE", "SM": "SM_HE"},
            },
            "failure_mode_labels": {
                "primary_confusion": "TRAIN->SM",
                "secondary_confusion": "CAR->SM",
                "dominant_sink_choice": "SM_overconcentration",
                "global_fit_gap": "global_fit_gap",
            },
        },
    )


def default_vaccine_spec() -> ModelSpec:
    alternatives = ["UNVAX", "VAX_NO_BOOSTER", "BOOSTER"]
    return ModelSpec(
        dataset="vaccine",
        alternatives=alternatives,
        choice_col="choice_idx",
        availability_cols={
            "UNVAX": "__AV_UNVAX__",
            "VAX_NO_BOOSTER": "__AV_VAX_NO_BOOSTER__",
            "BOOSTER": "__AV_BOOSTER__",
        },
        id_col="No.",
        num_classes=2,
        membership_vars=[
            "age",
            "gender",
            "have_university_degree",
            "income_below_median",
            "income_unknown",
        ],
        utility_terms=[
            UtilityTerm("threat", None, "covid_threat", True),
            UtilityTerm("preventable", None, "covid_preventable_by_vax", True),
            UtilityTerm("risk_compare", None, "risk_of_covid_greater_than_vax", True),
            UtilityTerm("safe", None, "vaccine_safe_to_me", True),
            UtilityTerm("trust_science", None, "trust_science", True),
        ],
        notes={
            "target_flow_aliases": {
                "TRAIN_to_SM": ("UNVAX", "VAX_NO_BOOSTER"),
                "CAR_to_SM": ("UNVAX", "BOOSTER"),
                "TRAIN_recall": ("UNVAX", "UNVAX"),
                "CAR_recall": ("BOOSTER", "BOOSTER"),
            },
            "failure_mode_labels": {
                "primary_confusion": "UNVAX->VAX_NO_BOOSTER",
                "secondary_confusion": "UNVAX->BOOSTER",
                "dominant_sink_choice": "dominant_sink_choice",
                "global_fit_gap": "global_fit_gap",
            },
        },
    )


def default_fish_spec() -> ModelSpec:
    alternatives = ["ALT1", "ALT2", "NO_CHOICE"]
    return ModelSpec(
        dataset="fish",
        alternatives=alternatives,
        choice_col="__CHOICE_IDX__",
        availability_cols={
            "ALT1": "__AV_ALT1__",
            "ALT2": "__AV_ALT2__",
            "NO_CHOICE": "__AV_NO_CHOICE__",
        },
        id_col="ID",
        num_classes=2,
        membership_vars=[
            "age",
            "female",
            "CETSCALE",
            "sust_concern",
            "high_cons",
            "high_income",
            "degree",
            "no_optout",
        ],
        utility_terms=[
            UtilityTerm("price", None, "__GENERIC_PRICE__", True),
            UtilityTerm("pangasius", None, "__GENERIC_PANGASIUS__", True),
            UtilityTerm("bangladesh", None, "__GENERIC_BANGLADESH__", True),
            UtilityTerm("germany", None, "__GENERIC_GERMANY__", True),
            UtilityTerm("asc", None, "__GENERIC_ASC__", True),
            UtilityTerm("naturland", None, "__GENERIC_NATURLAND__", True),
            UtilityTerm("brand", None, "__GENERIC_BRAND__", True),
            UtilityTerm("fair_label", None, "__GENERIC_FAIRLABEL__", True),
            UtilityTerm("no_choice", "NO_CHOICE", "__NO_CHOICE_OPT_OUT__", True),
        ],
        notes={
            "generic_map": {
                "__GENERIC_PRICE__": {
                    "ALT1": "ALT1_PRICE",
                    "ALT2": "ALT2_PRICE",
                    "NO_CHOICE": "NO_CHOICE_PRICE",
                },
                "__GENERIC_PANGASIUS__": {
                    "ALT1": "ALT1_PANGASIUS",
                    "ALT2": "ALT2_PANGASIUS",
                    "NO_CHOICE": "NO_CHOICE_PANGASIUS",
                },
                "__GENERIC_BANGLADESH__": {
                    "ALT1": "ALT1_BANGLADESH",
                    "ALT2": "ALT2_BANGLADESH",
                    "NO_CHOICE": "NO_CHOICE_BANGLADESH",
                },
                "__GENERIC_GERMANY__": {
                    "ALT1": "ALT1_GERMANY",
                    "ALT2": "ALT2_GERMANY",
                    "NO_CHOICE": "NO_CHOICE_GERMANY",
                },
                "__GENERIC_ASC__": {
                    "ALT1": "ALT1_ASC",
                    "ALT2": "ALT2_ASC",
                    "NO_CHOICE": "NO_CHOICE_ASC",
                },
                "__GENERIC_NATURLAND__": {
                    "ALT1": "ALT1_NATURLAND",
                    "ALT2": "ALT2_NATURLAND",
                    "NO_CHOICE": "NO_CHOICE_NATURLAND",
                },
                "__GENERIC_BRAND__": {
                    "ALT1": "ALT1_BRAND",
                    "ALT2": "ALT2_BRAND",
                    "NO_CHOICE": "NO_CHOICE_BRAND",
                },
                "__GENERIC_FAIRLABEL__": {
                    "ALT1": "ALT1_FAIRLABEL",
                    "ALT2": "ALT2_FAIRLABEL",
                    "NO_CHOICE": "NO_CHOICE_FAIRLABEL",
                },
            },
            "target_flow_aliases": {
                "TRAIN_to_SM": ("ALT1", "NO_CHOICE"),
                "CAR_to_SM": ("ALT2", "NO_CHOICE"),
                "TRAIN_recall": ("ALT1", "ALT1"),
                "CAR_recall": ("ALT2", "ALT2"),
            },
            "failure_mode_labels": {
                "primary_confusion": "ALT1->NO_CHOICE",
                "secondary_confusion": "ALT2->NO_CHOICE",
                "dominant_sink_choice": "NO_CHOICE",
                "global_fit_gap": "global_fit_gap",
            },
        },
    )


def default_car_spec() -> ModelSpec:
    alternatives = ["ALT1", "ALT2", "ALT3", "ALT4", "ALT5", "ALT6"]
    return ModelSpec(
        dataset="car",
        alternatives=alternatives,
        choice_col="__CHOICE_IDX__",
        availability_cols={alt: f"__AV_{alt}__" for alt in alternatives},
        id_col="ID",
        num_classes=2,
        membership_vars=["college", "hsg2", "coml5"],
        utility_terms=[
            UtilityTerm("price", None, "__GENERIC_PRICE__", True),
            UtilityTerm("speed", None, "__GENERIC_SPEED__", True),
            UtilityTerm("pollution", None, "__GENERIC_POLLUTION__", True),
            UtilityTerm("size", None, "__GENERIC_SIZE__", True),
            UtilityTerm("electric", None, "__GENERIC_FUEL_ELECTRIC__", True),
            UtilityTerm("sportuv", None, "__GENERIC_TYPE_SPORTUV__", True),
        ],
        notes={
            "generic_map": {
                "__GENERIC_PRICE__": {alt: f"{alt}_PRICE" for alt in alternatives},
                "__GENERIC_SPEED__": {alt: f"{alt}_SPEED" for alt in alternatives},
                "__GENERIC_POLLUTION__": {alt: f"{alt}_POLLUTION" for alt in alternatives},
                "__GENERIC_SIZE__": {alt: f"{alt}_SIZE" for alt in alternatives},
                "__GENERIC_TYPE_SPORTUV__": {alt: f"{alt}_TYPE_SPORTUV" for alt in alternatives},
                "__GENERIC_TYPE_SPORTCAR__": {alt: f"{alt}_TYPE_SPORTCAR" for alt in alternatives},
                "__GENERIC_TYPE_STWAGON__": {alt: f"{alt}_TYPE_STWAGON" for alt in alternatives},
                "__GENERIC_TYPE_TRUCK__": {alt: f"{alt}_TYPE_TRUCK" for alt in alternatives},
                "__GENERIC_TYPE_VAN__": {alt: f"{alt}_TYPE_VAN" for alt in alternatives},
                "__GENERIC_FUEL_METHANOL__": {alt: f"{alt}_FUEL_METHANOL" for alt in alternatives},
                "__GENERIC_FUEL_CNG__": {alt: f"{alt}_FUEL_CNG" for alt in alternatives},
                "__GENERIC_FUEL_ELECTRIC__": {alt: f"{alt}_FUEL_ELECTRIC" for alt in alternatives},
            },
            "target_flow_aliases": {
                "TRAIN_to_SM": ("ALT1", "ALT2"),
                "CAR_to_SM": ("ALT3", "ALT2"),
                "TRAIN_recall": ("ALT1", "ALT1"),
                "CAR_recall": ("ALT3", "ALT3"),
            },
            "failure_mode_labels": {
                "primary_confusion": "ALT1->ALT2",
                "secondary_confusion": "ALT3->ALT2",
                "dominant_sink_choice": "ALT2",
                "global_fit_gap": "global_fit_gap",
            },
        },
    )


def default_drug_spec() -> ModelSpec:
    alternatives = ["ALT1", "ALT2", "ALT3", "ALT4"]
    return ModelSpec(
        dataset="drug",
        alternatives=alternatives,
        choice_col="best",
        availability_cols={alt: f"__AV_{alt}__" for alt in alternatives},
        id_col="ID",
        num_classes=2,
        membership_vars=[
            "regular_user",
            "university_educated",
            "over_50",
            "attitude_quality",
            "attitude_ingredients",
            "attitude_patent",
            "attitude_dominance",
        ],
        utility_terms=[
            UtilityTerm("price", None, "__GENERIC_PRICE__", True),
            UtilityTerm("side_effects_log", None, "__GENERIC_SIDE_EFFECTS_LOG__", True),
            UtilityTerm("fast_acting", None, "__GENERIC_FAST_ACTING__", True),
            UtilityTerm("double_strength", None, "__GENERIC_DOUBLE_STRENGTH__", True),
            UtilityTerm("premium_fast", None, "__GENERIC_PREMIUM_X_FAST__", True),
            UtilityTerm("premium_side_effects_log", None, "__GENERIC_PREMIUM_X_SIDE_EFFECTS_LOG__", True),
            UtilityTerm("double_regular_user", None, "__GENERIC_DOUBLE_X_REGULAR_USER__", True),
            UtilityTerm("brand_artemis", None, "__GENERIC_BRAND_ARTEMIS__", True),
            UtilityTerm("brand_novum", None, "__GENERIC_BRAND_NOVUM__", True),
            UtilityTerm("pair_price_adv", None, "__GENERIC_PAIR_PRICE_ADV__", True),
            UtilityTerm("pair_side_effects_adv", None, "__GENERIC_PAIR_SIDE_EFFECTS_ADV__", True),
            UtilityTerm("overall_price_adv", None, "__GENERIC_OVERALL_PRICE_ADV__", True),
            UtilityTerm("overall_side_effects_adv", None, "__GENERIC_OVERALL_SIDE_EFFECTS_ADV__", True),
            UtilityTerm("price_rank_best", None, "__GENERIC_PRICE_RANK_BEST__", True),
            UtilityTerm("side_rank_best", None, "__GENERIC_SIDE_EFFECTS_RANK_BEST__", True),
            UtilityTerm("cheapest", None, "__GENERIC_CHEAPEST__", True),
            UtilityTerm("safest", None, "__GENERIC_SAFEST__", True),
        ],
        notes={
            "generic_map": {
                "__GENERIC_PRICE__": {alt: f"{alt}_PRICE" for alt in alternatives},
                "__GENERIC_SIDE_EFFECTS__": {alt: f"{alt}_SIDE_EFFECTS" for alt in alternatives},
                "__GENERIC_SIDE_EFFECTS_LOG__": {alt: f"{alt}_SIDE_EFFECTS_LOG" for alt in alternatives},
                "__GENERIC_FAST_ACTING__": {alt: f"{alt}_FAST_ACTING" for alt in alternatives},
                "__GENERIC_DOUBLE_STRENGTH__": {alt: f"{alt}_DOUBLE_STRENGTH" for alt in alternatives},
                "__GENERIC_STANDARD__": {alt: f"{alt}_STANDARD" for alt in alternatives},
                "__GENERIC_PREMIUM_BRAND__": {alt: f"{alt}_PREMIUM_BRAND" for alt in alternatives},
                "__GENERIC_VALUE_BRAND__": {alt: f"{alt}_VALUE_BRAND" for alt in alternatives},
                "__GENERIC_PREMIUM_X_FAST__": {alt: f"{alt}_PREMIUM_X_FAST" for alt in alternatives},
                "__GENERIC_PREMIUM_X_SIDE_EFFECTS_LOG__": {
                    alt: f"{alt}_PREMIUM_X_SIDE_EFFECTS_LOG" for alt in alternatives
                },
                "__GENERIC_DOUBLE_X_REGULAR_USER__": {alt: f"{alt}_DOUBLE_X_REGULAR_USER" for alt in alternatives},
                "__GENERIC_FAST_X_ATTITUDE_QUALITY__": {alt: f"{alt}_FAST_X_ATTITUDE_QUALITY" for alt in alternatives},
                "__GENERIC_PRICE_X_ATTITUDE_DOMINANCE__": {
                    alt: f"{alt}_PRICE_X_ATTITUDE_DOMINANCE" for alt in alternatives
                },
                "__GENERIC_BRAND_ARTEMIS__": {alt: f"{alt}_BRAND_ARTEMIS" for alt in alternatives},
                "__GENERIC_BRAND_NOVUM__": {alt: f"{alt}_BRAND_NOVUM" for alt in alternatives},
                "__GENERIC_BRAND_BESTVALUE__": {alt: f"{alt}_BRAND_BESTVALUE" for alt in alternatives},
                "__GENERIC_BRAND_PAINAWAY__": {alt: f"{alt}_BRAND_PAINAWAY" for alt in alternatives},
                "__GENERIC_BRAND_SUPERMARKET__": {alt: f"{alt}_BRAND_SUPERMARKET" for alt in alternatives},
                "__GENERIC_PAIR_PRICE_ADV__": {alt: f"{alt}_PAIR_PRICE_ADV" for alt in alternatives},
                "__GENERIC_PAIR_SIDE_EFFECTS_ADV__": {alt: f"{alt}_PAIR_SIDE_EFFECTS_ADV" for alt in alternatives},
                "__GENERIC_PAIR_PRICE_WIN__": {alt: f"{alt}_PAIR_PRICE_WIN" for alt in alternatives},
                "__GENERIC_PAIR_SIDE_EFFECTS_WIN__": {alt: f"{alt}_PAIR_SIDE_EFFECTS_WIN" for alt in alternatives},
                "__GENERIC_OVERALL_PRICE_ADV__": {alt: f"{alt}_OVERALL_PRICE_ADV" for alt in alternatives},
                "__GENERIC_OVERALL_SIDE_EFFECTS_ADV__": {
                    alt: f"{alt}_OVERALL_SIDE_EFFECTS_ADV" for alt in alternatives
                },
                "__GENERIC_PRICE_RANK_BEST__": {alt: f"{alt}_PRICE_RANK_BEST" for alt in alternatives},
                "__GENERIC_SIDE_EFFECTS_RANK_BEST__": {
                    alt: f"{alt}_SIDE_EFFECTS_RANK_BEST" for alt in alternatives
                },
                "__GENERIC_CHEAPEST__": {alt: f"{alt}_CHEAPEST" for alt in alternatives},
                "__GENERIC_SAFEST__": {alt: f"{alt}_SAFEST" for alt in alternatives},
                "__GENERIC_HIST_BRAND_MATCH__": {alt: f"{alt}_HIST_BRAND_MATCH" for alt in alternatives},
                "__GENERIC_HIST_COUNTRY_MATCH__": {alt: f"{alt}_HIST_COUNTRY_MATCH" for alt in alternatives},
                "__GENERIC_HIST_CHAR_MATCH__": {alt: f"{alt}_HIST_CHAR_MATCH" for alt in alternatives},
                "__GENERIC_HIST_SLOT_GROUP_MATCH__": {
                    alt: f"{alt}_HIST_SLOT_GROUP_MATCH" for alt in alternatives
                },
                "__GENERIC_LAST_BRAND_MATCH__": {alt: f"{alt}_LAST_BRAND_MATCH" for alt in alternatives},
                "__GENERIC_LAST_COUNTRY_MATCH__": {alt: f"{alt}_LAST_COUNTRY_MATCH" for alt in alternatives},
                "__GENERIC_LAST_CHAR_MATCH__": {alt: f"{alt}_LAST_CHAR_MATCH" for alt in alternatives},
                "__GENERIC_HIST_PRICE_CLOSENESS__": {alt: f"{alt}_HIST_PRICE_CLOSENESS" for alt in alternatives},
                "__GENERIC_HIST_SIDE_CLOSENESS__": {alt: f"{alt}_HIST_SIDE_CLOSENESS" for alt in alternatives},
                "__GENERIC_COUNTRY_USA__": {alt: f"{alt}_COUNTRY_USA" for alt in alternatives},
                "__GENERIC_COUNTRY_DENMARK__": {alt: f"{alt}_COUNTRY_DENMARK" for alt in alternatives},
                "__GENERIC_COUNTRY_SWITZERLAND__": {alt: f"{alt}_COUNTRY_SWITZERLAND" for alt in alternatives},
                "__GENERIC_COUNTRY_BRAZIL__": {alt: f"{alt}_COUNTRY_BRAZIL" for alt in alternatives},
                "__GENERIC_COUNTRY_INDIA__": {alt: f"{alt}_COUNTRY_INDIA" for alt in alternatives},
                "__GENERIC_COUNTRY_RUSSIA__": {alt: f"{alt}_COUNTRY_RUSSIA" for alt in alternatives},
            },
            "target_flow_aliases": {
                "TRAIN_to_SM": ("ALT1", "ALT2"),
                "CAR_to_SM": ("ALT3", "ALT4"),
                "TRAIN_recall": ("ALT1", "ALT1"),
                "CAR_recall": ("ALT3", "ALT3"),
            },
            "failure_mode_labels": {
                "primary_confusion": "ALT1->ALT2",
                "secondary_confusion": "ALT3->ALT4",
                "dominant_sink_choice": "ALT2",
                "global_fit_gap": "global_fit_gap",
            },
            "leakage_exclude_cols": ["second_pref", "third_pref", "worst"],
        },
    )


def default_energy_california_spec() -> ModelSpec:
    alternatives = ["PLAN_A", "PLAN_B"]
    return ModelSpec(
        dataset="energy_california",
        alternatives=alternatives,
        choice_col="__CHOICE_IDX__",
        availability_cols={
            "PLAN_A": "__AV_PLAN_A__",
            "PLAN_B": "__AV_PLAN_B__",
        },
        id_col="ID",
        num_classes=2,
        membership_vars=["state"],
        utility_terms=[
            UtilityTerm("price", None, "__GENERIC_USD__", True),
            UtilityTerm("ghg", None, "__GENERIC_GAS__", True),
            UtilityTerm("nuclear", None, "__GENERIC_NUC__", True),
            UtilityTerm("renewable", None, "__GENERIC_REN__", True),
        ],
        notes={
            "generic_map": {
                "__GENERIC_USD__": {"PLAN_A": "PLAN_A_USD", "PLAN_B": "PLAN_B_USD"},
                "__GENERIC_GAS__": {"PLAN_A": "PLAN_A_GAS", "PLAN_B": "PLAN_B_GAS"},
                "__GENERIC_NUC__": {"PLAN_A": "PLAN_A_NUC", "PLAN_B": "PLAN_B_NUC"},
                "__GENERIC_REN__": {"PLAN_A": "PLAN_A_REN", "PLAN_B": "PLAN_B_REN"},
                "__GENERIC_MDL__": {"PLAN_A": "PLAN_A_MDL", "PLAN_B": "PLAN_B_MDL"},
                "__GENERIC_MDH__": {"PLAN_A": "PLAN_A_MDH", "PLAN_B": "PLAN_B_MDH"},
            },
            "target_flow_aliases": {
                "TRAIN_to_SM": ("PLAN_A", "PLAN_B"),
                "CAR_to_SM": ("PLAN_B", "PLAN_A"),
                "TRAIN_recall": ("PLAN_A", "PLAN_A"),
                "CAR_recall": ("PLAN_B", "PLAN_B"),
            },
            "failure_mode_labels": {
                "primary_confusion": "PLAN_A->PLAN_B",
                "secondary_confusion": "PLAN_B->PLAN_A",
                "dominant_sink_choice": "dominant_sink_choice",
                "global_fit_gap": "global_fit_gap",
            },
        },
    )


def default_energy_us_multi_spec() -> ModelSpec:
    spec = default_energy_california_spec()
    return ModelSpec(
        dataset="energy_us_multi",
        alternatives=list(spec.alternatives),
        choice_col=spec.choice_col,
        availability_cols=dict(spec.availability_cols),
        id_col=spec.id_col,
        num_classes=spec.num_classes,
        membership_vars=list(spec.membership_vars),
        utility_terms=list(spec.utility_terms),
        notes=dict(spec.notes),
    )


def default_stoves_spec() -> ModelSpec:
    alternatives = ["ALT1", "ALT2", "ALT3"]
    return ModelSpec(
        dataset="stoves",
        alternatives=alternatives,
        choice_col="__CHOICE_IDX__",
        availability_cols={alt: f"__AV_{alt}__" for alt in alternatives},
        id_col="hh_id",
        num_classes=2,
        membership_vars=[
            "total_exp",
            "female_hh",
            "educhh",
            "mostpatient",
            "mostrisk",
        ],
        utility_terms=[
            UtilityTerm("price", None, "__GENERIC_PRICE__", True),
            UtilityTerm("fuel", None, "__GENERIC_FUEL__", True),
            UtilityTerm("smoke", None, "__GENERIC_SMOKE__", True),
            UtilityTerm("pots", None, "__GENERIC_POTS__", True),
            UtilityTerm("traditional", None, "__GENERIC_TRAD__", True),
            UtilityTerm("price_total_exp", None, "__GENERIC_PRICE_X_TOTAL_EXP__", True),
            UtilityTerm("trad_mostpatient", None, "__GENERIC_TRAD_X_MOSTPATIENT__", True),
            UtilityTerm("smoke_female_hh", None, "__GENERIC_SMOKE_X_FEMALE_HH__", True),
        ],
        notes={
            "generic_map": {
                "__GENERIC_PRICE__": {alt: f"{alt}_PRICE" for alt in alternatives},
                "__GENERIC_FUEL__": {alt: f"{alt}_FUEL" for alt in alternatives},
                "__GENERIC_SMOKE__": {alt: f"{alt}_SMOKE" for alt in alternatives},
                "__GENERIC_POTS__": {alt: f"{alt}_POTS" for alt in alternatives},
                "__GENERIC_TRAD__": {alt: f"{alt}_TRAD" for alt in alternatives},
                "__GENERIC_PRICE_X_TOTAL_EXP__": {
                    alt: f"{alt}_PRICE_X_TOTAL_EXP" for alt in alternatives
                },
                "__GENERIC_SMOKE_X_FEMALE_HH__": {
                    alt: f"{alt}_SMOKE_X_FEMALE_HH" for alt in alternatives
                },
                "__GENERIC_TRAD_X_MOSTPATIENT__": {
                    alt: f"{alt}_TRAD_X_MOSTPATIENT" for alt in alternatives
                },
                "__GENERIC_FUEL_X_MOSTRISK__": {
                    alt: f"{alt}_FUEL_X_MOSTRISK" for alt in alternatives
                },
            },
            "target_flow_aliases": {
                "TRAIN_to_SM": ("ALT1", "ALT3"),
                "CAR_to_SM": ("ALT2", "ALT3"),
                "TRAIN_recall": ("ALT1", "ALT1"),
                "CAR_recall": ("ALT2", "ALT2"),
            },
            "failure_mode_labels": {
                "primary_confusion": "ALT1->ALT3",
                "secondary_confusion": "ALT2->ALT3",
                "dominant_sink_choice": "ALT3",
                "global_fit_gap": "global_fit_gap",
            },
        },
    )
