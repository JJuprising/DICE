from __future__ import annotations

from typing import Any


SWISSMETRO_PROFILE: dict[str, Any] = {
    "name": "swissmetro",
    "domain_text": "Swissmetro latent-class choice models",
    "alternatives": ["TRAIN", "SM", "CAR"],
    "alternative_tokens": ["TRAIN", "SM", "CAR", "GENERIC"],
    "membership_candidates": ["AGE", "INCOME", "GA", "LUGGAGE"],
    "utility_candidates": [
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
    ],
}


VACCINE_PROFILE: dict[str, Any] = {
    "name": "vaccine",
    "domain_text": "vaccine uptake latent-class choice models",
    "alternatives": ["UNVAX", "VAX_NO_BOOSTER", "BOOSTER"],
    "alternative_tokens": ["UNVAX", "VAX_NO_BOOSTER", "BOOSTER", "GENERIC"],
    "membership_candidates": [
        "age",
        "gender",
        "grp_none",
        "nurse",
        "healthcare_worker",
        "physician",
        "have_university_degree",
        "income_below_median",
        "income_unknown",
    ],
    "utility_candidates": [
        "covid_threat",
        "covid_preventable_by_vax",
        "risk_of_covid_greater_than_vax",
        "vaccine_safe_to_me",
        "trust_government",
        "trust_science",
        "have_covid_sick_family_member",
        "vax_protect_long_unsure",
        "vax_protect_long_yes",
        "less_attention_to_vax_info",
        "more_attention_to_vax_info",
        "__TRUST_SCIENCE_X_SAFE__",
        "__RISK_GT_VAX_X_FAMILY__",
        "__TRUST_GOV_X_MORE_ATTENTION__",
    ],
}


FISH_PROFILE: dict[str, Any] = {
    "name": "fish",
    "domain_text": "fish product latent-class choice models",
    "alternatives": ["ALT1", "ALT2", "NO_CHOICE"],
    "alternative_tokens": ["ALT1", "ALT2", "NO_CHOICE", "GENERIC"],
    "membership_candidates": [
        "age",
        "female",
        "CETSCALE",
        "sust_concern",
        "high_cons",
        "high_income",
        "degree",
        "no_optout",
        "CETSCALE_mean",
        "medium_income",
        "high_pur",
        "low_pur",
        "aqua",
        "CI_Germany",
        "CE_Germany",
        "CE_Bangladesh",
    ],
    "utility_candidates": [
        "__GENERIC_PRICE__",
        "__GENERIC_PANGASIUS__",
        "__GENERIC_BANGLADESH__",
        "__GENERIC_GERMANY__",
        "__GENERIC_ASC__",
        "__GENERIC_NATURLAND__",
        "__GENERIC_BRAND__",
        "__GENERIC_FAIRLABEL__",
        "__NO_CHOICE_OPT_OUT__",
    ],
}


CAR_PROFILE: dict[str, Any] = {
    "name": "car",
    "domain_text": "vehicle choice latent-class models",
    "alternatives": ["ALT1", "ALT2", "ALT3", "ALT4", "ALT5", "ALT6"],
    "alternative_tokens": ["ALT1", "ALT2", "ALT3", "ALT4", "ALT5", "ALT6", "GENERIC"],
    "membership_candidates": ["college", "hsg2", "coml5"],
    "utility_candidates": [
        "__GENERIC_PRICE__",
        "__GENERIC_SPEED__",
        "__GENERIC_POLLUTION__",
        "__GENERIC_SIZE__",
        "__GENERIC_TYPE_SPORTUV__",
        "__GENERIC_TYPE_SPORTCAR__",
        "__GENERIC_TYPE_STWAGON__",
        "__GENERIC_TYPE_TRUCK__",
        "__GENERIC_TYPE_VAN__",
        "__GENERIC_FUEL_METHANOL__",
        "__GENERIC_FUEL_CNG__",
        "__GENERIC_FUEL_ELECTRIC__",
    ],
}


DRUG_PROFILE: dict[str, Any] = {
    "name": "drug",
    "domain_text": "over-the-counter painkiller choice latent-class models",
    "alternatives": ["ALT1", "ALT2", "ALT3", "ALT4"],
    "alternative_tokens": ["ALT1", "ALT2", "ALT3", "ALT4", "GENERIC"],
    "flow_semantics": {
        "slot_note": (
            "ALT1-ALT4 are task-local slots rather than stable named products. "
            "Treat confusion labels as within-task slot confusion, then reason from the generic attributes that populate each slot."
        ),
        "primary_confusion": (
            "ALT1->ALT2 usually means confusion inside the front-slot pair. "
            "Those slots are populated by Artemis or Novum, and both support double-strength variants."
        ),
        "secondary_confusion": (
            "ALT3->ALT4 usually means confusion inside the back-slot pair. "
            "Those slots are populated by BestValue, PainAway, or Supermarket, and they do not carry double-strength variants."
        ),
        "competition_axes": [
            "premium/value brand positioning",
            "price versus side effects",
            "fast acting versus standard relief",
            "country-of-origin differentiation",
            "double-strength support only in ALT1/ALT2",
        ],
    },
    "membership_candidates": [
        "regular_user",
        "university_educated",
        "over_50",
        "attitude_quality",
        "attitude_ingredients",
        "attitude_patent",
        "attitude_dominance",
    ],
    "utility_candidates": [
        "__GENERIC_PRICE__",
        "__GENERIC_SIDE_EFFECTS__",
        "__GENERIC_SIDE_EFFECTS_LOG__",
        "__GENERIC_FAST_ACTING__",
        "__GENERIC_DOUBLE_STRENGTH__",
        "__GENERIC_STANDARD__",
        "__GENERIC_PREMIUM_BRAND__",
        "__GENERIC_VALUE_BRAND__",
        "__GENERIC_PREMIUM_X_FAST__",
        "__GENERIC_PREMIUM_X_SIDE_EFFECTS_LOG__",
        "__GENERIC_DOUBLE_X_REGULAR_USER__",
        "__GENERIC_FAST_X_ATTITUDE_QUALITY__",
        "__GENERIC_PRICE_X_ATTITUDE_DOMINANCE__",
        "__GENERIC_BRAND_ARTEMIS__",
        "__GENERIC_BRAND_NOVUM__",
        "__GENERIC_BRAND_BESTVALUE__",
        "__GENERIC_BRAND_PAINAWAY__",
        "__GENERIC_BRAND_SUPERMARKET__",
        "__GENERIC_PAIR_PRICE_ADV__",
        "__GENERIC_PAIR_SIDE_EFFECTS_ADV__",
        "__GENERIC_PAIR_PRICE_WIN__",
        "__GENERIC_PAIR_SIDE_EFFECTS_WIN__",
        "__GENERIC_OVERALL_PRICE_ADV__",
        "__GENERIC_OVERALL_SIDE_EFFECTS_ADV__",
        "__GENERIC_PRICE_RANK_BEST__",
        "__GENERIC_SIDE_EFFECTS_RANK_BEST__",
        "__GENERIC_CHEAPEST__",
        "__GENERIC_SAFEST__",
        "__GENERIC_HIST_BRAND_MATCH__",
        "__GENERIC_HIST_COUNTRY_MATCH__",
        "__GENERIC_HIST_CHAR_MATCH__",
        "__GENERIC_HIST_SLOT_GROUP_MATCH__",
        "__GENERIC_LAST_BRAND_MATCH__",
        "__GENERIC_LAST_COUNTRY_MATCH__",
        "__GENERIC_LAST_CHAR_MATCH__",
        "__GENERIC_HIST_PRICE_CLOSENESS__",
        "__GENERIC_HIST_SIDE_CLOSENESS__",
        "__GENERIC_COUNTRY_USA__",
        "__GENERIC_COUNTRY_DENMARK__",
        "__GENERIC_COUNTRY_SWITZERLAND__",
        "__GENERIC_COUNTRY_BRAZIL__",
        "__GENERIC_COUNTRY_INDIA__",
        "__GENERIC_COUNTRY_RUSSIA__",
    ],
}


ENERGY_CALIFORNIA_PROFILE: dict[str, Any] = {
    "name": "energy_california",
    "domain_text": "household electricity plan latent-class choice models",
    "alternatives": ["PLAN_A", "PLAN_B"],
    "alternative_tokens": ["PLAN_A", "PLAN_B", "GENERIC"],
    "membership_candidates": ["state"],
    "utility_candidates": [
        "__GENERIC_USD__",
        "__GENERIC_GAS__",
        "__GENERIC_NUC__",
        "__GENERIC_REN__",
        "__GENERIC_MDL__",
        "__GENERIC_MDH__",
    ],
}


ENERGY_US_MULTI_PROFILE: dict[str, Any] = {
    "name": "energy_us_multi",
    "domain_text": "household electricity plan latent-class choice models across U.S. states",
    "alternatives": ["PLAN_A", "PLAN_B"],
    "alternative_tokens": ["PLAN_A", "PLAN_B", "GENERIC"],
    "membership_candidates": ["state"],
    "utility_candidates": [
        "__GENERIC_USD__",
        "__GENERIC_GAS__",
        "__GENERIC_NUC__",
        "__GENERIC_REN__",
        "__GENERIC_MDL__",
        "__GENERIC_MDH__",
    ],
}


STOVES_PROFILE: dict[str, Any] = {
    "name": "stoves",
    "domain_text": "improved cookstove latent-class choice models",
    "alternatives": ["ALT1", "ALT2", "ALT3"],
    "alternative_tokens": ["ALT1", "ALT2", "ALT3", "GENERIC"],
    "flow_semantics": {
        "slot_note": (
            "ALT1 and ALT2 are improved stove offers, while ALT3 is the traditional stove/status-quo option."
        ),
        "primary_confusion": (
            "ALT1->ALT3 usually means the first improved stove fails to overcome status-quo pull."
        ),
        "secondary_confusion": (
            "ALT2->ALT3 usually means the second improved stove also loses to the traditional option."
        ),
        "competition_axes": [
            "purchase price versus status-quo inertia",
            "fuel savings versus adoption friction",
            "smoke reduction versus familiarity",
            "pot compatibility and cooking convenience",
            "heterogeneity by expenditure, patience, and risk attitude",
        ],
    },
    "membership_candidates": [
        "total_exp",
        "female_hh",
        "educhh",
        "mostpatient",
        "mostrisk",
    ],
    "utility_candidates": [
        "__GENERIC_PRICE__",
        "__GENERIC_FUEL__",
        "__GENERIC_SMOKE__",
        "__GENERIC_POTS__",
        "__GENERIC_TRAD__",
        "__GENERIC_PRICE_X_TOTAL_EXP__",
        "__GENERIC_SMOKE_X_FEMALE_HH__",
        "__GENERIC_TRAD_X_MOSTPATIENT__",
        "__GENERIC_FUEL_X_MOSTRISK__",
    ],
}


def get_dataset_profile(name: str) -> dict[str, Any]:
    key = (name or "swissmetro").strip().lower()
    if key in {"energy_us_multi", "energy-us-multi", "energy_multi_us"}:
        return dict(ENERGY_US_MULTI_PROFILE)
    if key in {"energy_california", "energy-ca", "energy_ca"}:
        return dict(ENERGY_CALIFORNIA_PROFILE)
    if key == "drug":
        return dict(DRUG_PROFILE)
    if key == "stoves":
        return dict(STOVES_PROFILE)
    if key == "car":
        return dict(CAR_PROFILE)
    if key == "fish":
        return dict(FISH_PROFILE)
    if key == "vaccine":
        return dict(VACCINE_PROFILE)
    return dict(SWISSMETRO_PROFILE)
