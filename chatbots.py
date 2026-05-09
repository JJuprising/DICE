from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, List, Sequence
from urllib import error, request

import openai

@dataclass(slots=True)
class ChatMessage:
    role: str
    content: str

    def to_dict(self) -> dict:
        return {"role": self.role, "content": self.content}


class ChatbotAPI:
    """Provider-neutral chat adapter used by prompt-ready modules."""

    def __init__(self, model: str) -> None:
        self.model = model
        self.call_history: list[dict[str, Any]] = []
        self.last_usage: dict[str, int] | None = None
        self.last_elapsed_seconds: float | None = None
        self.last_call: dict[str, Any] | None = None

    def create(self, messages: Sequence[dict]) -> str:
        raise NotImplementedError

    def _record_call(
        self,
        *,
        messages: Sequence[dict],
        response_text: str,
        elapsed_seconds: float,
        usage: dict[str, int] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        prompt_tokens = int((usage or {}).get("prompt_tokens", 0) or 0)
        completion_tokens = int((usage or {}).get("completion_tokens", 0) or 0)
        total_tokens = int((usage or {}).get("total_tokens", prompt_tokens + completion_tokens) or 0)
        used_estimate = False
        if prompt_tokens <= 0 and completion_tokens <= 0 and total_tokens <= 0:
            prompt_tokens = estimate_prompt_tokens(messages)
            completion_tokens = estimate_tokens(response_text)
            total_tokens = prompt_tokens + completion_tokens
            used_estimate = True
        usage_payload = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        }
        record = {
            "model": self.model,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "elapsed_seconds": round(float(elapsed_seconds), 6),
            "used_estimate": used_estimate,
            "timestamp": time.time(),
        }
        if metadata:
            record.update(metadata)
        self.last_usage = usage_payload
        self.last_elapsed_seconds = float(elapsed_seconds)
        self.last_call = record
        self.call_history.append(record)


def estimate_tokens(text: str) -> int:
    stripped = str(text or "").strip()
    if not stripped:
        return 0
    return max(1, int(round(len(stripped) / 4)))


def estimate_prompt_tokens(messages: Sequence[dict]) -> int:
    total = 0
    for message in messages:
        total += estimate_tokens(str(message.get("content", ""))) + 4
    return total


def usage_from_openai_response(response: Any) -> dict[str, int] | None:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    if isinstance(usage, dict):
        prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
        completion_tokens = int(usage.get("completion_tokens", 0) or 0)
        total_tokens = int(usage.get("total_tokens", prompt_tokens + completion_tokens) or 0)
    else:
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        total_tokens = int(getattr(usage, "total_tokens", prompt_tokens + completion_tokens) or 0)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }


class MockChatbotAPI(ChatbotAPI):
    """Offline stub that returns structured JSON for prompt-ready demos."""

    def __init__(self, model: str = "mock-stage1") -> None:
        super().__init__(model)

    def _extract_task_name(self, prompt: str) -> str | None:
        task_match = re.search(r'"task_name"\s*:\s*"([^"]+)"', prompt)
        if task_match:
            return task_match.group(1).strip().lower()
        example_match = re.search(r'"task"\s*:\s*"([^"]+)"', prompt)
        if example_match:
            return example_match.group(1).strip().lower()
        return None


    def create(self, messages: Sequence[dict]) -> str:
        started = time.perf_counter()
        joined = "\n".join(str(message.get("content", "")) for message in messages)
        lowered = joined.lower()
        if "summarizer_group_planner" in lowered:
            response = self._mock_group_plan(joined)
        elif "summarizer_group_constructor" in lowered:
            response = self._mock_group_selection(joined)
        elif "mechanism_generator" in lowered:
            response = self._mock_mechanisms(joined)
        elif "prior_compiler" in lowered:
            response = self._mock_prior(joined)
        elif "symbolic_searcher" in lowered:
            response = self._mock_candidates(joined)
        else:
            response = json.dumps({"note": "mock adapter received an unknown prompt"}, ensure_ascii=False)
        self._record_call(messages=messages, response_text=response, elapsed_seconds=time.perf_counter() - started)
        return response

    def _mock_group_plan(self, prompt: str) -> str:
        if self._extract_task_name(prompt) == "vaccine":
            payload = {
                "grouping_columns": ["age", "income_below_median", "income_unknown"],
                "bucket_rules": {
                    "age": {"type": "bins", "bins": [39, 61], "labels": ["young", "middle", "old"]}
                },
                "max_groups": 4,
                "rationale": "Vaccination behaviour is often segmented by age and income confidence signals."
            }
        else:
            payload = {
                "grouping_columns": ["AGE", "MALE", "INCOME"],
                "bucket_rules": {},
                "max_groups": 4,
                "rationale": "Mode choice groups should reflect age, gender, and income as in Athena's original grouping scheme."
            }
        return json.dumps(payload, ensure_ascii=False)

    def _mock_group_selection(self, prompt: str) -> str:
        group_keys = re.findall(r'"group_key"\s*:\s*"([^"]+)"', prompt)
        selected = group_keys[:4]
        descriptions = {key: f"LLM-selected group built from {key}." for key in selected}
        payload = {
            "selected_group_keys": selected,
            "group_descriptions": descriptions,
            "rationale": "Keep the largest interpretable candidate groups from the proposed grouping scheme."
        }
        return json.dumps(payload, ensure_ascii=False)

    def _mock_mechanisms(self, prompt: str) -> str:
        if self._extract_task_name(prompt) == "vaccine":
            payload = {
                "mechanisms": [
                    {
                        "mechanism_id": "prompt_trust_risk",
                        "dominant_factors": ["trust_science", "vaccines_safe", "risk_covid_gt_vaccine"],
                        "secondary_factors": ["trust_government", "covid_is_dangerous"],
                        "plausible_tradeoffs": ["vaccine safety belief vs side-effect anxiety"],
                        "plausible_interactions": ["trust_science*vaccines_safe", "risk_covid_gt_vaccine*family_covid_exposure"],
                        "weak_factors": ["age"],
                        "interpretation": "High trust and perceived disease risk jointly increase booster uptake.",
                        "confidence": 0.8,
                    },
                    {
                        "mechanism_id": "prompt_public_signal",
                        "dominant_factors": ["trust_government", "attention_vaccine_news", "family_covid_exposure"],
                        "secondary_factors": ["trust_science", "covid_is_dangerous"],
                        "plausible_tradeoffs": ["public health signaling vs information fatigue"],
                        "plausible_interactions": ["attention_vaccine_news*trust_government"],
                        "weak_factors": ["age"],
                        "interpretation": "Institutional trust amplifies the effect of attention to vaccine information.",
                        "confidence": 0.71,
                    },
                    {
                        "mechanism_id": "prompt_caution_segment",
                        "dominant_factors": ["covid_is_dangerous", "family_covid_exposure", "age"],
                        "secondary_factors": ["risk_covid_gt_vaccine", "trust_science"],
                        "plausible_tradeoffs": ["protection urgency vs booster skepticism"],
                        "plausible_interactions": ["age*covid_is_dangerous", "family_covid_exposure*risk_covid_gt_vaccine"],
                        "weak_factors": ["trust_government"],
                        "interpretation": "Exposure and age create a prevention-oriented subgroup.",
                        "confidence": 0.66,
                    },
                ]
            }
        else:
            payload = {
                "mechanisms": [
                    {
                        "mechanism_id": "prompt_time_cost",
                        "dominant_factors": ["train_time", "car_time", "metro_time", "train_cost", "car_cost", "metro_cost"],
                        "secondary_factors": ["income"],
                        "plausible_tradeoffs": ["time savings vs travel cost"],
                        "plausible_interactions": ["income*car_cost", "ga_pass*train_cost"],
                        "weak_factors": ["age"],
                        "interpretation": "The group compares generalized time and cost across modes.",
                        "confidence": 0.81,
                    },
                    {
                        "mechanism_id": "prompt_pass_convenience",
                        "dominant_factors": ["ga_pass", "train_time", "metro_time"],
                        "secondary_factors": ["luggage", "first_class"],
                        "plausible_tradeoffs": ["pass convenience vs luggage burden"],
                        "plausible_interactions": ["ga_pass*train_time", "luggage*car_time"],
                        "weak_factors": ["age"],
                        "interpretation": "Transit pass ownership shifts public transport utilities upward.",
                        "confidence": 0.74,
                    },
                    {
                        "mechanism_id": "prompt_status_comfort",
                        "dominant_factors": ["first_class", "income", "train_time"],
                        "secondary_factors": ["car_time", "luggage"],
                        "plausible_tradeoffs": ["comfort/status vs directness"],
                        "plausible_interactions": ["income*first_class", "first_class*train_time"],
                        "weak_factors": ["metro_cost"],
                        "interpretation": "Higher-income travelers may pay for comfort when train time stays competitive.",
                        "confidence": 0.64,
                    },
                ]
            }
        return json.dumps(payload, ensure_ascii=False)

    def _mock_prior(self, prompt: str) -> str:
        if self._extract_task_name(prompt) == "vaccine":
            payload = {
                "variable_prior": {
                    "trust_science": 1.0,
                    "vaccines_safe": 1.0,
                    "risk_covid_gt_vaccine": 0.9,
                    "trust_government": 0.65,
                    "covid_is_dangerous": 0.65,
                    "family_covid_exposure": 0.45,
                    "attention_vaccine_news": 0.4,
                    "age": 0.15,
                },
                "interaction_prior": {
                    "trust_science*vaccines_safe": 0.85,
                    "risk_covid_gt_vaccine*family_covid_exposure": 0.8,
                },
                "operator_prior": {"+": 1.0, "-": 0.95, "*": 0.8, "min": 0.35},
                "sign_prior": {
                    "trust_government": "+",
                    "trust_science": "+",
                    "vaccines_safe": "+",
                    "covid_is_dangerous": "+",
                    "risk_covid_gt_vaccine": "+",
                    "family_covid_exposure": "+",
                    "attention_vaccine_news": "+",
                    "age": "+/-",
                },
                "forbidden_terms": ["constant_only", "duplicate_term", "choice_label_as_variable"],
                "search_note": "Bias search toward trust, safety, and disease-risk terms.",
            }
        else:
            payload = {
                "variable_prior": {
                    "train_time": 1.0,
                    "car_time": 1.0,
                    "metro_time": 1.0,
                    "train_cost": 1.0,
                    "car_cost": 1.0,
                    "metro_cost": 1.0,
                    "income": 0.65,
                    "ga_pass": 0.65,
                    "first_class": 0.45,
                    "luggage": 0.15,
                    "age": 0.15,
                },
                "interaction_prior": {
                    "income*car_cost": 0.85,
                    "ga_pass*train_cost": 0.8,
                },
                "operator_prior": {"+": 1.0, "-": 0.95, "*": 0.8, "min": 0.35},
                "sign_prior": {
                    "train_time": "-",
                    "car_time": "-",
                    "metro_time": "-",
                    "train_cost": "-",
                    "car_cost": "-",
                    "metro_cost": "-",
                    "ga_pass": "+",
                    "first_class": "+",
                    "income": "+/-",
                    "luggage": "-",
                    "age": "+/-",
                },
                "forbidden_terms": ["constant_only", "duplicate_term", "choice_label_as_variable"],
                "search_note": "Bias search toward generalized time-cost tradeoffs.",
            }
        return json.dumps(payload, ensure_ascii=False)

    def _mock_candidates(self, prompt: str) -> str:
        if self._extract_task_name(prompt) == "vaccine":
            payload = {
                "candidates": [
                    {
                        "formula_triplet": [
                            "-K*trust_science + C",
                            "K*trust_science + K*risk_covid_gt_vaccine + C",
                            "K*vaccines_safe + K*risk_covid_gt_vaccine + C"
                        ],
                        "rationale": "Uses high-prior trust and risk terms with a simple booster utility.",
                    },
                    {
                        "formula_triplet": [
                            "C",
                            "K*trust_government + K*family_covid_exposure + C",
                            "K*trust_government + K*family_covid_exposure + K*attention_vaccine_news + C"
                        ],
                        "rationale": "Focuses on public signal effects and keeps the baseline option simple.",
                    },
                    {
                        "formula_triplet": [
                            "-K*age + C",
                            "K*age + K*family_covid_exposure + C",
                            "K*covid_is_dangerous + K*family_covid_exposure + C"
                        ],
                        "rationale": "Captures age-exposure segmentation with low complexity.",
                    }
                ]
            }
        else:
            payload = {
                "candidates": [
                    {
                        "formula_triplet": [
                            "-K*train_time - K*train_cost + K*first_class + C",
                            "-K*car_time - K*car_cost + K*income + C",
                            "C"
                        ],
                        "rationale": "Generalized cost formulation with a premium-train comfort term.",
                    },
                    {
                        "formula_triplet": [
                            "-K*train_time - K*train_cost + K*ga_pass + C",
                            "-K*car_time - K*car_cost + K*income + C",
                            "-K*metro_time - K*metro_cost + K*ga_pass + C"
                        ],
                        "rationale": "Symmetric time-cost utility with pass effects on public transport.",
                    },
                    {
                        "formula_triplet": [
                            "-K*train_time - K*train_cost + K*ga_pass*train_time + C",
                            "-K*car_time - K*car_cost + C",
                            "-K*metro_time - K*metro_cost + K*first_class + C"
                        ],
                        "rationale": "Adds one interaction while keeping choice-specific structures interpretable.",
                    }
                ]
            }
        return json.dumps(payload, ensure_ascii=False)


class OpenAIChatCompletionAPI(ChatbotAPI):
    def __init__(self, model: str = "gpt-4o-mini") -> None:
        super().__init__(model)
        self._client = None

    def create(self, messages: Sequence[dict]) -> str:
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("openai package is required for OpenAIChatCompletionAPI") from exc

        if self._client is None:
            self._client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        started = time.perf_counter()
        response = self._client.chat.completions.create(model=self.model, messages=list(messages))
        content = response.choices[0].message.content or ""
        self._record_call(
            messages=messages,
            response_text=content,
            elapsed_seconds=time.perf_counter() - started,
            usage=usage_from_openai_response(response),
        )
        return content


class OllamaChatAPI(ChatbotAPI):
    def __init__(self, model: str = "qwen3:8b") -> None:
        super().__init__(model)

    def create(self, messages: Sequence[dict]) -> str:
        started = time.perf_counter()
        payload = json.dumps({"model": self.model, "messages": list(messages), "stream": False}).encode("utf-8")
        req = request.Request("http://localhost:11434/api/chat", data=payload, headers={"Content-Type": "application/json"})
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                with request.urlopen(req, timeout=60) as resp:  # nosec B310
                    body = json.loads(resp.read().decode("utf-8"))
                break
            except error.HTTPError as exc:
                last_exc = exc
                if exc.code not in {502, 503, 504} or attempt == 3:
                    raise
            except (error.URLError, TimeoutError) as exc:
                last_exc = exc
                if attempt == 3:
                    raise
            time.sleep(min(2 ** attempt, 8))
        else:  # pragma: no cover
            if last_exc is not None:
                raise last_exc
            raise RuntimeError("Ollama request failed without an exception")
        content = body.get("message", {}).get("content", "")
        think_pattern = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
        cleaned = think_pattern.sub("", content).strip()
        self._record_call(
            messages=messages,
            response_text=cleaned,
            elapsed_seconds=time.perf_counter() - started,
            usage={
                "prompt_tokens": int(body.get("prompt_eval_count", 0) or 0),
                "completion_tokens": int(body.get("eval_count", 0) or 0),
                "total_tokens": int((body.get("prompt_eval_count", 0) or 0) + (body.get("eval_count", 0) or 0)),
            },
        )
        return cleaned
    
class DeepSeekAPI(ChatbotAPI):
    def __init__(self, model: str = "deepseek-chat") -> None:
        super().__init__(model)
        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise RuntimeError("DEEPSEEK_API_KEY is not set. Set it to your DeepSeek API key before using provider=deepseek.")
        try:
            api_key.encode("ascii")
        except UnicodeEncodeError as exc:
            raise RuntimeError(
                "DEEPSEEK_API_KEY contains non-ASCII characters. "
                "Do not keep a placeholder such as Chinese text in the environment variable; "
                "set it to the real DeepSeek key, e.g. sk-..."
            ) from exc
        if "api_key" in api_key.lower() or "your" in api_key.lower():
            raise RuntimeError("DEEPSEEK_API_KEY still looks like a placeholder. Set it to the real DeepSeek key, e.g. sk-...")
        client = openai.OpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com",
        )
        self.chatbot = client.chat.completions

    def create(self, messages: List[dict]) -> str:
        started = time.perf_counter()
        response = self.chatbot.create(model=self.model, messages=messages)
        content = response.choices[0].message.content
        think_pattern = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
        cleaned = think_pattern.sub("", content).strip()
        self._record_call(
            messages=messages,
            response_text=cleaned,
            elapsed_seconds=time.perf_counter() - started,
            usage=usage_from_openai_response(response),
        )
        return cleaned


class GPTSAPI(ChatbotAPI):
    def __init__(self, model: str = "gpt-4o-mini") -> None:
        super().__init__(model)
        api_key = os.getenv("GPTSAPI_API_KEY")
        if not api_key:
            raise RuntimeError("GPTSAPI_API_KEY is not set. Set it to your GPTSAPI key before using provider=gptsapi.")
        try:
            api_key.encode("ascii")
        except UnicodeEncodeError as exc:
            raise RuntimeError(
                "GPTSAPI_API_KEY contains non-ASCII characters. "
                "Do not keep a placeholder such as Chinese text in the environment variable; "
                "set it to the real GPTSAPI key."
            ) from exc
        if "api_key" in api_key.lower() or "your" in api_key.lower():
            raise RuntimeError("GPTSAPI_API_KEY still looks like a placeholder. Set it to the real GPTSAPI key.")
        client = openai.OpenAI(
            api_key=api_key,
            base_url="https://api.gptsapi.net/v1",
        )
        self.chatbot = client.chat.completions

    def create(self, messages: List[dict]) -> str:
        started = time.perf_counter()
        response = self.chatbot.create(model=self.model, messages=messages)
        content = response.choices[0].message.content
        think_pattern = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
        cleaned = think_pattern.sub("", content).strip()
        self._record_call(
            messages=messages,
            response_text=cleaned,
            elapsed_seconds=time.perf_counter() - started,
            usage=usage_from_openai_response(response),
        )
        return cleaned
__all__ = [
    "ChatMessage",
    "ChatbotAPI",
    "MockChatbotAPI",
    "OpenAIChatCompletionAPI",
    "OllamaChatAPI",
    "DeepSeekAPI",
    "GPTSAPI",
]
