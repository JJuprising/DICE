from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from html import escape
from pathlib import Path
from typing import Sequence

from chatbots import ChatbotAPI, DeepSeekAPI, GPTSAPI, OllamaChatAPI

from .diagnostics import ErrorPattern, diagnostics_payload
from .spec import ModelSpec, UtilityTerm


@dataclass(slots=True)
class Proposal:
    operation: str
    alternative: str
    variable: str
    evidence_id: str
    rationale: str
    source: str


def make_chatbot(provider: str, model: str | None) -> ChatbotAPI | None:
    provider = provider.lower()
    if provider == "ollama":
        return OllamaChatAPI(model or "qwen3:8b")
    if provider == "deepseek":
        return DeepSeekAPI(model or "deepseek-chat")
    if provider == "gptsapi":
        return GPTSAPI(model or "gpt-4o-mini")
    return None


def propose_edit(
    spec: ModelSpec,
    patterns: Sequence[ErrorPattern],
    rejected_keys: set[tuple[str, str]],
    chatbot: ChatbotAPI | None,
    logger,
    round_id: int | None = None,
    trace_dir: str | Path | None = None,
) -> Proposal | None:
    allowed = sorted({p.variable for p in patterns})
    evidence_by_id = {p.evidence_id: p for p in patterns}
    payload = {
        "task": "dice_single_edit",
        "current_terms": [{"alternative": t.alternative, "variable": t.variable} for t in spec.utility_terms],
        "alternatives": spec.alternatives,
        "allowed_variables": allowed,
        "diagnostics": diagnostics_payload(list(patterns)),
        "rejected_edits": [{"alternative": a, "variable": v} for a, v in sorted(rejected_keys)],
        "required_json_schema": {
            "operation": "add_alt_interaction",
            "alternative": "one of alternatives",
            "variable": "must match the variable in the cited evidence_id",
            "evidence_id": "must be one diagnostics evidence_id",
            "rationale": "one short reason grounded in the cited diagnostic",
        },
        "instruction": (
            "Propose exactly one add_alt_interaction edit as JSON only. "
            "The evidence_id is mandatory and the alternative/variable must match that evidence."
        ),
    }
    if chatbot is not None and patterns:
        messages = [
            {
                "role": "system",
                "content": (
                    "You help discover interpretable latent-class choice models. "
                    "Return valid JSON only. Allowed operation: add_alt_interaction. "
                    "Use exactly one diagnostic pattern. The evidence_id field is mandatory. "
                    "The proposed alternative and variable must match the cited diagnostic."
                ),
            },
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        try:
            raw = chatbot.create(messages)
            logger.info("llm_raw_response=%s", raw.replace("\n", " ")[:1200])
            proposal = parse_proposal(raw)
            valid, reason = validate_proposal(proposal, spec, evidence_by_id, rejected_keys)
            safe_write_llm_trace(trace_dir, round_id, chatbot.model, messages, raw, valid, reason, proposal, logger)
            if valid and proposal is not None:
                proposal.source = chatbot.model
                return proposal
            logger.warning("llm_proposal_rejected reason=%s proposal=%s", reason, proposal)
        except Exception as exc:
            safe_write_llm_trace(trace_dir, round_id, chatbot.model, messages, "", False, f"exception: {exc}", None, logger)
            logger.warning("llm_proposal_failed=%s; fallback_to_heuristic=true", exc)
    return heuristic_proposal(spec, patterns, rejected_keys)


def parse_proposal(raw: str) -> Proposal | None:
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not match:
        return None
    obj = json.loads(match.group(0))
    if obj.get("operation") != "add_alt_interaction":
        return None
    alt = str(obj.get("alternative", "")).strip().upper()
    var = str(obj.get("variable", "")).strip()
    if not alt or not var:
        return None
    return Proposal(
        operation="add_alt_interaction",
        alternative=alt,
        variable=var,
        evidence_id=str(obj.get("evidence_id") or obj.get("diagnostic") or obj.get("evidence") or ""),
        rationale=str(obj.get("rationale") or ""),
        source="llm",
    )


def validate_proposal(
    proposal: Proposal | None,
    spec: ModelSpec,
    evidence_by_id: dict[str, ErrorPattern],
    rejected_keys: set[tuple[str, str]],
) -> tuple[bool, str]:
    if proposal is None:
        return False, "parse_failed"
    if proposal.alternative not in spec.alternatives:
        return False, "unknown_alternative"
    evidence = evidence_by_id.get(proposal.evidence_id)
    if evidence is None:
        return False, "missing_or_unknown_evidence_id"
    if proposal.alternative != evidence.alternative or proposal.variable != evidence.variable:
        return False, "proposal_does_not_match_evidence"
    if proposal_key(proposal) in rejected_keys:
        return False, "already_rejected"
    if spec.has_term(proposal.alternative, proposal.variable):
        return False, "term_already_exists"
    return True, "ok"


def heuristic_proposal(
    spec: ModelSpec, patterns: Sequence[ErrorPattern], rejected_keys: set[tuple[str, str]]
) -> Proposal | None:
    for pattern in patterns:
        key = (pattern.alternative, pattern.variable)
        if key in rejected_keys or spec.has_term(pattern.alternative, pattern.variable):
            continue
        return Proposal(
            operation="add_alt_interaction",
            alternative=pattern.alternative,
            variable=pattern.variable,
            evidence_id=pattern.evidence_id,
            rationale=pattern.description,
            source="heuristic",
        )
    return None


def proposal_key(proposal: Proposal) -> tuple[str, str]:
    return proposal.alternative, proposal.variable


def apply_proposal(spec: ModelSpec, proposal: Proposal) -> ModelSpec:
    name = f"{proposal.alternative.lower()}_{proposal.variable.lower()}"
    return spec.clone_with_term(UtilityTerm(name=name, alternative=proposal.alternative, variable=proposal.variable, class_specific=True))


def write_llm_trace(
    trace_dir: str | Path | None,
    round_id: int | None,
    model: str,
    messages: Sequence[dict],
    response: str,
    valid: bool,
    validation_reason: str,
    proposal: Proposal | None,
) -> None:
    if trace_dir is None:
        return
    out_dir = Path(trace_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rid = round_id if round_id is not None else 0
    path = out_dir / f"llm_round_{rid:03d}.html"
    proposal_text = json.dumps(asdict(proposal), ensure_ascii=False, indent=2) if proposal else "null"
    body = [
        "<!doctype html>",
        "<html><head><meta charset='utf-8'>",
        "<style>",
        "body{font-family:Segoe UI,Arial,sans-serif;line-height:1.45;margin:24px;max-width:1200px}",
        "pre{white-space:pre-wrap;background:#f6f8fa;border:1px solid #d0d7de;padding:12px;border-radius:6px}",
        ".ok{color:#116329}.bad{color:#a40e26}.meta{color:#57606a}",
        "</style></head><body>",
        f"<h1>LLM Trace Round {rid}</h1>",
        f"<p class='meta'><b>Model:</b> {escape(model)}</p>",
        f"<p><b>Validation:</b> <span class='{'ok' if valid else 'bad'}'>{escape(str(valid))}</span> "
        f"<span class='meta'>{escape(validation_reason)}</span></p>",
        "<h2>Messages</h2>",
    ]
    for idx, message in enumerate(messages, start=1):
        role = escape(str(message.get("role", "")))
        content = escape(str(message.get("content", "")))
        body.append(f"<h3>{idx}. {role}</h3><pre>{content}</pre>")
    body.extend(
        [
            "<h2>Raw Response</h2>",
            f"<pre>{escape(response)}</pre>",
            "<h2>Parsed Proposal</h2>",
            f"<pre>{escape(proposal_text)}</pre>",
            "</body></html>",
        ]
    )
    path.write_text("\n".join(body), encoding="utf-8")


def safe_write_llm_trace(
    trace_dir: str | Path | None,
    round_id: int | None,
    model: str,
    messages: Sequence[dict],
    response: str,
    valid: bool,
    validation_reason: str,
    proposal: Proposal | None,
    logger,
) -> None:
    try:
        write_llm_trace(trace_dir, round_id, model, messages, response, valid, validation_reason, proposal)
    except Exception as exc:  # pragma: no cover - diagnostic logging must never change model search
        logger.warning("llm_trace_write_failed=%s", exc)


def write_combined_llm_trace(trace_dir: str | Path, output_path: str | Path | None = None) -> Path | None:
    trace_dir = Path(trace_dir)
    if not trace_dir.exists():
        return None
    files = sorted(trace_dir.glob("llm_round_*.html"))
    if not files:
        return None
    output = Path(output_path) if output_path is not None else trace_dir.parent / "llm_prompt_response_log.html"
    sections = []
    for path in files:
        html = path.read_text(encoding="utf-8")
        title_match = re.search(r"<h1>(.*?)</h1>", html, flags=re.DOTALL)
        body_match = re.search(r"<body>(.*)</body>", html, flags=re.DOTALL)
        title = title_match.group(1) if title_match else path.stem
        body = body_match.group(1) if body_match else html
        body = re.sub(r"<h1>.*?</h1>", "", body, count=1, flags=re.DOTALL)
        sections.append(
            "\n".join(
                [
                    "<section class='round'>",
                    f"<h2>{title}</h2>",
                    f"<p><a href='llm_traces/{escape(path.name)}'>Open standalone trace</a></p>",
                    body,
                    "</section>",
                ]
            )
        )
    doc = [
        "<!doctype html>",
        "<html><head><meta charset='utf-8'>",
        "<title>LLM Prompt/Response Log</title>",
        "<style>",
        "body{font-family:Segoe UI,Arial,sans-serif;line-height:1.45;margin:24px;max-width:1280px}",
        "nav{position:sticky;top:0;background:white;border-bottom:1px solid #d0d7de;padding:8px 0;margin-bottom:16px}",
        "pre{white-space:pre-wrap;background:#f6f8fa;border:1px solid #d0d7de;padding:12px;border-radius:6px}",
        ".round{border-top:2px solid #d0d7de;padding-top:18px;margin-top:28px}",
        ".ok{color:#116329}.bad{color:#a40e26}.meta{color:#57606a}",
        "a{color:#0969da;text-decoration:none}",
        "</style></head><body>",
        "<h1>LLM Prompt/Response Log</h1>",
        f"<p class='meta'>Combined {len(files)} LLM trace file(s).</p>",
        "<nav>",
        " | ".join(f"<a href='#{path.stem}'>{path.stem}</a>" for path in files),
        "</nav>",
    ]
    for path, section in zip(files, sections):
        doc.append(f"<div id='{escape(path.stem)}'></div>")
        doc.append(section)
    doc.append("</body></html>")
    output.write_text("\n".join(doc), encoding="utf-8")
    return output
