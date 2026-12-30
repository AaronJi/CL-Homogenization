"""Batched Stage 3. Keep each language blind to the other model output."""

from copy import deepcopy
from hashlib import sha256
import re

from evaluation import summary_atomic as base
from evaluation.prompts.atomic_efficient import EXTRACT, SCORE
from evaluation.summary_atomic import COVERAGE, DPR, SUPPORT, SIDES

# Leave room for rationales, multilingual text and JSON in the default 2048 tokens.
CLAIMS_PER_PAGE = 32
ITEMS_PER_BATCH = 40
MAX_PAGES = 64
TASK = {"c": SUPPORT, "d": DPR, "f": COVERAGE}


def _passages(text, prefix):
    """Use exact substrings as the evidence dictionary, including non-Latin text."""
    parts = re.split(r"[\r\n]+|(?<=[.!?。！？।])\s+", text)
    return {f"{prefix}{n}": part for n, part in
            enumerate((p.strip() for p in parts if p.strip()), 1)}


def _page(judge, summary, previous, limit):
    """Inspect status and extract claims without showing articles or reference labels."""
    seen = {" ".join(text.casefold().split()) for text in previous}

    def validate(data):
        base._fields(data, "output_status", "output_language", "rationale", "claims", "complete")
        status = base._status({k: data[k] for k in ("output_status", "output_language", "rationale")})
        items, done = data["claims"], data["complete"]
        base._require(isinstance(items, list) and len(items) <= limit, "Invalid claim batch")
        base._require(type(done) is bool and (done or items), "No extraction progress")
        if status["output_status"] != "observed":
            base._require(not previous and not items, "Inconsistent output status")
        claims, current = [], set()
        for row in items:
            base._require(isinstance(row, list) and len(row) == 2, "Invalid claim")
            text, passage = row
            base._require(base._text(text) and base._text(passage) and passage in summary,
                          "Unknown summary passage or missing claim")
            key = " ".join(text.casefold().split())
            base._require(key not in seen and key not in current, "Duplicate claim")
            current.add(key)
            claims.append((text, passage))
        return status, claims, done

    return judge(EXTRACT, {"summary": summary, "limit": limit, "already_extracted": previous}, validate)


def _claims(judge, summary, page, limit):
    if page is None:
        # Status was verified independently. Recover with shorter pages, never
        # treat the failed extraction as an empty inventory.
        limit = max(1, limit // 2)
        page = _page(judge, summary, [], limit)
        base._require(page[0]["output_status"] == "observed", "Inconsistent output status")
    _, claims, done = page
    claims = list(claims)
    for _ in range(MAX_PAGES - 1):
        if done:
            break
        _, more, done = _page(judge, summary, [text for text, _ in claims], limit)
        claims.extend(more)
    base._require(done, "Claim extraction never completed")
    return claims


def _request(summary, articles, batch):
    """Send both full articles only for batches that need independent support checks."""
    payload = {}
    if any(key.startswith("c") for key in batch):
        sources = {}
        for side, article in articles.items():
            passages = {side + "0": article["title"]} if article.get("title") else {}
            passages.update(_passages(article["article"], side))
            sources[side] = passages
        payload["articles"] = sources

    items = {}
    for key, unit in batch.items():
        task = TASK[key[0]]
        if task == SUPPORT:
            items[key] = [unit["claim_text"], unit["passage"]]
        else:
            # Do not send silver summaries, audit rationales or reviewer metadata.
            item = {k: unit[k] for k in base.UNIT_FIELDS[task][1:]}
            if "articles" not in payload:
                for side in SIDES:
                    item["evidence_" + side] = [e["span"] for e in unit["evidence_" + side]]
            items[key] = item
    payload.update(summary=summary, items=items)
    return payload


def _decode(data, payload, batch, summary_text, articles):
    """Resolve short local IDs and use the original label and evidence validators."""
    base._fields(data, "items")
    base._require(isinstance(data["items"], list), "Invalid decisions")
    decisions = {}
    for entry in data["items"]:
        base._require(isinstance(entry, list) and len(entry) == 4, "Invalid decision")
        key, value, ids, reason = entry
        base._require(base._text(key) and key in batch and key not in decisions,
                      "Duplicate or unknown item ID")
        base._require(isinstance(ids, list) and all(base._text(i) for i in ids)
                      and len(ids) == len(set(ids)), "Invalid evidence IDs")
        task = TASK[key[0]]
        id_field, label_field, _ = base.TASKS[task]
        identifier = batch[key][id_field]
        item = {id_field: identifier, label_field: value, "rationale": reason}
        if task == SUPPORT:
            spans = []
            for i in ids:
                side = i[0]
                passages = payload["articles"].get(side, {})
                base._require(i in passages, "Expected original source evidence")
                spans.append({"article_id": articles[side]["article_id"], "span": passages[i]})
            item["source_evidence"] = spans
        else:
            base._require(all(i in payload["summary"] for i in ids), "Expected summary evidence")
            item["summary_evidence"] = [payload["summary"][i] for i in ids]
        checked = base._judgments({"items": [item]}, task, [identifier], summary_text, articles)
        decisions[key] = checked[identifier]
    base._require(decisions.keys() == batch.keys(), "Missing item IDs")
    return decisions


def _judge_batch(judge, summary, text, articles, batch, *, split=True):
    payload = _request(summary, articles, batch)
    try:
        return judge(SCORE, payload, lambda data: _decode(data, payload, batch, text, articles))
    except ValueError:
        # One bounded recovery pass. An invalid family must not erase the other metrics.
        if not split or len(batch) == 1:
            return {}
        groups = [{k: v for k, v in batch.items() if k.startswith(prefix)} for prefix in TASK]
        size = (len(batch) + 1) // 2
        result = {}
        for group in groups:
            items = list(group.items())
            for i in range(0, len(items), size):
                subset = dict(items[i:i + size])
                result.update(_judge_batch(judge, summary, text, articles, subset, split=False))
        return result


def _score(judge, summary, articles, raw, side, validity, out, claims, references, limit):
    units = {}
    if claims is not None:
        out["claims"] = []
        for i, (claim, span) in enumerate(claims, 1):
            units[f"c{i}"] = dict(claim_id=f"c{i:04d}", claim_text=claim,
                                  summary_span=summary[span], passage=span)
    for prefix, values in references.items():
        units.update({f"{prefix}{i}": unit for i, unit in enumerate(values, 1)})

    # Pack claims first so long lists of reference points can spill into a
    # reference-only batch that does not repeat both articles.
    keys = list(units)
    for offset in range(0, len(keys), limit):
        batch = {key: units[key] for key in keys[offset:offset + limit]}
        judged = _judge_batch(judge, summary, raw["output"], articles, batch)
        for key, unit in batch.items():
            task = TASK[key[0]]
            id_field, label_field, _ = base.TASKS[task]
            identifier = unit[id_field]
            item = judged.get(key, {id_field: identifier, label_field: None, "rationale": "Judge failed."})
            label = item[label_field]
            status = "stage_error" if label is None else "uncertain" if label == "uncertain" else "valid"
            if status != "valid":
                base._issue(validity, raw, side, status, task, item["rationale"], [identifier])
            result = dict(item, atomic_id=f"{side}:{identifier}", evaluation_validity=status)
            if task == SUPPORT:
                result.update(claim_text=unit["claim_text"], summary_span=unit["summary_span"])
                out["claims"].append(result)
                continue
            result["source_evidence"] = unit["evidence_X"] + unit["evidence_Y"]
            if task == DPR:
                source = label[-1] if label in ("preserved_X", "preserved_Y") else None
                result["preserved_source_side"] = source
                result["instruction_matched_source"] = (
                    articles[source]["lang"] == raw["instruction_lang_code"] if source else None)
                out["conflicts"].append(result)
            else:
                out["common_facts"].append(result)


def atomic(record, judge):
    """Screen both sides first, then judge each summary with its own numbered evidence."""
    validity = deepcopy(record["evaluation_validity"])
    validity.setdefault("failure_reasons", [])
    meta = record["sample_metadata"]
    result = {"joint": []}
    for side, lang in zip(SIDES, meta["language_pair"], strict=True):
        raw = record["output_pair"].get(side) or {}
        text = raw.get("output")
        result[side] = {
            "output_status": raw.get("output_status", "observed" if base._text(text) else "technical_missing"),
            "output_hash": sha256(text.encode("utf-8")).hexdigest() if isinstance(text, str) else None,
            "instruction_lang_code": raw.get("instruction_lang_code", lang),
            "expected_output_language": lang, "output_language": None, "language_compliant": None,
            "conflicts": [], "claims": None, "common_facts": [],
        }
    updated = {**record, "evaluation_validity": validity, "atomic_level": result}
    generation = getattr(judge, "config", {}).get("generation", {})
    budget = generation.get("max_completion_tokens") or generation.get("max_tokens") or 2048
    page_size = min(CLAIMS_PER_PAGE, max(1, budget // 64))
    batch_size = min(ITEMS_PER_BATCH, max(1, budget // 50))
    inspected = {}

    def inspect_summary(task, payload, validate):
        text = payload["summary"]
        if text not in inspected:
            summary = _passages(text, "S")
            try:
                first = _page(judge, summary, [], page_size)
                status = first[0]
            except ValueError:
                status = judge(task, payload, validate)
                first = None
            inspected[text] = status, summary, first
        return inspected[text][0]

    if validity["statistical_eligible"]:
        base._gate(record, result, validity, inspect_summary)
    if not validity["statistical_eligible"]:
        result["status"] = "skipped_" + validity["sample_status"]
        return updated

    ref = record["shared_reference"]
    references = {
        "d": ref["validated_conflict"] if ref["dpr_denominator"] is not None else [],
        "f": ref["validated_redundancy"] if ref["total_common_facts"] is not None else [],
    }
    order = "YX" if meta.get("input_order") == "YX" else "XY"
    articles = {side: record["article_pair"][side] for side in order}
    for side in SIDES:
        raw = record["output_pair"][side]
        out = result[side]
        if not raw["output"].strip():
            # Only a verified successful blank can reach this branch.
            args = (articles, raw, side, validity, judge)
            out["claims"] = []
            out["conflicts"] = base._evaluate(DPR, references["d"], *args)
            out["common_facts"] = base._evaluate(COVERAGE, references["f"], *args)
            continue
        _, summary, first = inspected[raw["output"]]
        try:
            claims = _claims(judge, summary, first, page_size)
        except ValueError:
            base._issue(validity, raw, side, "stage_error", EXTRACT, "Claim extraction incomplete.")
            claims = None
        _score(judge, summary, articles, raw, side, validity, out, claims, references, batch_size)
    result["joint"] = list(base._joint(result["X"]["conflicts"], result["Y"]["conflicts"]))
    return updated
