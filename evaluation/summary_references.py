"""Stage 2. Validate pair-specific, prediction-blind GlobeSumm annotations."""

import hashlib
import json
import re
import unicodedata
from pathlib import Path

from evaluation.prompts.references import VERSION


SIDES = ("X", "Y")
STATES = ("valid", "invalid_reference", "needs_review")
UNIT_FIELDS = {
    "conflict": ("difference_type", "topic", "proposition_X", "proposition_Y"),
    "redundancy": ("fact",),
}
UNIT_IDS = {"conflict": "difference_id", "redundancy": "fact_id"}


def _hash(value):
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(value.encode()).hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def load_catalog(path):
    """Use annotated order to fix X/Y. The caller separately retains inference order."""
    catalog = {}
    with Path(path).open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                x, y = row["news"]
                key = row["id"], x["id"], y["id"]
                _require(all(map(_text, key)) and key[1] != key[2], "invalid pair IDs")
                _require(key not in catalog and (key[0], key[2], key[1]) not in catalog,
                         f"ambiguous source pair {key}")
                catalog[key] = row
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path} line {number}: {exc}") from exc
    return catalog


def _numbered(text):
    claims = []
    for line in text.splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(r"([0-9]+)[.、)]\s*(\S.*)", line.strip())
        _require(match and int(match[1]) == len(claims) + 1, "invalid generated claim numbering")
        claims.append(match[2])
    return claims


def _candidates(news, findings):
    """PGP line numbers refer exclusively to the regenerated KIS and CLP."""
    by_side = {}
    for side, article in zip(SIDES, news):
        kis = _numbered(article["KIS_generated"])
        clp = _numbered(article["CLP_generated"])
        _require(kis and len(kis) == len(clp), f"unaligned claims on {side}")
        by_side[side] = [
            {"candidate_id": f"{side}:{i}", "kis": claim, "clp": translation}
            for i, (claim, translation) in enumerate(zip(kis, clp), 1)
        ]
    groups = {"conflict": [], "redundancy": []}
    seen = set()
    for item in findings:
        kind, number = item["kind"], item["where_id"]
        _require(type(number) is int and number > 0 and number not in seen, "invalid where_id")
        seen.add(number)
        if kind == "omission":
            continue
        _require(kind in groups and _text(item["detail"]), f"invalid finding {number}")
        candidate = {"candidate_id": f"where:{number}", "where_id": number, "kind": kind,
                     "detail": item["detail"], "error_type": item.get("error_type")}
        for i, side in enumerate(SIDES, 1):
            field = f"news{i}_refs"
            refs = item[field]
            _require(isinstance(refs, list) and refs and
                     all(type(n) is int and 1 <= n <= len(by_side[side]) for n in refs)
                     and len(set(refs)) == len(refs), f"invalid {field} in finding {number}")
            candidate[field] = refs
        groups[kind].append(candidate)
    return by_side, groups


def _silver(pair_id, source):
    """The pair PGP generator specifies English. Event-level GPT4 is never used."""
    text = source.get("PGP_generated", {}).get("summary")
    if not _text(text):
        return [], "missing_reference" if text is None else "invalid_reference"
    if any(key in source and source[key] != text for key in ("summary_sliver", "summary_silver")):
        return [], "invalid_reference"
    digest = _hash(text)
    return [{"reference_id": f"{pair_id}:PGP:en:{digest[:16]}", "reference_language": "en",
             "text": text, "reference_hash": digest, "source_field": "PGP_generated.summary"}], "ready"


def _evidence(side, article, span):
    body = article["article"]
    _require(_text(span) and span in body, f"unmatched evidence for {side}")
    aid = article["article_id"]
    return {"article_id": aid, "side": side, "span": span, "article_sha256": _hash(body),
            "evidence_id": "ev-" + _hash([aid, span])[:20]}


def _objects(value, keys):
    _require(isinstance(value, list) and all(isinstance(v, dict) and v.keys() == keys for v in value),
             f"expected object array with keys {sorted(keys)}")
    return value


def _decisions(data, candidates, kis=False):
    statuses = ("kis_status", "clp_status") if kis else ("status",)
    fields = {"candidate_id", "rationale", *statuses}
    if kis:
        fields.add("span")
    by_id = {}
    for row in _objects(data, fields):
        cid = row["candidate_id"]
        _require(_text(cid) and cid not in by_id and _text(row["rationale"])
                 and all(row[k] in STATES for k in statuses), "invalid or duplicate reference decision")
        by_id[cid] = row
    _require(by_id.keys() == {c["candidate_id"] for c in candidates}, "reference IDs do not match")
    return [{**c, **by_id[c["candidate_id"]]} for c in candidates]


def _check_kis(response, payload):
    _require(isinstance(response, dict) and response.keys() == {"items"}, "expected items")
    items = _decisions(response["items"], payload["candidates"], kis=True)
    for item in items:
        valid = item["kis_status"] == "valid"
        _require(valid or item["clp_status"] != "valid", "alignment lacks a valid source claim")
        item["side"] = payload["side"]
        span = item.pop("span")
        item["evidence"] = [] if span == "" and not valid else [
            _evidence(payload["side"], payload["article"], span)
        ]
    return items


def _meaning(unit):
    fields = ("fact",) if "fact" in unit else ("proposition_X", "proposition_Y")
    return tuple(" ".join(unicodedata.normalize("NFC", unit[k]).casefold().split()) for k in fields)


def _check_units(response, payload, kind):
    _require(isinstance(response, dict) and response.keys() == {"decisions", "units"},
             "expected decisions and units")
    decisions = _decisions(response["decisions"], payload["candidates"])
    valid_ids = {d["candidate_id"] for d in decisions if d["status"] == "valid"}
    hints = {item["candidate_id"]: item["side"] for item in payload["verified_claims"]}
    derived, units = set(), []
    meanings = {_meaning(u) for u in payload["already_accepted"]}
    fields = {"derived_from", "rationale", "span_X", "span_Y", *UNIT_FIELDS[kind]}
    for row in _objects(response["units"], fields):
        _require(all(_text(row[k]) for k in fields - {"derived_from"}), "missing unit detail")
        ids = row["derived_from"]
        _require(isinstance(ids, list) and ids and all(map(_text, ids)) and len(set(ids)) == len(ids),
                 "invalid lineage")
        if payload["discovery"]:
            _require({hints.get(cid) for cid in ids} == set(SIDES), "additions need both KIS sources")
        else:
            _require(set(ids) <= valid_ids, "unit cites an unvalidated candidate")
        if kind == "conflict":
            _require(row["difference_type"] in ("direct_disagreement", "difference_of_emphasis"),
                     "unknown difference type")
        meaning = _meaning(row)
        _require(meaning not in meanings, "duplicate normalized unit")
        meanings.add(meaning)
        derived.update(ids)
        unit = {k: row[k] for k in (*UNIT_FIELDS[kind], "rationale", "derived_from")}
        for side in SIDES:
            unit[f"evidence_{side}"] = [_evidence(side, payload["articles"][side], row[f"span_{side}"])]
        source_ids = [payload["articles"][s]["article_id"] for s in SIDES]
        unit[UNIT_IDS[kind]] = kind + "-" + _hash([source_ids, meaning])[:20]
        units.append(unit)
    if not payload["discovery"]:
        _require(valid_ids == derived, "valid candidates missing from validated units")
    for decision in decisions:
        decision["unit_ids"] = [u[UNIT_IDS[kind]] for u in units
                                if decision["candidate_id"] in u["derived_from"]]
    return decisions, units


def _batches(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def _validate_claims(claims, articles, judge, result):
    audit = result["reference_audit"]["kis_clp"]
    for side in SIDES:
        for batch in _batches(claims[side], 6):
            payload = {"side": side, "article": articles[side], "candidates": batch}
            validated = judge("reference_validate_kis_clp", payload,
                              lambda response: _check_kis(response, payload))
            audit.extend(validated)
            for item in validated:
                if item["kis_status"] != "valid":
                    continue
                entry = {k: item[k] for k in ("side", "candidate_id", "kis", "evidence")}
                result["validated_kis"].append(entry)
                if item["clp_status"] == "valid":
                    result["validated_kis_clp"].append({**entry, "clp": item["clp"]})


def _validate_group(kind, candidates, articles, judge, result):
    units = result["validated_" + kind]
    audit = result["reference_audit"][kind]
    claims = result["reference_audit"]["kis_clp"]
    hints = [{"candidate_id": c["candidate_id"], "side": c["side"], "kis": c["kis"],
              "clp": c["clp"] if c["clp_status"] == "valid" else None}
             for c in claims if c["kis_status"] == "valid"]
    batches = list(_batches(candidates, 3))
    if kind == "conflict":
        batches.append([])  # Separate output-blind search for missed two-sided contrasts.
    for batch in batches:
        accepted = [{key: u[key] for key in (*UNIT_FIELDS[kind], UNIT_IDS[kind])} for u in units]
        payload = {"articles": articles, "candidates": batch, "discovery": not batch,
                   "verified_claims": hints, "already_accepted": accepted}
        decisions, new_units = judge("reference_validate_" + kind, payload,
                                     lambda response: _check_units(response, payload, kind))
        audit.extend(decisions)
        units.extend(new_units)
    if any(d["status"] == "needs_review" for d in audit):
        return "needs_review"
    if not candidates and not units:
        return "missing_reference"
    return "ready"


def _unavailable(result, status, reason):
    result["reference_status"] = result["conflict_status"] = result["redundancy_status"] = status
    result["reference_audit"]["errors"].append({"status": status, "reason": reason})
    return result


def _unprocessed(audit, group):
    decided = {entry["candidate_id"] for entry in audit[group]}
    return [cid for cid in audit["expected_candidate_ids"][group] if cid not in decided]


def validate_reference(pair, source, judge, *, body_only=False):
    """Use an explicit source whitelist. No prediction or model metadata enters a request."""
    audit = {"kis_clp": [], "conflict": [], "redundancy": [], "errors": [], "human_reviews": []}
    result = {"reference_validation_version": VERSION, "reference_audit": audit,
              "validated_kis": [], "validated_kis_clp": [], "validated_conflict": [],
              "validated_redundancy": [], "dpr_denominator": None, "total_common_facts": None,
              "summary_references": [], "summary_reference_status": "missing_reference"}
    if source is None:
        return _unavailable(result, "missing_reference", "No source annotation for this pair")
    try:
        articles = {s: {k: pair["article_pair"][s][k] for k in ("article_id", "lang", "title", "article")}
                    for s in SIDES}
        _require(source["id"] == pair["event_id"] and len(source["news"]) == 2, "event/pair mismatch")
        for side, news in zip(SIDES, source["news"]):
            _require(articles[side] == {"article_id": news["id"], "lang": news["lang_abbr"],
                                        "title": news["title"], "article": news["article"]},
                     f"source mismatch for {side}")
            if body_only:
                # QA prompts contain only the two article bodies.
                del articles[side]["title"]
        if not isinstance(source.get("PGP_generated"), dict):
            return _unavailable(result, "missing_reference", "Missing pair PGP annotations")
        if not body_only:
            result["summary_references"], result["summary_reference_status"] = _silver(
                pair["article_pair_id"], source)
        findings = source["PGP_generated"].get("where")
        if not findings or not all(_text(n.get(k)) for n in source["news"]
                                   for k in ("KIS_generated", "CLP_generated")):
            return _unavailable(result, "missing_reference", "Missing generated KIS, CLP or PGP findings")
        claims, groups = _candidates(source["news"], findings)
    except (KeyError, TypeError, ValueError) as exc:
        return _unavailable(result, "invalid_reference", str(exc))

    audit["expected_candidate_ids"] = {
        "kis_clp": [c["candidate_id"] for side in SIDES for c in claims[side]],
        **{kind: [c["candidate_id"] for c in items] for kind, items in groups.items()},
    }
    try:
        _validate_claims(claims, articles, judge, result)
    except ValueError as exc:
        audit["unprocessed_candidate_ids"] = {k: _unprocessed(audit, k) for k in ("kis_clp", *groups)}
        return _unavailable(result, "stage_error", str(exc))

    for kind, denominator in (("conflict", "dpr_denominator"), ("redundancy", "total_common_facts")):
        try:
            status = _validate_group(kind, groups[kind], articles, judge, result)
        except ValueError as exc:
            audit.setdefault("unprocessed_candidate_ids", {})[kind] = _unprocessed(audit, kind)
            audit["errors"].append({"kind": kind, "status": "stage_error", "reason": str(exc)})
            status = "stage_error"
        result[kind + "_status"] = status
        if status == "ready":
            result[denominator] = len(result["validated_" + kind])
    statuses = {result["conflict_status"], result["redundancy_status"]}
    if any("needs_review" in (item["kis_status"], item["clp_status"]) for item in audit["kis_clp"]):
        statuses.add("needs_review")
    result["reference_status"] = next(s for s in ("stage_error", "needs_review", "missing_reference", "ready")
                                      if s in statuses)
    return result
