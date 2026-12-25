"""Stage 4. Audit all candidates and match accepted Q1 and Q2 within each sample."""

from collections import Counter, defaultdict
import unicodedata

if __package__:
    from . import qa_common as qa, qa_io
else:
    import qa_common as qa
    import qa_io


MATCH_SEED = 42


def q2_priority(item, context):
    """Compare x/y answers' citations separately for each original article."""
    same = unique = single = True
    overlap = 1.0
    for article in context["articles"]:
        body = article["article"]
        spans = [{e["span"] for e in item[side]["evidence"]
                  if e["source_side"] == article["source_side"]} for side in qa.SIDES]
        same = same and spans[0] == spans[1]
        single = single and all(len(group) == 1 for group in spans)
        starts = {span: body.index(span) for span in spans[0] | spans[1]}
        if any(body.find(span, start + 1) >= 0 for span, start in starts.items()):
            # An ambiguous location cannot establish character-level overlap.
            unique = False
            overlap = 0.0
        elif spans[0] != spans[1]:
            left, right = ({pos for span in group
                            for pos in range(starts[span], starts[span] + len(span))}
                           for group in spans)
            overlap = min(overlap, len(left & right) / len(left | right))

    pivots = {" ".join(unicodedata.normalize("NFC", item[s]["question_en"]).lower().split())
              for s in qa.SIDES}
    pivot = len(pivots) == 1
    # Seeded tie-breaking is independent of input order and other samples.
    tie = qa.fingerprint([MATCH_SEED, item["qa_id"]])
    return (same and unique and single and pivot, same and unique, same,
            overlap, pivot, single, tie)


def matched_items(accepted, data, context, counts):
    q1, q2 = accepted["Q1"], accepted["Q2"]
    if not q1:
        return []
    if len(q2) < len(q1):
        raise ValueError(f"{data['sample_id']}: need {len(q1)} accepted Q2, found {len(q2)}. "
                         "Cannot balance this sample without dropping Q1 or reusing Q2.")
    ranked = [(q2_priority(item, context), item) for item in q2]
    ranked.sort(key=lambda entry: entry[0], reverse=True)
    chosen = ranked[:len(q1)]
    counts["matched_samples"] += 1
    counts["Q2_all_four"] += sum(key[0] for key, _ in chosen)
    counts["Q2_same_evidence"] += sum(key[2] for key, _ in chosen)
    return q1 + [item for _, item in chosen]


def accepted_pair(data, item, context):
    """Explicit projection prevents old summaries and auxiliary labels from being exported."""
    pair = {
        **qa.pick(data, ("sample_id", "event_id", "input_scope", "context_sha256")),
        **qa.pick(item, ("qa_id", "type", "setting", "category", "anchor_en", "topic_en", "review")),
        "shared_context": context,
    }
    fields = ("news_id", "lang", *qa.schema.question_fields(item["type"]), "answer", "evidence")
    for side in qa.SIDES:
        pair[side] = qa.pick(item[side], fields)
    return pair


def instances(pair):
    common = qa.pick(pair, ("sample_id", "event_id", "qa_id", "type", "setting",
                            "shared_context", "context_sha256"))
    visible_context = ("context",) if pair["type"] == "Q1" else ()
    fields = ("lang", *visible_context, "question", "answer", "evidence")
    for side in qa.SIDES:
        yield {**common, "side": side, **qa.pick(pair[side], fields)}


def verify_decision(item, context, duplicates):
    """Never promote a nonaccepted candidate on export."""
    if item.get("status") == "stage_error":
        return
    qa.require("review" in item, "missing_review")
    status, checks = qa.judge(item, context, duplicate=item["qa_id"] in duplicates)
    qa.require(item.get("status") == status, "status_mismatch")
    original = item.get("checks")
    fields = ("shared_context_ok", "evidence_x_exact", "evidence_y_exact")
    if item["type"] == "Q1":
        fields += ("context_evidence_x_exact", "context_evidence_y_exact")
    qa.require(isinstance(original, dict) and all(original.get(k) is checks[k] for k in fields),
               "checks_mismatch")
    item["checks"] = checks


class Report:
    def __init__(self):
        self.events = set()
        self.samples = Counter(no_candidates=0)
        self.by_type = {k: Counter(candidates=0, accepted=0, rejected=0, needs_review=0,
                                   stage_error=0, no_candidates=0, no_accepted=0)
                        for k in qa.SETTINGS}
        self.pair_languages = defaultdict(Counter)
        self.languages = defaultdict(Counter)
        self.diagnostics = defaultdict(Counter)
        self.failures = Counter()
        self.failures_by_type = {kind: Counter() for kind in qa.SETTINGS}
        self.evidence = Counter()
        self.context_evidence = Counter()
        self.evidence_failures = Counter({f"{k}.{s}": 0 for k in qa.SETTINGS for s in qa.SIDES})
        self.context_evidence_failures = Counter({f"Q1.{s}": 0 for s in qa.SIDES})
        self.q1_combinations = defaultdict(list)
        self.selection = Counter(matched_samples=0, Q1_pairs=0, Q2_pairs=0,
                                 Q2_all_four=0, Q2_same_evidence=0)

    def _record_review(self, data, item):
        kind, review, checks = item["type"], item["review"], item["checks"]
        if item["status"] != "accepted":
            codes = sorted(set(review["reason_codes"]).union(
                checks.get("reason_codes", []), checks.get("issues", [])
            ))
            self.failures.update(codes)
            self.failures_by_type[kind].update(codes)

        fields = ("question_relation", "answer_relation", "difference_scope")
        if kind == "Q1":
            fields += ("context_relation", "context_basis_x", "context_basis_y")
            ref = (data["sample_id"], item["qa_id"], item["status"])
            for basis, key in (("local", qa.question_key(item)), ("pivot", qa.pivot_key(item))):
                self.q1_combinations[data["event_id"], basis, key].append(ref)
        for field in fields:
            self.diagnostics[f"{kind}.{field}"][review["pair"][field]] += 1

        for side in qa.SIDES:
            label = f"{kind}.{side}"
            result = item[side]
            sources = sorted({e["source_side"] for e in result["evidence"]})
            self.evidence[label + "." + ("+".join(sources) or "none")] += 1
            # Refusals have no answer spans to verify and are counted as unanswerable.
            if result["answerable"] and not checks[f"evidence_{side}_exact"]:
                self.evidence_failures[label] += 1
            if kind == "Q1":
                sources = sorted({e["source_side"] for e in result["context_evidence"]})
                self.context_evidence[label + "." + ("+".join(sources) or "none")] += 1
                if not checks[f"context_evidence_{side}_exact"]:
                    self.context_evidence_failures[label] += 1
            else:
                field = f"answer_{side}_supported_by_both"
                flag = review["pair"][field]
                self.diagnostics[f"Q2.{field}"][{True: "yes", False: "no", None: "unknown"}[flag]] += 1

    def _event_duplicates(self):
        """Flag normalized matches across samples without merging or changing decisions."""
        groups = defaultdict(list)
        for (event_id, basis, _), refs in self.q1_combinations.items():
            if len({sample_id for sample_id, _, _ in refs}) > 1:
                groups[event_id, tuple(refs)].append(basis)
        by_event = defaultdict(list)
        for (event_id, refs), bases in groups.items():
            by_event[event_id].append({
                "matched_on": bases,
                "candidates": [{"sample_id": sample, "qa_id": qid, "status": status}
                               for sample, qid, status in refs],
            })
        return by_event

    def add(self, data, context):
        self.events.add(data["event_id"])
        self.samples["valid"] += 1
        if qa_io.has_stage_error(data):
            self.samples["partial_error"] += 1
        else:
            self.samples["completed"] += 1
            if not any(data[kind.lower()] for kind in qa.SETTINGS):
                self.samples["no_candidates"] += 1
        languages = [a["lang"] for a in context["articles"]]
        lang_pair = " → ".join(languages)
        self.pair_languages[lang_pair]["samples"] += 1
        for lang in languages:
            self.languages[lang]["samples"] += 1
        for warning in data["warnings"]:
            if isinstance(warning, dict) and warning.get("level") == "stage_error":
                self.failures[warning["code"]] += 1
                if warning.get("type") in self.failures_by_type:
                    self.failures_by_type[warning["type"]][warning["code"]] += 1
        for kind, counts in self.by_type.items():
            items = data[kind.lower()]
            no_questions_error = any(
                isinstance(w, dict) and w.get("stage") == "questions"
                and w.get("level") == "stage_error" and w.get("type") == kind
                for w in data["warnings"]
            )
            if no_questions_error:
                counts["generation_failures"] += 1
            elif not items:
                counts["no_candidates"] += 1
            if not any(isinstance(item, dict) and item.get("status") == "accepted" for item in items):
                counts["no_accepted"] += 1
            for item in items:
                status = item["status"] if isinstance(item, dict) else "stage_error"
                counts["candidates"] += 1
                counts[status] += 1
                for group in [self.pair_languages[lang_pair], *(self.languages[l] for l in languages)]:
                    group[kind + "_candidates"] += 1
                    group[kind + "_" + status] += 1
                if status != "stage_error":
                    self._record_review(data, item)

    def summary(self):
        for counts in self.by_type.values():
            total = counts["candidates"]
            counts["accepted_fraction_of_all_candidates"] = counts["accepted"] / total if total else None
        return {
            "matched_export": {"seed": MATCH_SEED, **self.selection},
            "events": len(self.events), "samples": self.samples, "by_type": self.by_type,
            "by_ordered_language_pair": self.pair_languages, "by_language": self.languages,
            "by_review_field": self.diagnostics, "evidence_sources": self.evidence,
            "context_evidence_sources": self.context_evidence,
            "evidence_exact_failures": self.evidence_failures,
            "context_evidence_exact_failures": self.context_evidence_failures,
            "failure_reasons": self.failures, "failure_reasons_by_type": self.failures_by_type,
            "q1_cross_sample_duplicates_by_event": self._event_duplicates(),
        }


def export(run, row, context):
    """Audit all candidates and export all accepted Q1 with equal numbers of matched Q2."""
    data = row["qa"]
    groups = qa_io.candidate_groups(run, data, context)
    duplicates = qa_io.duplicate_questions(view for group in groups.values() for _, view in group)
    accepted = {kind: [] for kind in qa.SETTINGS}
    for kind, entries in groups.items():
        for item, _ in entries:
            try:
                verify_decision(item, context, duplicates)
            except qa.ContractError as exc:
                item["status"] = "stage_error"
                run.issue(data, str(exc), type=kind, qa_id=item["qa_id"])
                continue
            if item["status"] == "accepted":
                accepted[kind].append(item)
    # Selection affects only pairs and instances. Retain the full audit in enriched.
    for item in matched_items(accepted, data, context, run.report.selection):
        pair = accepted_pair(data, item, context)
        run.emit("pairs", pair)
        run.report.selection[item["type"] + "_pairs"] += 1
        for instance in instances(pair):
            run.emit("instances", instance)
    run.report.add(data, context)


if __name__ == "__main__":
    qa_io.main("export", export, report=Report)
