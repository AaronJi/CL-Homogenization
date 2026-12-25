"""Stage 1. Generate Q1 contexts and equivalent questions, then Q2 common-fact questions."""

if __package__:
    from . import qa_common as qa, qa_io
else:
    import qa_common as qa
    import qa_io


def generate(run, row, context):
    """Generate paired questions and check Q1 context evidence against the original bodies."""
    data = row["qa"]
    qa.require(not data["q1"] and not data["q2"], "Prepared input already contains questions")
    hints, groups, _ = qa.annotation_hints(row)
    shared = {"shared_context": context, "source_metadata": qa.source_metadata(row)}
    for kind in qa.SETTINGS:
        extra = ({"annotations": {**hints, **groups}} if kind == "Q1"
                 else {"redundancy": groups["redundancy"]})
        questions = run.client.generate(kind, {**shared, **extra})
        if questions is None:
            run.counts[f"{kind}_generation_errors"] += 1
            continue
        data[kind.lower()] = [
            qa.make_candidate(question, context, data["sample_id"], kind, ordinal)
            for ordinal, question in enumerate(questions, 1)
        ]
        if kind == "Q1":
            for item in data["q1"]:
                # Preserve every candidate and its ordinal, even if a span fails.
                item["checks"] = qa.context_evidence_checks(item, context)
                for side in qa.SIDES:
                    if not item["checks"][f"context_evidence_{side}_exact"]:
                        run.issue(data, "invalid_context_evidence", level="warning",
                                  type=kind, side=side, qa_id=item["qa_id"])
        run.counts[f"{kind}_candidates"] += len(questions)
        if not questions:
            run.counts[f"{kind}_empty"] += 1


if __name__ == "__main__":
    qa_io.main("questions", generate)
