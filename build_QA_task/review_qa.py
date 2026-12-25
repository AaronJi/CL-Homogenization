"""Stage 3. Independent pair review followed by deterministic validation."""

if __package__:
    from . import qa_common as qa, qa_io
else:
    import qa_common as qa
    import qa_io


def review_candidate(item, question):
    candidate = dict(question)
    for side in qa.SIDES:
        answer = qa.answer_view(item, side)
        candidate[side] = {
            "lang": item[side]["lang"], **question[side],
            **qa.pick(answer, ("answerable", "answer", "evidence")),
        }
    return candidate


def question_index(views, kind):
    """All questions in this sample, without evidence, answers or other samples."""
    index = []
    for view in views:
        entry = qa.pick(view, ("qa_id", "type", "setting", "category", "anchor_en", "topic_en"))
        fields = qa.schema.QUESTION_FIELDS
        if kind == "Q1" and view["type"] == "Q1":
            fields += ("context", "context_en")
        for side in qa.SIDES:
            entry[side] = qa.pick(view[side], fields)
        index.append(entry)
    return index


def review(run, row, context):
    """Review each pair with both original articles and a full within-sample question index."""
    data = row["qa"]
    groups = qa_io.candidate_groups(run, data, context)
    views = [view for entries in groups.values() for _, view in entries]
    duplicates = qa_io.duplicate_questions(views)
    for kind, entries in groups.items():
        candidates = []
        by_id = {}
        for item, view in entries:
            if item.get("status") == "stage_error":
                continue
            try:
                candidates.append(review_candidate(item, view))
            except qa.ContractError as exc:
                item["status"] = "stage_error"
                run.issue(data, str(exc), type=kind, qa_id=item["qa_id"])
                continue
            by_id[item["qa_id"]] = item
        if not candidates:
            continue
        shared = {"shared_context": context, "question_index": question_index(views, kind),
                  "source_metadata": qa.source_metadata(row)}
        for qid, response in run.client.batches(kind, shared, candidates):
            item = by_id[qid]
            if response is None:
                item["status"] = "stage_error"
                continue
            item["review"] = {k: v for k, v in response.items() if k != "qa_id"}
            status, checks = qa.judge(item, context, duplicate=qid in duplicates)
            item["status"], item["checks"] = status, checks
            run.counts[f"{kind}_{status}"] += 1
            if "verdict_check_mismatch" in checks.get("issues", []):
                run.issue(data, "verdict_check_mismatch", level="warning", type=kind, qa_id=qid)


if __name__ == "__main__":
    qa_io.main("review", review)
