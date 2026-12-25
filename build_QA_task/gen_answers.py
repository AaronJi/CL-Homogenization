"""Stage 2. Independent x/y short answers with source-tagged evidence."""

if __package__:
    from . import qa_common as qa, qa_io
else:
    import qa_common as qa
    import qa_io


def generate(run, row, context):
    """Answer with both articles and just the current side's question and optional Q1 context."""
    data = row["qa"]
    hints, groups, _ = qa.annotation_hints(row)
    for kind, entries in qa_io.candidate_groups(run, data, context).items():
        if not entries:
            continue
        annotations = ({"annotations": hints} if kind == "Q1"
                       else {"redundancy": groups["redundancy"]})
        shared = {"shared_context": context, **annotations}
        by_id = {item["qa_id"]: item for item, _ in entries}
        visible_fields = ("context", "question") if kind == "Q1" else ("question",)
        for index, side in enumerate(qa.SIDES):
            payload = {**shared, "target_language": context["articles"][index]["lang"]}
            questions = [{"qa_id": view["qa_id"], **qa.pick(view[side], visible_fields)}
                         for _, view in entries]
            for qid, answer in run.client.batches(kind, payload, questions, side=side):
                item = by_id[qid]
                if answer is None:
                    item["status"] = "stage_error"
                    continue
                item[side].update(qa.pick(answer, qa.schema.ANSWER_FIELDS))
                run.counts[f"{kind}_{side}_answers"] += 1
                if not answer["answerable"]:
                    run.counts[f"{kind}_{side}_unanswerable"] += 1


if __name__ == "__main__":
    qa_io.main("answers", generate)
