"""Stage 0. Prepare one v4 record per ordered pair, keeping all original fields."""

if __package__:
    from . import qa_common as qa, qa_io
else:
    import qa_common as qa
    import qa_io


def prepare(run, row, context):
    """Prepare every input pair, assigning IDs and hashing the event and ordered articles."""
    data = {
        "schema_version": qa.VERSION, "prompt_version": qa.VERSION,
        "sample_id": qa.sample_id(row), "event_id": row["id"],
        "input_scope": "multi_source", "context_sha256": qa.fingerprint(context),
        "q1": [], "q2": [], "warnings": [],
    }
    row["qa"] = data
    _, _, warnings = qa.annotation_hints(row)
    for warning in warnings:
        run.issue(data, "annotation_warning", level="warning", detail=warning)


if __name__ == "__main__":
    qa_io.main("prepare", prepare)
