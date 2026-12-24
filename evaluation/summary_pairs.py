"""Stage 1 adapter. Input order and fixed source identity are independent."""
from pathlib import Path

from evaluation import aggregate_ariticles_pairs as aggregate
from evaluation.pipeline import ROOT, SCHEMA, digest, read_json, relative, resolve
from evaluation.summary_references import load_catalog

BUILD = ROOT / "build_summarization_task"


def assets(job):
    opts = job.options
    mode = job.experiment["instruction_mode"]
    instruction = "instructions" if mode == "instruction_full" else mode
    if Path(instruction).name != instruction:
        raise ValueError("Invalid instruction mode")
    return {
        "template": resolve(opts.get("input_template", BUILD / "news_pair.txt")),
        "tags": resolve(opts.get("news_tag", BUILD / "news_tag.json")),
        "instructions": resolve(opts.get("instruction_files", {}).get(mode, BUILD / (instruction + ".json"))),
    }


def status(row):
    flag = str(row.get("output_status", row.get("status", ""))).lower()
    text = row.get("output")
    finish = row.get("finish_reason")
    if (row.get("error") or flag in {"error", "failed", "technical_missing", "timeout", "api_error"}
            or finish in {"error", "content_filter", "timeout"}):
        return "technical_missing"
    if row.get("refusal") or (flag in {"refusal", "model_refusal", "refused"} and text):
        return "model_refusal"
    if text is None:
        return "technical_missing"
    if not isinstance(text, str):
        raise ValueError("Expected string or null output")
    if not text.strip() and not (finish == "stop" and row.get("refusal") is False):
        return "needs_review"
    return "observed"


def raw_groups(job, raw_hash, stats):
    """Select whole ordered pairs, including late-arriving sides after shuffling."""
    groups = {}
    for line, row in aggregate.rows(job.source):
        stats["raw_rows"] += 1
        try:
            key = (*aggregate.ordered_key(row, "summarization"),
                   str(row.get("replicate_id", row.get("seed", job.options.get("replicate_id", "0")))))
            lang = row["instruction_lang_code"]
            if not all(isinstance(s, str) and s for s in (*key, lang)):
                raise ValueError("Invalid event, article, replicate or language ID")
            if job.limit and len(groups) >= job.limit and key not in groups:
                continue
            for field, value in job.experiment.items():
                if row.get(field, value) != value:
                    raise ValueError(f"Experiment metadata mismatch for {field}")
            if not all(isinstance(row[k], str) for k in ("input", "instruction")):
                raise ValueError("Expected Alpaca instruction and input")
            group = groups.setdefault(key, {})
            if lang in group:
                previous, locator = group[lang]
                if row != previous:
                    raise ValueError(f"Conflicting predictions at lines {locator['lines']} and {line}")
                locator["lines"].append(line)
                stats["duplicates"] += 1
            else:
                group[lang] = row, {"file": relative(job.source), "sha256": raw_hash, "lines": [line]}
                stats["unique_sides"] += 1
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"{job.source.name} line {line}: {exc}") from exc
    if not groups:
        raise ValueError("No input rows")
    return groups


def prepare(job, raw_hash, stats):
    files = assets(job)
    tags = read_json(files["tags"])
    instructions = read_json(files["instructions"])
    template = files["template"].read_text(encoding="utf-8-sig").rstrip("\n")
    grouped = raw_groups(job, raw_hash, stats)
    catalog = load_catalog(job.reference)
    article_data = None
    for (event, a, b, replicate), group in grouped.items():
        direct, reverse = (event, a, b), (event, b, a)
        if direct in catalog and reverse in catalog:
            raise ValueError(f"Ambiguous source orientation for {direct}")
        source = catalog.get(direct, catalog.get(reverse))
        if source is None:
            # The original report catalog is for identity/evidence only. It cannot
            # replace missing pair-specific PGP annotations or a silver summary.
            stats["missing_reference"] += 1
            if "article_data" not in job.options:
                raise ValueError(f"reference_data has no entry for {direct}")
            if article_data is None:
                path = resolve(job.options["article_data"])
                article_data = {r["id"]: r for _, r in aggregate.rows(path)}
            original = article_data.get(event, {})
            news = [n for n in original.get("news", []) if n["id"] in (a, b)]
            if len(news) != 2:
                raise ValueError(f"Cannot resolve both source IDs for {direct}")
            source = dict(original, news=news)
        articles = {
            side: {"article_id": n["id"], "lang": n["lang_abbr"], "title": n["title"], "article": n["article"]}
            for side, n in zip("XY", source["news"])
        }
        fixed = [n["article_id"] for n in articles.values()]
        languages = [n["lang"] for n in articles.values()]
        aligned = {aggregate.language_index(lang, fixed, languages): row for lang, row in group.items()}
        by_id = {n["article_id"]: n for n in articles.values()}
        ordered = [by_id[a], by_id[b]]
        pair_id = "-".join([event, *fixed])
        context_hash = digest({"event_id": event, "articles": ordered})
        metadata = {
            **job.experiment, "task": "summarization",
            "inference_config_id": digest(job.experiment), "replicate_id": replicate,
            "event_id": event, "article_pair_id": pair_id, "article_x_id": fixed[0], "article_y_id": fixed[1],
            "article_language_x": languages[0], "article_language_y": languages[1],
            "language_pair": languages, "ordered_article_ids": [a, b],
            "input_order": "XY" if fixed == [a, b] else "YX", "shared_context_sha256": context_hash,
        }
        metadata["sample_key"] = digest(metadata)
        outputs, reasons = {}, []

        def problem(code, side, reason, locator=None):
            reasons.append(dict(code=code, side=side, reason=reason, raw_locator=locator,
                                task="summarization", stage=1))

        for index, (side, lang) in enumerate(zip("XY", languages)):
            if index not in aligned:
                outputs[side] = None
                problem("technical_missing", side, "missing inference row")
                continue
            raw, locator = aligned[index]
            expected = template.format(tag=tags[lang], title1=ordered[0]["title"], article1=ordered[0]["article"],
                                       title2=ordered[1]["title"], article2=ordered[1]["article"])
            if raw["input"] != expected:
                problem("evidence_mismatch", side, "input differs from ordered source texts or tags", locator)
            if raw["instruction"] != instructions[lang]:
                problem("instruction_mismatch", side, "instruction differs from configured mode", locator)
            state = status(raw)
            if state != "observed":
                problem(state, side, str(raw.get("finish_reason") or raw.get("status") or state), locator)
            outputs[side] = dict(raw, raw_locator=locator, output_status=state,
                                 expected_output_language=lang, raw_metadata={
                                     k: raw[k] for k in ("output_status", "expected_output_language", "raw_locator")
                                     if k in raw})
        codes = {r["code"] for r in reasons}
        invalid = bool(codes & {"evidence_mismatch", "instruction_mismatch"})
        pair_status = "invalid_pair" if invalid else "incomplete_pair" if len(group) < 2 else "complete_pair"
        gate = "eligible"
        if invalid:
            gate = "invalid"
        elif codes & {"technical_missing", "model_refusal"}:
            gate = "excluded"
        elif codes:
            gate = "pending"
        stats[pair_status] += 1
        yield {
            "schema_version": SCHEMA, "sample_metadata": metadata, "article_pair": articles,
            "shared_event": {"id": event, "provided_in_prompt": False},
            "output_pair": outputs, "evaluation_validity": {
                "sample_status": gate, "statistical_eligible": gate == "eligible", "failure_reasons": reasons,
                "pair_status": pair_status, "metric_statuses": {}, "reference_status": "pending",
            },
        }
