"""QA Stage 1. Freeze the export selection before looking at inference coverage."""

from collections import Counter

from build_QA_task import create_test_data, export_qa, qa_common as qa
from evaluation import aggregate_ariticles_pairs as aggregate
from evaluation.pipeline import ROOT, digest, read_json, relative, resolve
from evaluation.summary_pairs import status
from evaluation.summary_references import load_catalog

BUILD = ROOT / "build_QA_task"


def assets(job):
    opts = job.options
    mode = job.experiment["instruction_mode"]
    files = {
        "instructions": resolve(opts.get("instruction_files", {}).get(mode, BUILD / "instructions.json")),
        "tags": resolve(opts.get("news_tag", BUILD / "news_tag.json")),
        "backgrounds": resolve(opts.get("backgrounds_tag", BUILD / "backgrounds_tag.json")),
        **{kind: BUILD / f"news_pair_{kind}.txt" for kind in qa.SETTINGS},
    }
    if "qa_instances" in opts:
        files["qa_instances"] = resolve(opts["qa_instances"])
    return files


def selected_items(source):
    """Replay the exact accepted Q1 / matched Q2 export, never all accepted Q2."""
    context = qa.shared_context(source)
    data = qa.check_context(source, context)
    accepted = {kind: [] for kind in qa.SETTINGS}
    seen = set()
    for kind, setting in qa.SETTINGS.items():
        for item in data[kind.lower()]:
            if item["status"] != "accepted":
                continue
            qid = item["qa_id"]
            if not qa.nonblank(qid) or qid in seen or (item["type"], item["setting"]) != (kind, setting):
                raise ValueError(f"{data['sample_id']}: inconsistent or duplicate accepted question {qid}")
            seen.add(qid)
            for side, article in zip(qa.SIDES, context["articles"]):
                part = item[side]
                if (part["news_id"], part["lang"]) != (article["news_id"], article["lang"]):
                    raise ValueError(f"{qid}: reference side {side} does not match the article")
            accepted[kind].append(item)
    return export_qa.matched_items(accepted, data, context, Counter())


def expected_groups(job, files, stats):
    """Build a stable sample -> question -> side index from the frozen source."""
    groups = {}
    expected = {}
    for key, source in load_catalog(job.reference).items():
        try:
            items = selected_items(source)
            if not items:
                stats["out_of_scope_article_pairs"] += 1
                continue
            data, context = source["qa"], qa.shared_context(source)
            pairs = []
            for item in items:
                pair = export_qa.accepted_pair(data, item, context)
                sides = {r["side"]: r for r in export_qa.instances(pair)}
                for side, instance in sides.items():
                    index = (instance["qa_id"], side)
                    if index in expected:
                        raise ValueError(f"Duplicate selected question side {index}")
                    expected[index] = instance
                pairs.append((item["type"], item["qa_id"], sides))
            groups[key] = source, pairs
            if job.limit and len(groups) == job.limit:
                break
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid QA enriched reference for {key}: {exc}") from exc
    if not groups:
        raise ValueError("No selected Q1/Q2 pairs in the enriched QA reference")
    if "qa_instances" in files:
        verify_instances(files["qa_instances"], expected, groups, job.limit)
    return groups


def verify_instances(path, expected, groups, limit):
    """An explicitly supplied export must match the selection and both source sides."""
    seen = set()
    selected = {s["qa"]["sample_id"] for s, _ in groups.values()}
    for line, instance in aggregate.rows(path):
        if limit and instance["sample_id"] not in selected:
            continue
        key = (instance["qa_id"], instance["side"])
        if (key in seen or key not in expected or
                any(instance.get(k) != val for k, val in expected[key].items()) or
                (instance["type"] == "Q2" and instance.get("context") is not None)):
            raise ValueError(f"{path} line {line}: duplicate or mismatched qa_instances row for {key}")
        seen.add(key)
    if seen != expected.keys():
        raise ValueError(f"{path}: missing qa_instances sides {sorted(expected.keys() - seen)[:5]}")


def raw_groups(job, raw_hash, expected, stats):
    """Validate identities before coalescing identical records within a replicate."""
    lookup = {(*key, kind, qid, side): instance
              for key, (_, questions) in expected.items()
              for kind, qid, sides in questions for side, instance in sides.items()}
    selected_ids = {r["sample_id"] for r in lookup.values()}
    selected_questions = {r["qa_id"] for r in lookup.values()}
    groups = {}
    default = str(job.options.get("replicate_id", "0"))
    for line, row in aggregate.rows(job.source):
        stats["raw_rows"] += 1
        try:
            key = aggregate.ordered_key(row, "QA")
            if (job.limit and key not in expected and row["sample_id"] not in selected_ids
                    and row["qa_id"] not in selected_questions):
                stats["outside_limit_rows"] += 1
                continue
            index = (*key, row["type"], row["qa_id"], row["side"])
            if index not in lookup:
                raise ValueError(f"Unexpected ordered pair, type, question or side {index}")
            instance = lookup[index]
            for name in create_test_data.METADATA:
                if row[name] != instance[name]:
                    raise ValueError(f"{name} mismatch for {index}")
            for name, value in job.experiment.items():
                if row.get(name, value) != value:
                    raise ValueError(f"Experiment metadata mismatch for {name}")
            if not all(isinstance(row[name], str) for name in ("input", "instruction")):
                raise ValueError("Expected Alpaca instruction and input")
            replica = row.get("replicate_id", row.get("seed", default))
            if type(replica) not in (str, int) or not str(replica).strip():
                raise ValueError("Missing replicate identity")
            replica = str(replica)
            if "replicate_id" in job.options and replica != default:
                raise ValueError("Configured replicate_id disagrees with inference row")
            group = groups.setdefault(replica, {})
            if index in group:
                previous, locator = group[index]
                if row != previous:
                    raise ValueError(f"Conflicting predictions at lines {locator['lines']} and {line}")
                locator["lines"].append(line)
                stats["duplicates"] += 1
            else:
                group[index] = row, {"file": relative(job.source), "sha256": raw_hash, "lines": [line]}
                stats["unique_sides"] += 1
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{job.source.name} line {line}: {exc}") from exc
    # A completely missing run still has a known expected question list.
    return groups or {default: {}}


def question_pair(key, question, raw, templates, maps, reasons, stats):
    kind, qid, sides = question
    pair = {"type": kind, "setting": qa.SETTINGS[kind], "qa_id": qid, "question_pair_id": qid}
    incomplete = invalid = False
    for side, instance in sides.items():
        label = side.upper()
        record, locator = raw.get((*key, kind, qid, side), (None, None))
        expected = create_test_data.alpaca_record(instance, templates[kind], *maps)
        visible = {"question": instance["question"], "context": instance.get("context")}

        def problem(code, reason):
            reasons.append(dict(task="qa", stage=1, type=kind, question_pair_id=qid, side=label,
                                code=code, reason=reason, raw_locator=locator))

        if record is None:
            incomplete = True
            problem("technical_missing", "Missing inference row")
            stats[kind + "_missing_sides"] += 1
            pair[label] = {**expected, **visible, "input": None, "instruction": None, "output": None,
                           "output_status": "technical_missing", "raw_locator": None,
                           "prompt_verified": False, "expected_output_language": instance["lang"]}
            continue
        mismatch = [k for k in ("instruction", "input") if record[k] != expected[k]]
        mismatch += [k for k, v in visible.items() if record.get(k, v) != v]
        mismatch += [k for k in ("answer", "evidence") if record.get(k, expected[k]) != expected[k]]
        if record.get("context_sha256", instance["context_sha256"]) != instance["context_sha256"]:
            mismatch.append("context_sha256")
        if mismatch:
            invalid = True
            problem("evidence_mismatch", "Differs from the frozen QA export: " + ", ".join(mismatch))
        state = status(record)
        if state != "observed":
            problem(state, str(record.get("finish_reason") or record.get("status") or state))
        # Never label a reconstructed question/context as visible on a mismatched input.
        restored = {} if mismatch else visible
        pair[label] = {**record, **restored, "output": record.get("output"),
                       "raw_locator": locator, "output_status": state,
                       "prompt_verified": not mismatch, "expected_output_language": instance["lang"],
                       "raw_metadata": {k: record[k] for k in (
                           "output_status", "expected_output_language", "raw_locator", "prompt_verified"
                       ) if k in record}}
        stats[kind + "_" + state + "_sides"] += 1
    pair["pair_status"] = "invalid_pair" if invalid else "incomplete_pair" if incomplete else "complete_pair"
    stats[kind + "_expected_pairs"] += 1
    stats[kind + "_" + pair["pair_status"]] += 1
    return pair


def prepare(job, raw_hash, stats):
    files = assets(job)
    maps = [read_json(files[k]) for k in ("instructions", "tags", "backgrounds")]
    templates = {kind: create_test_data.load_template(files[kind].name, kind, kind == "Q1")
                 for kind in qa.SETTINGS}
    expected = expected_groups(job, files, stats)
    grouped = raw_groups(job, raw_hash, expected, stats)
    for replica, raw in sorted(grouped.items()):
        for key, (source, questions) in expected.items():
            event, x, y = key
            data = source["qa"]
            articles = {s: {"article_id": n["id"], "lang": n["lang_abbr"], "title": n["title"],
                            "article": n["article"]} for s, n in zip("XY", source["news"])}
            languages = [n["lang"] for n in articles.values()]
            meta = {
                **job.experiment, "task": "qa",
                "inference_config_id": digest(job.experiment), "replicate_id": replica,
                "sample_id": data["sample_id"], "event_id": event, "article_pair_id": data["sample_id"],
                "article_x_id": x, "article_y_id": y, "ordered_article_ids": [x, y], "input_order": "XY",
                "article_language_x": languages[0], "article_language_y": languages[1],
                "language_pair": languages, "context_sha256": data["context_sha256"],
                "shared_context_sha256": digest({"event_id": event, "articles": qa.shared_context(source)["articles"]}),
            }
            meta["sample_key"] = digest(meta)
            reasons = []
            pairs = [question_pair(key, q, raw, templates, maps, reasons, stats) for q in questions]
            states = {p["pair_status"] for p in pairs}
            state = next(s for s in ("invalid_pair", "incomplete_pair", "complete_pair") if s in states)
            stats[state] += 1
            # Stage 3 can decide required-output exclusions only after reference validation.
            gate = "invalid" if state == "invalid_pair" else "pending" if reasons else "eligible"
            yield {
                "schema_version": job.schema, "sample_metadata": meta, "article_pair": articles,
                "shared_event": {"id": event, "description": source["description"], "provided_in_prompt": False},
                "output_pair": {"qa_pairs": pairs, "expected_question_ids": {
                    kind: [qid for t, qid, _ in questions if t == kind] for kind in qa.SETTINGS}},
                "evaluation_validity": {"sample_status": gate, "statistical_eligible": gate == "eligible",
                                        "pair_status": state, "reference_status": "pending",
                                        "metric_statuses": {}, "failure_reasons": reasons},
            }
