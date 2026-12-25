"""OpenAI-compatible, independent v4 requests. Imported only by model stages."""

from collections import Counter
import os
import time
from urllib.parse import urlsplit

from dotenv import load_dotenv
from jinja2 import Environment, StrictUndefined, TemplateError
from openai import OpenAI, OpenAIError, APIConnectionError, APIStatusError
import yaml

if __package__:
    from . import qa_common as qa
    from .qa_io import HERE, file_hash, save_json
else:
    import qa_common as qa
    from qa_io import HERE, file_hash, save_json


class RequestError(Exception):
    """A recoverable batch error. Only controlled codes, never raw provider messages."""


def load_yaml(path):
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except yaml.YAMLError:
        raise ValueError(f"Invalid YAML in {path.name}") from None
    qa.require(isinstance(data, dict), f"Invalid {path.name}")
    return data


def validate_settings(cfg):
    qa.require(cfg.get("schema_version") == cfg.get("prompt_version") == qa.VERSION,
               f"Expected settings and prompts for version {qa.VERSION}")
    pipe, llm = cfg["pipeline"], cfg["llm"]
    qa.require(pipe["settings_by_type"] == qa.SETTINGS and pipe["input_scope"] == "multi_source"
               and pipe["article_order"] == "original" and pipe["evidence_match"] == "exact"
               and pipe["auto_repair_semantic_failures"] is False and type(pipe["resume"]) is bool,
               "Invalid QA pipeline settings")
    for name in ("questions_per_answer_request", "questions_per_review_request"):
        qa.require(type(pipe[name]) is int and pipe[name] >= 1, f"Invalid {name}")
    qa.require(llm["provider"] == "openai_compatible", "Invalid provider")
    qa.require(llm["api_mode"] in ("chat_completions", "responses"), "Invalid api_mode")
    qa.require(llm["structured_output"] in ("json_schema", "json_object", "text_json"),
               "Invalid structured_output")
    for name in ("base_url", "model", "api_key_env"):
        qa.require(qa.nonblank(llm[name]), f"Missing llm.{name}")
    endpoint = urlsplit(llm["base_url"])
    qa.require(endpoint.scheme in ("https", "http") and endpoint.netloc and not endpoint.username
               and not endpoint.password and not endpoint.query and not endpoint.fragment,
               "Use a base_url without embedded credentials, query or fragment")
    qa.require(type(llm["max_retries"]) is int and llm["max_retries"] >= 0, "Invalid max_retries")
    qa.require(type(llm["timeout_seconds"]) in (int, float) and llm["timeout_seconds"] > 0,
               "Invalid timeout_seconds")
    # Keep request structure, authentication, tools, previous messages and stream mode out
    # of the configurable decoding options.
    allowed = {"temperature", "top_p", "service_tier", "store"}
    if llm["api_mode"] == "responses":
        allowed.update({"max_output_tokens", "reasoning", "top_logprobs"})
    else:
        allowed.update({"max_completion_tokens", "max_tokens", "reasoning_effort", "seed",
                        "frequency_penalty", "presence_penalty", "stop", "verbosity"})
    opts = llm["request_options"]
    qa.require(isinstance(opts, dict) and set(opts) <= allowed,
               "Unsupported decoding option for the selected api_mode")
    if "reasoning" in opts:
        qa.require(isinstance(opts["reasoning"], dict)
                   and set(opts["reasoning"]) <= {"effort", "summary", "generate_summary"},
                   "Invalid reasoning options")


def response_format(mode, prompt, schema):
    if mode == "json_schema":
        return {"type": "json_schema", "name": prompt, "schema": schema, "strict": True}
    if mode == "json_object":
        return {"type": "json_object"}
    return None


def is_overflow(exc):
    code = str(getattr(exc, "code", "")).lower()
    if code in ("context_length_exceeded", "context_window_exceeded", "context_overflow"):
        return True
    message = str(exc).lower()
    return exc.status_code == 413 or any(term in message for term in (
        "maximum context length", "context_length_exceeded", "context window",
        "too many input tokens", "input is too long",
    ))


class ModelClient:
    def __init__(self, run):
        self.run = run
        settings_path = HERE / "settings.yaml"
        cfg = load_yaml(settings_path)
        try:
            validate_settings(cfg)
            qa.require(cfg["prompts"]["path"] == "qa_prompts.yaml", "Expected local qa_prompts.yaml")
            prompts_path = HERE / "qa_prompts.yaml"
            prompts = load_yaml(prompts_path)
            qa.require(prompts["version"] == qa.VERSION, "Wrong prompt version")
            self.system = prompts["common_system"]
            qa.require(qa.nonblank(self.system), "Missing common_system")
            env = Environment(undefined=StrictUndefined, autoescape=False)
            names = [f"{kind.lower()}_{action}" for kind in qa.SETTINGS
                     for action in qa.schema.RESULT_KEYS]
            self.templates = {}
            self.schemas = {}
            for name in names:
                text = prompts["prompts"][name]["template"]
                qa.require(qa.nonblank(text) and "payload_json" in text and "schema_json" in text,
                           f"Invalid template for {name}")
                self.templates[name] = env.from_string(text)
                self.schemas[name] = qa.schema.response_schema(name)
        except (KeyError, TypeError, TemplateError) as exc:
            raise ValueError(f"Check settings.yaml and qa_prompts.yaml ({type(exc).__name__})") from None

        self.pipe = cfg["pipeline"]
        self.llm = llm = cfg["llm"]
        self.metadata = {
            "settings_sha256": file_hash(settings_path), "prompts_sha256": file_hash(prompts_path),
            "schema_sha256": {k: qa.fingerprint(v) for k, v in self.schemas.items()},
            "prompt_version": prompts["version"],
            "llm": qa.pick(llm, ("api_mode", "base_url", "model", "request_options", "structured_output")),
        }
        self.config_hash = qa.fingerprint(self.metadata)
        self.counts = Counter(requests=0, retries=0, cache_hits=0)
        self.usage, self.models, self.cached_models = Counter(), Counter(), Counter()
        load_dotenv(dotenv_path=HERE / ".env", override=False)
        key = os.environ.get(llm["api_key_env"], "").strip()
        if not key:
            raise ValueError(f"Missing {llm['api_key_env']} in the environment or build_QA_task/.env")
        if len(key) >= 8 and key in qa.canonical(self.metadata):
            raise ValueError("Keep credentials out of settings.yaml")
        try:
            self.api = OpenAI(api_key=key, base_url=llm["base_url"],
                              timeout=llm["timeout_seconds"], max_retries=0)
        except (OpenAIError, TypeError, ValueError) as exc:
            raise ValueError(f"OpenAI client setup failed ({type(exc).__name__})") from None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.api.close()

    def run_stats(self):
        return {"counts": dict(self.counts), "reported_usage": dict(self.usage),
                "response_models": dict(self.models), "cached_models": dict(self.cached_models)}

    def restore_stats(self, stats):
        self.counts.update(stats.get("counts", {}))
        self.usage.update(stats.get("reported_usage", {}))
        self.models.update(stats.get("response_models", {}))
        self.cached_models.update(stats.get("cached_models", {}))

    def begin_row(self, row):
        self.data = row["qa"]

    def _note_usage(self, response):
        model = getattr(response, "model", None)
        if qa.nonblank(model):
            self.models[model] += 1
        usage = getattr(response, "usage", None)
        if usage is None:
            return
        for name in ("prompt_tokens", "completion_tokens", "input_tokens", "output_tokens", "total_tokens"):
            count = getattr(usage, name, None)
            if type(count) is int:
                self.usage[name] += count
        for name in ("input_tokens_details", "prompt_tokens_details",
                     "completion_tokens_details", "output_tokens_details"):
            details = getattr(usage, name, None)
            for key in ("cached_tokens", "reasoning_tokens"):
                count = getattr(details, key, None)
                if type(count) is int:
                    self.usage[key] += count

    def _complete(self, prompt, messages):
        llm = self.llm
        fmt = response_format(llm["structured_output"], prompt, self.schemas[prompt])
        options = {"model": llm["model"], **llm["request_options"]}
        self.counts["requests"] += 1
        if llm["api_mode"] == "chat_completions":
            if fmt is not None:
                if fmt["type"] == "json_schema":
                    fmt = {"type": "json_schema", "json_schema": qa.pick(fmt, ("name", "schema", "strict"))}
                options["response_format"] = fmt
            response = self.api.chat.completions.create(messages=messages, **options)
            self._note_usage(response)
            if not response.choices:
                raise RequestError("empty_completion")
            first = response.choices[0]
            if first.finish_reason == "length":
                raise RequestError("output_incomplete")
            if first.finish_reason != "stop" or getattr(first.message, "refusal", None):
                raise RequestError("provider_refusal_or_interruption")
            content = first.message.content
        else:
            if fmt is not None:
                options["text"] = {"format": fmt}
            response = self.api.responses.create(input=messages, **options)
            self._note_usage(response)
            if response.status == "incomplete":
                raise RequestError("output_incomplete")
            if response.status != "completed":
                raise RequestError("response_not_completed")
            content = response.output_text
        if not qa.nonblank(content):
            raise RequestError("empty_completion")
        return content, getattr(response, "model", None)

    def _fetch(self, prompt, messages, ids):
        for attempt in range(self.llm["max_retries"] + 1):
            wait = min(2 ** min(attempt, 5), 30)
            try:
                content, actual = self._complete(prompt, messages)
                data = qa.strict_loads(content)
                items = qa.schema.response_items(prompt, data, ids)
                return items, data, actual
            except APIStatusError as exc:
                if is_overflow(exc):
                    raise RequestError("context_overflow") from None
                code = f"http_{exc.status_code}"
                if exc.status_code in (401, 403, 404) or getattr(exc, "code", "") == "insufficient_quota":
                    raise RuntimeError(f"{code} from API. Check credentials, quota, model and endpoint") from None
                if exc.status_code not in (408, 409, 429) and exc.status_code < 500:
                    if exc.status_code in (400, 422):
                        raise RuntimeError(f"{code} from API. Check model, mode, schema and request options") from None
                    raise RequestError(code) from None
                retry_after = exc.response.headers.get("retry-after", "")
                if retry_after.isdigit():
                    wait = min(120, max(wait, int(retry_after)))
            except APIConnectionError:
                code = "connection_or_timeout"
            except OpenAIError:
                code = "provider_error"
            except qa.ContractError as exc:
                code = str(exc)
            except ValueError:
                code = "invalid_json_response"
            except (TypeError, AttributeError):
                raise RuntimeError("Check OpenAI SDK version, endpoint mode and request options") from None
            finally:
                self.run.checkpoint_api()
            if attempt == self.llm["max_retries"]:
                raise RequestError(code)
            self.counts["retries"] += 1
            time.sleep(wait)

    def request(self, prompt, payload, *, side="pair", batch="1", ids=()):
        if qa.fingerprint(payload["shared_context"]) != self.data["context_sha256"]:
            raise RequestError("context_mismatch")
        try:
            user = self.templates[prompt].render(
                payload_json=qa.canonical(payload), schema_json=qa.canonical(self.schemas[prompt])
            )
        except TemplateError:
            raise ValueError(f"Could not render {prompt}") from None
        messages = [{"role": "system", "content": self.system}, {"role": "user", "content": user}]
        # Hash the actual projection, including each ordered (qa_id, context, question)
        # for Q1 answers. The other side's hidden context is not an answer input.
        key = qa.fingerprint({
            "version": qa.VERSION, "config": self.config_hash, "stage": self.run.stage,
            "sample_id": self.data["sample_id"], "context_sha256": self.data["context_sha256"],
            "payload_sha256": qa.fingerprint(payload), "prompt": prompt, "side": side,
            "batch": batch, "messages": messages, "ids": list(ids),
        })
        self.run.cache.mkdir(parents=True, exist_ok=True)
        path = self.run.cache / f"{key}.json"
        if path.is_symlink():
            raise ValueError("Unexpected symlink in request cache")
        if self.pipe["resume"] and path.is_file():
            try:
                cache = qa.strict_loads(path.read_text(encoding="utf-8"))
                qa.require(isinstance(cache, dict) and cache.get("key") == key, "cache_key_error")
                data = cache["response"]
                qa.require(qa.fingerprint(data) == cache["response_sha256"], "cache_checksum_error")
                items = qa.schema.response_items(prompt, data, ids)
            except (KeyError, TypeError, ValueError):
                self.counts["invalid_cache"] += 1
            else:
                self.counts["cache_hits"] += 1
                model = cache.get("actual_model")
                if qa.nonblank(model):
                    self.cached_models[model] += 1
                return items

        items, data, actual = self._fetch(prompt, messages, ids)
        save_json(path, {"key": key, "prompt": prompt, "actual_model": actual,
                         "response_sha256": qa.fingerprint(data), "response": data})
        return items

    def generate(self, kind, payload):
        try:
            return self.request(kind.lower() + "_generate", payload)
        except RequestError as exc:
            self.run.issue(self.data, str(exc), type=kind, batch="1")
            return None

    def batches(self, kind, shared, entries, *, side="pair"):
        """Split only the list of questions/candidates. The original articles never change."""
        action = "review" if side == "pair" else "answer"
        prompt = kind.lower() + "_" + action
        field = "candidates" if action == "review" else "questions"
        size = self.pipe[f"questions_per_{action}_request"]

        def submit(chunk, batch):
            ids = [entry["qa_id"] for entry in chunk]
            try:
                items = self.request(prompt, {**shared, field: chunk}, side=side, batch=batch, ids=ids)
            except RequestError as exc:
                if str(exc) in ("context_overflow", "output_incomplete") and len(chunk) > 1:
                    mid = len(chunk) // 2
                    self.counts["split_batches"] += 1
                    yield from submit(chunk[:mid], batch + ".1")
                    yield from submit(chunk[mid:], batch + ".2")
                    return
                self.run.issue(self.data, str(exc), type=kind, side=side, batch=batch, qa_ids=ids)
                for qid in ids:
                    yield qid, None
                return
            for item in items:
                yield item["qa_id"], item

        for offset in range(0, len(entries), size):
            yield from submit(entries[offset:offset + size], str(offset // size + 1))
