"""Structured logs and metrics helpers (docs/adr/0023)."""
import io
import json
import logging

from infra.observability import (
    JsonFormatter,
    job_id_var,
    request_id_from,
    request_id_var,
)


def emit(msg, **extra) -> dict:
    out = io.StringIO()
    handler = logging.StreamHandler(out)
    handler.setFormatter(JsonFormatter())
    log = logging.getLogger("lal.test.json")
    log.handlers[:] = [handler]
    log.propagate = False
    log.setLevel("INFO")
    log.info(msg, extra=extra)
    return json.loads(out.getvalue())


def test_a_log_line_is_one_json_object_with_the_ids():
    tokens = request_id_var.set("req-1"), job_id_var.set("job-2")
    try:
        line = emit("job finished", kind="export", duration_ms=12.5)
    finally:
        request_id_var.reset(tokens[0])
        job_id_var.reset(tokens[1])
    assert line["msg"] == "job finished" and line["level"] == "INFO" and line["logger"] == "lal.test.json"
    assert (line["request_id"], line["job_id"], line["kind"], line["duration_ms"]) == ("req-1", "job-2", "export", 12.5)
    assert emit("outside")["request_id"] is None


def test_request_ids_from_headers_are_kept_only_when_sane():
    assert request_id_from("abc-123_x.y") == "abc-123_x.y"
    for bad in (None, "", "a" * 65, "with space", "new\nline", "<script>"):
        made = request_id_from(bad)
        assert made != bad and len(made) == 32


def test_the_request_id_rides_in_the_payload_but_not_in_the_dedupe_key():
    from infra.tasks import dedupe_key, with_request_id

    token = request_id_var.set("r1")
    try:
        p = with_request_id({"a": 1})
    finally:
        request_id_var.reset(token)
    assert p == {"a": 1, "request_id": "r1"} and with_request_id({"a": 1}) == {"a": 1}
    assert dedupe_key("export", p) == dedupe_key("export", {"a": 1, "request_id": "other"}) == dedupe_key("export", {"a": 1})
