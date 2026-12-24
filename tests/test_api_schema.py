"""Validate actual API answers against the frozen contract JSON schema.

The project has no runtime JSON Schema dependency, so this module contains the
small validator needed for the keywords present in v1.schema.json.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy.engine import Engine

from issuesense.config import Settings
from issuesense.contracts import IndexStatus, contract_schema
from tests.contract_fakes import FIXTURE_REPOSITORY, FakeRetriever
from tests.test_api_support import fixture_client, seed_fixture_issues

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "docs" / "contracts" / "v1.schema.json"
EXPECTED_SCHEMA_SHA256 = "e285760239ddce9de0eb189a2a0c70a4b5e843991524d2ca12c39149f3dc5443"


class SchemaViolation(AssertionError):
    pass


def _resolve(root: dict[str, Any], reference: str) -> dict[str, Any]:
    assert reference.startswith("#/")
    node: Any = root
    for part in reference[2:].split("/"):
        node = node[part.replace("~1", "/").replace("~0", "~")]
    assert isinstance(node, dict)
    return node


def _fail(path: str, message: str) -> None:
    raise SchemaViolation(f"{path}: {message}")


def validate(instance: Any, schema: dict[str, Any], root: dict[str, Any], path: str = "$") -> None:
    if "$ref" in schema:
        validate(instance, _resolve(root, schema["$ref"]), root, path)
        return
    if "anyOf" in schema:
        for candidate in schema["anyOf"]:
            try:
                validate(instance, candidate, root, path)
            except SchemaViolation:
                continue
            return
        _fail(path, f"{instance!r} matches none of anyOf")
    if "enum" in schema and instance not in schema["enum"]:
        _fail(path, f"{instance!r} is not in {schema['enum']!r}")

    kind = schema.get("type")
    if kind == "null":
        if instance is not None:
            _fail(path, "expected null")
        return
    if kind == "string":
        if not isinstance(instance, str):
            _fail(path, "expected a string")
        if "minLength" in schema and len(instance) < schema["minLength"]:
            _fail(path, "string is too short")
        if "maxLength" in schema and len(instance) > schema["maxLength"]:
            _fail(path, "string is too long")
        if "pattern" in schema and re.search(schema["pattern"], instance) is None:
            _fail(path, "string does not match the pattern")
        if schema.get("format") == "date-time":
            try:
                datetime.fromisoformat(instance.replace("Z", "+00:00"))
            except ValueError:
                _fail(path, "invalid date-time")
        return
    if kind == "integer":
        if isinstance(instance, bool) or not isinstance(instance, int):
            _fail(path, "expected an integer")
    elif kind == "number":
        if isinstance(instance, bool) or not isinstance(instance, (int, float)):
            _fail(path, "expected a number")
    elif kind == "boolean":
        if not isinstance(instance, bool):
            _fail(path, "expected a boolean")
    elif kind == "array":
        if not isinstance(instance, list):
            _fail(path, "expected an array")
        if "minItems" in schema and len(instance) < schema["minItems"]:
            _fail(path, "array is too short")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            _fail(path, "array is too long")
        if "items" in schema:
            for index, item in enumerate(instance):
                validate(item, schema["items"], root, f"{path}[{index}]")
        return
    elif kind == "object":
        if not isinstance(instance, dict):
            _fail(path, "expected an object")
        properties = schema.get("properties", {})
        for required in schema.get("required", []):
            if required not in instance:
                _fail(path, f"missing required property {required!r}")
        if schema.get("additionalProperties") is False:
            extra = set(instance) - set(properties)
            if extra:
                _fail(path, f"unexpected properties {sorted(extra)!r}")
        for key, value in instance.items():
            if key in properties:
                validate(value, properties[key], root, f"{path}.{key}")
        return
    elif kind is not None:
        _fail(path, f"unsupported schema type {kind!r}")

    if "minimum" in schema and instance < schema["minimum"]:
        _fail(path, "number is below the minimum")
    if "maximum" in schema and instance > schema["maximum"]:
        _fail(path, "number is above the maximum")


def _validate_named(instance: Any, name: str) -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    assert schema["$defs"][name]
    validate(instance, schema["$defs"][name], schema)


def test_frozen_schema_hash_and_contract_schema_are_unchanged() -> None:
    raw = SCHEMA_PATH.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == EXPECTED_SCHEMA_SHA256
    assert json.loads(raw) == contract_schema()


def test_search_response_validates_against_the_contract_schema(
    clean_db: Engine, test_settings: Settings
) -> None:
    seed_fixture_issues(clean_db)
    with fixture_client(clean_db, test_settings) as client:
        response = client.post(
            "/api/v1/search",
            json={"repository": FIXTURE_REPOSITORY, "query": "widget cache"},
        )
    assert response.status_code == 200
    _validate_named(response.json(), "SearchResponse")
    # Explicitly validate the nested public model too.
    _validate_named(response.json()["results"][0]["evidence"], "IssueEvidence")
    _validate_named(response.json()["results"][0]["issue"], "IssueSummary")


def test_all_endpoint_answers_validate_against_the_contract_schema(
    clean_db: Engine, test_settings: Settings
) -> None:
    seed_fixture_issues(clean_db)
    with fixture_client(clean_db, test_settings) as client:
        repositories = client.get("/api/v1/repositories")
        issue = client.get("/api/v1/issues/example/widgets/1")
        evidence = client.get("/api/v1/issues/example/widgets/1/evidence")
        ready = client.get("/health/ready")
        error = client.post(
            "/api/v1/search",
            json={"repository": FIXTURE_REPOSITORY, "query": " "},
        )
    assert repositories.status_code == 200
    for item in repositories.json():
        _validate_named(item, "RepositorySummary")
    assert issue.status_code == 200
    _validate_named(issue.json(), "IssueDetail")
    assert evidence.status_code == 200
    _validate_named(evidence.json(), "IssueEvidence")
    assert ready.status_code == 200
    _validate_named(ready.json(), "ReadinessResponse")
    assert error.status_code == 422
    _validate_named(error.json(), "ErrorResponse")


def test_not_ready_health_answer_also_validates(clean_db: Engine, test_settings: Settings) -> None:
    seed_fixture_issues(clean_db)
    with fixture_client(
        clean_db, test_settings, retriever=FakeRetriever(status=IndexStatus.MISSING)
    ) as client:
        response = client.get("/health/ready")
    assert response.status_code == 503
    _validate_named(response.json(), "ReadinessResponse")
    assert response.json()["indexes"][0]["status"] == "missing"
