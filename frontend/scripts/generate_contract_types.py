#!/usr/bin/env python3
"""Generate frontend/src/contracts.ts from the frozen contract JSON schema.

Run from the repository root or from frontend/:

    python3 frontend/scripts/generate_contract_types.py
    python3 frontend/scripts/generate_contract_types.py --check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = ROOT / "docs" / "contracts" / "v1.schema.json"
OUTPUT_PATH = ROOT / "frontend" / "src" / "contracts.ts"


def ts_type(schema: dict[str, Any]) -> str:
    if "$ref" in schema:
        return str(schema["$ref"]).rsplit("/", 1)[-1]
    if "enum" in schema:
        return " | ".join(json.dumps(value) for value in schema["enum"])
    if "anyOf" in schema:
        return " | ".join(ts_type(part) for part in schema["anyOf"])
    kind = schema.get("type")
    if kind == "string":
        return "string"
    if kind in {"integer", "number"}:
        return "number"
    if kind == "boolean":
        return "boolean"
    if kind == "null":
        return "null"
    if kind == "array":
        return f"Array<{ts_type(schema.get('items', {}))}>"
    if kind == "object":
        return "Record<string, unknown>"
    raise ValueError(f"unsupported schema node: {schema!r}")


def render_contract_types(schema: dict[str, Any]) -> str:
    definitions = schema["$defs"]
    lines: list[str] = [
        "/**",
        " * Generated from docs/contracts/v1.schema.json.",
        " * Do not edit by hand: run `npm run generate:types` in frontend/.",
        f" * Schema SHA-256: {schema_digest(schema)}",
        " */",
        "",
        "/* eslint-disable */",
        "",
    ]
    for name in sorted(definitions):
        definition = definitions[name]
        if "enum" in definition:
            values = " | ".join(json.dumps(value) for value in definition["enum"])
            lines.append(f"export type {name} = {values};")
            lines.append("")
            continue
        if definition.get("type") != "object":
            lines.append(f"export type {name} = {ts_type(definition)};")
            lines.append("")
            continue
        required = set(definition.get("required", []))
        lines.append(f"export interface {name} {{")
        for property_name, property_schema in definition.get("properties", {}).items():
            optional = "" if property_name in required else "?"
            lines.append(f"  readonly {property_name}{optional}: {ts_type(property_schema)};")
        lines.append("}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def schema_digest(schema: dict[str, Any]) -> str:
    encoded = json.dumps(schema, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if output is stale")
    args = parser.parse_args(argv)
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    rendered = render_contract_types(schema)
    if args.check:
        current = OUTPUT_PATH.read_text(encoding="utf-8") if OUTPUT_PATH.exists() else ""
        if current != rendered:
            print("frontend/src/contracts.ts is stale; run npm run generate:types", file=sys.stderr)
            return 1
        print("contract types are current")
        return 0
    OUTPUT_PATH.write_text(rendered, encoding="utf-8")
    print(f"wrote {OUTPUT_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
