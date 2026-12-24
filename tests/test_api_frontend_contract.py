"""Static contract checks between the Python contract and the page sources."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from types import ModuleType
from typing import Any

from issuesense.contracts import LABEL_TEXT

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
SCHEMA_PATH = ROOT / "docs" / "contracts" / "v1.schema.json"


def _load_generator() -> ModuleType:
    path = FRONTEND / "scripts" / "generate_contract_types.py"
    spec = importlib.util.spec_from_file_location("generate_contract_types", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_page_label_texts_match_contract_label_text() -> None:
    page = json.loads((FRONTEND / "src" / "labels.json").read_text(encoding="utf-8"))
    expected = {label.value: text for label, text in LABEL_TEXT.items()}
    assert page == expected
    assert page["not_checked"] == "Evidence not checked"
    assert "Fixed" not in page.values()


def test_generated_types_match_the_schema_and_are_current() -> None:
    generator = _load_generator()
    schema: dict[str, Any] = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    rendered = generator.render_contract_types(schema)
    committed = (FRONTEND / "src" / "contracts.ts").read_text(encoding="utf-8")
    assert committed == rendered
    for name in schema["$defs"]:
        assert f"export type {name} =" in committed or f"export interface {name} {{" in committed


def test_frontend_dependencies_are_exactly_pinned_and_locked() -> None:
    package = json.loads((FRONTEND / "package.json").read_text(encoding="utf-8"))
    locked = json.loads((FRONTEND / "package-lock.json").read_text(encoding="utf-8"))
    pin = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+$")
    for group in ("dependencies", "devDependencies"):
        for name, version in package[group].items():
            assert pin.fullmatch(version), f"{name} is not pinned: {version}"
            assert locked["packages"][""][group][name] == version
    assert locked["packages"][""]["dependencies"]["react"] == "19.2.0"


def test_page_sources_do_not_load_remote_scripts_or_fonts() -> None:
    html = (FRONTEND / "index.html").read_text(encoding="utf-8")
    styles = (FRONTEND / "src" / "styles.css").read_text(encoding="utf-8")
    assert "http://" not in html
    assert "https://" not in html
    assert "@import" not in styles
    assert "url(http" not in styles
    assert "fonts.googleapis" not in styles


def test_page_sources_do_not_show_scores_percentages_or_fixed_status() -> None:
    sources = []
    for path in (FRONTEND / "src").rglob("*"):
        if not path.is_file() or path.suffix not in {".ts", ".tsx", ".json", ".css"}:
            continue
        if path.name.endswith(".test.tsx") or "test" in path.parts:
            continue
        sources.append(path.read_text(encoding="utf-8"))
    joined = "\n".join(sources)
    assert "Fixed" not in joined
    assert "score" not in joined.lower()
    assert "confidence" not in joined.lower()


def test_built_page_is_committed_and_has_no_inline_script() -> None:
    static = ROOT / "src" / "issuesense" / "api" / "static"
    html = (static / "index.html").read_text(encoding="utf-8")
    assert 'src="/assets/' in html
    script_bodies = re.findall(r"<script[^>]*>(.*?)</script>", html, re.DOTALL)
    assert script_bodies
    assert all(body.strip() == "" for body in script_bodies)
    assert "http://" not in html
    assert "https://" not in html
    assert list((static / "assets").glob("*.js"))
    assert list((static / "assets").glob("*.css"))
