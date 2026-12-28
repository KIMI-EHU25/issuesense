"""User commands for the dense model and product index."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from issuesense.config import load_settings
from issuesense.embeddings.download import BASE_URL
from issuesense.embeddings.index import (
    dense_index_config,
    index_directory,
    index_key_for_config,
    load_dense_index,
)
from issuesense.embeddings.product import (
    PRODUCT_INDEX_ROOT,
    build_is_active,
    build_product_dense,
    current_snapshot_texts,
)
from issuesense.embeddings.registry import (
    DENSE_SETTINGS,
    DenseSetting,
    get_models_dir,
    verify_model_files,
)
from issuesense.errors import IssueSenseError
from issuesense.safe_output import describe_failure

FINAL_SETTINGS = Path("eval/final-settings-r2b.json")


def final_dense_setting() -> DenseSetting:
    try:
        payload = json.loads(FINAL_SETTINGS.read_text())
        index = int(payload["dense"]["setting_index"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise IssueSenseError(
            "the frozen dense and hybrid evaluation setting is missing or invalid"
        ) from exc
    for setting in DENSE_SETTINGS:
        if setting.index == index:
            return setting
    raise IssueSenseError("the frozen dense and hybrid evaluation setting index is unknown")


def _device(parser: argparse.ArgumentParser) -> Any:
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "mps"),
        default="auto",
        help="dense inference device; auto prefers Mac MPS when available",
    )


def _build(args: argparse.Namespace) -> int:
    from issuesense.db import make_engine
    from issuesense.embeddings.runtime import load_runtime

    settings = load_settings()
    setting = final_dense_setting()
    engine = make_engine(settings.database_url)
    root = Path(args.index_root) if args.index_root else PRODUCT_INDEX_ROOT
    print(
        f"Building dense index for {args.repository}: dense setting {setting.index} "
        f"({setting.model_spec.key}-{setting.budget}), index root {root}"
    )
    try:
        runtime = load_runtime(setting.model_spec, device=args.device)
        print(f"Model loaded on {runtime.device}.", flush=True)

        def embed(batch: Any) -> Any:
            return runtime.embed(
                batch, budget=setting.budget, batch_size=min(args.batch_size, len(batch) or 1)
            )

        snapshot = current_snapshot_texts(engine, args.repository)
        lengths = runtime.token_lengths([item.text for item in snapshot])
        lengths_by_digest = {
            item.digest: int(length) for item, length in zip(snapshot, lengths, strict=True)
        }
        result = build_product_dense(
            engine,
            args.repository,
            setting,
            embed,
            index_root=root,
            batch_size=args.batch_size,
            progress=lambda message: print(message, flush=True),
            sort_key=lengths_by_digest.__getitem__,
        )
    finally:
        engine.dispose()
    print(
        "built "
        f"{result.repository}: {result.issue_count} issues, {result.unique_texts} texts, "
        f"new/changed embedded {result.new_or_changed_texts}, reused {result.reused_texts}, "
        f"{result.build_seconds:.2f}s, {result.index_bytes} bytes, index {result.index_key}"
    )
    return 0


def _download(args: argparse.Namespace) -> int:
    from issuesense.embeddings.download import download_model

    return download_model(
        models_dir=Path(args.models_dir) if args.models_dir else _models_dir_for_cli(),
        yes=args.yes,
        base_url=args.base_url,
    )


def _models_dir_for_cli() -> Path:
    try:
        return get_models_dir()
    except IssueSenseError as exc:
        raise IssueSenseError(
            "ISSUESENSE_MODELS_DIR is not configured; pass --models-dir or set it"
        ) from exc


def _status(args: argparse.Namespace) -> int:
    from sqlalchemy import select
    from sqlalchemy.orm import Session

    from issuesense.db import make_engine
    from issuesense.evaluation.search import content_fingerprint_repository
    from issuesense.models import EmbeddingIndex, Repository

    settings = load_settings()
    setting = final_dense_setting()
    engine = make_engine(settings.database_url)
    root = Path(args.index_root) if args.index_root else PRODUCT_INDEX_ROOT
    config = dense_index_config(setting, setting.model_spec)
    index_key = index_key_for_config(config)
    model_dir = Path(args.models_dir) if args.models_dir else None
    try:
        models = model_dir if model_dir is not None else _models_dir_for_cli()
        try:
            verify_model_files(models, setting.model_spec)
            model_state = "present (verified)"
            model_ready = True
        except IssueSenseError as exc:
            model_state = f"not ready ({exc})"
            model_ready = False
        print(
            f"model: {setting.model_spec.key} revision {setting.model_spec.revision} "
            f"-- {model_state}"
        )
        if not model_ready:
            print("  next: uv run python -m issuesense.embeddings download")
        print(f"dense setting: {setting.index} (budget {setting.budget})")
        print(f"index root: {root}")
        for repository in settings.allowed_repositories:
            owner, _, name = repository.partition("/")
            with Session(engine) as session:
                repo_id = session.scalar(
                    select(Repository.id).where(Repository.owner == owner, Repository.name == name)
                )
                row = None
                if repo_id is not None:
                    row = session.scalar(
                        select(EmbeddingIndex).where(
                            EmbeddingIndex.repository_id == repo_id,
                            EmbeddingIndex.index_key == index_key,
                        )
                    )
            content = None
            if repo_id is not None:
                try:
                    content = content_fingerprint_repository(engine, repository).fingerprint
                except IssueSenseError:
                    content = None
            directory = index_directory(root / repository.replace("/", "__"), config)
            active_build = build_is_active(directory)
            stale_building = row is not None and row.status == "building" and not active_build
            if row is None:
                state = "missing"
            elif row.status == "building" and active_build:
                state = "loading"
            elif stale_building:
                if not (directory / "manifest.json").is_file():
                    state = "missing"
                elif row.dimensions != int(config["dimensions"]) or (
                    content is not None and row.content_fingerprint != content
                ):
                    state = "incompatible"
                else:
                    state = "incompatible"
                    try:
                        old_index = load_dense_index(root / repository.replace("/", "__"), config)
                    except IssueSenseError:
                        pass
                    else:
                        snapshot = current_snapshot_texts(engine, repository)
                        if int(row.issue_count) == len(snapshot) and set(
                            old_index.text_digests
                        ) >= {item.digest for item in snapshot}:
                            state = "ready"
            elif row.dimensions != int(config["dimensions"]) or (
                content is not None and row.content_fingerprint != content
            ):
                state = "incompatible"
            elif not (directory / "manifest.json").is_file():
                state = "loading" if active_build else "missing"
            else:
                try:
                    load_dense_index(root / repository.replace("/", "__"), config)
                    state = "ready"
                except IssueSenseError:
                    state = "incompatible"
            print(f"{repository}: {state}", end="")
            if row is not None:
                print(f" -- issues {row.issue_count}, index {row.index_key}", end="")
            print()
            if state in {"missing", "incompatible"}:
                print(f"  next: uv run python -m issuesense.embeddings build {repository}")
            elif state == "ready" and stale_building:
                print(
                    "  next: the previous complete index is still usable; rerun "
                    "uv run python -m issuesense.embeddings build "
                    f"{repository} to finish the interrupted rebuild"
                )
            elif state == "loading":
                print("  next: wait for the running build to finish")
    finally:
        engine.dispose()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m issuesense.embeddings",
        description="Manage the pinned dense model and product dense index.",
    )
    commands = parser.add_subparsers(dest="command")

    download = commands.add_parser("download", help="download and verify the pinned granite model")
    download.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    download.add_argument("--models-dir", help="destination models directory")
    download.add_argument("--base-url", default=BASE_URL)
    download.set_defaults(run=_download)

    build = commands.add_parser(
        "build", help="build the current-snapshot dense index for a repository"
    )
    build.add_argument("repository", help="stored GitHub owner/name")
    build.add_argument("--index-root", default=str(PRODUCT_INDEX_ROOT))
    build.add_argument("--batch-size", type=int, default=8)
    _device(build)
    build.set_defaults(run=_build)

    status = commands.add_parser("status", help="show dense model and index status")
    status.add_argument("--index-root", default=str(PRODUCT_INDEX_ROOT))
    status.add_argument("--models-dir")
    status.set_defaults(run=_status)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "run"):
        parser.print_help()
        return 2
    try:
        return int(args.run(args))
    except KeyboardInterrupt:
        print("Interrupted. Rerun build to resume from saved parts.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"error: {describe_failure(exc)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
