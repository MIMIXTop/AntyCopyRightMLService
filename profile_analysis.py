from __future__ import annotations

import argparse
import cProfile
import io
import json
import pstats
import time
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.RequestModels.requests import AnalysisRequest, DocumentRequest
from app.TextAnalysis.text_operations import analyze_documents


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = PROJECT_ROOT / "sample_request.json"
DEFAULT_PROFILE = PROJECT_ROOT / "profile.prof"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Profile TextAnalysis.analyze_documents on a JSON request.",
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Path to JSON request. Supports either a list of documents or an AnalysisRequest object.",
    )
    parser.add_argument(
        "-o",
        "--profile-output",
        type=Path,
        default=DEFAULT_PROFILE,
        help="Path where cProfile binary stats will be written.",
    )
    parser.add_argument(
        "--stats-output",
        type=Path,
        help="Optional path for a readable pstats report.",
    )
    parser.add_argument(
        "--result-output",
        type=Path,
        help="Optional path for the analysis JSON result.",
    )
    parser.add_argument(
        "--sort",
        default="cumtime",
        choices=("calls", "cumulative", "cumtime", "file", "filename", "line", "module", "name", "nfl", "pcalls", "stdname", "time", "tottime"),
        help="pstats sorting key.",
    )
    parser.add_argument(
        "--limit",
        default=40,
        type=int,
        help="How many rows to print from pstats.",
    )
    parser.add_argument(
        "--filter",
        default=None,
        help="Optional pstats text filter, for example 'TextAnalysis'.",
    )
    parser.add_argument(
        "--repeat",
        default=1,
        type=int,
        help="Run analysis several times inside one profiling session.",
    )
    parser.add_argument(
        "--jobs",
        default=None,
        type=int,
        help="Override worker process count. Use 1 for cleaner profiling.",
    )
    parser.add_argument(
        "--document-limit",
        default=None,
        type=int,
        help="Override request.options.document_limit.",
    )
    parser.add_argument(
        "--strict-titles",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override request.options.strict_titles.",
    )
    parser.add_argument(
        "--titles",
        nargs="+",
        default=None,
        help="Analyze only selected section titles.",
    )
    parser.add_argument(
        "--quiet-result",
        action="store_true",
        help="Do not print the short analysis summary after profiling.",
    )
    return parser.parse_args()


def load_json(path: Path) -> Any:
    with path.expanduser().resolve().open("r", encoding="utf-8") as file:
        return json.load(file)


def parse_request(raw: Any) -> tuple[list[DocumentRequest], dict[str, Any]]:
    if isinstance(raw, list):
        documents = [DocumentRequest.model_validate(item) for item in raw]
        return documents, {
            "strict_titles": False,
            "titles": None,
            "document_limit": 7,
            "jobs": 0,
        }

    request = AnalysisRequest.model_validate(raw)
    return request.documents, {
        "strict_titles": request.options.strict_titles,
        "titles": request.options.titles,
        "document_limit": request.options.document_limit,
        "jobs": 0,
    }


def apply_overrides(options: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    updated = dict(options)

    if args.jobs is not None:
        updated["jobs"] = args.jobs
    if args.document_limit is not None:
        updated["document_limit"] = args.document_limit
    if args.strict_titles is not None:
        updated["strict_titles"] = args.strict_titles
    if args.titles is not None:
        updated["titles"] = args.titles

    return updated


def run_analysis(
    documents: list[DocumentRequest],
    options: dict[str, Any],
    repeat: int,
) -> dict[str, Any]:
    if repeat < 1:
        raise ValueError("--repeat must be greater than zero.")

    result: dict[str, Any] | None = None
    for _ in range(repeat):
        result = analyze_documents(documents, **options)

    if result is None:
        raise RuntimeError("Analysis did not run.")
    return result


def build_stats_report(
    profiler: cProfile.Profile,
    sort_key: str,
    row_limit: int,
    text_filter: str | None,
) -> str:
    stream = io.StringIO()
    stats = pstats.Stats(profiler, stream=stream).strip_dirs().sort_stats(sort_key)

    if text_filter:
        stats.print_stats(text_filter, row_limit)
    else:
        stats.print_stats(row_limit)

    return stream.getvalue()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def print_summary(
    input_path: Path,
    profile_path: Path,
    result: dict[str, Any],
    elapsed_seconds: float,
    repeat: int,
) -> None:
    print("\nSummary")
    print(f"  input: {input_path}")
    print(f"  profile: {profile_path}")
    print(f"  elapsed: {elapsed_seconds:.3f}s")
    print(f"  repeat: {repeat}")
    print(f"  documents: {result.get('documents')}")
    print(f"  fragments: {result.get('fragments')}")
    print(f"  comparable_sections: {result.get('comparable_sections')}")
    print(f"  worker_count: {result.get('worker_count')}")
    print(f"  message: {result.get('message')}")

    overall = result.get("overall_summary")
    if isinstance(overall, dict):
        print(f"  overall_similarity: {overall.get('similarity')}")
        print(f"  total_sentence_pairs: {overall.get('total_sentence_pairs')}")


def main() -> int:
    args = parse_args()
    input_path = args.input.expanduser().resolve()
    profile_path = args.profile_output.expanduser().resolve()

    try:
        documents, request_options = parse_request(load_json(input_path))
        options = apply_overrides(request_options, args)
    except (OSError, json.JSONDecodeError, ValidationError) as error:
        print(f"Failed to read request: {error}")
        return 2

    profiler = cProfile.Profile()
    started_at = time.perf_counter()
    try:
        profiler.enable()
        result = run_analysis(documents, options, args.repeat)
        profiler.disable()
    except Exception:
        profiler.disable()
        raise
    elapsed_seconds = time.perf_counter() - started_at

    profile_path.parent.mkdir(parents=True, exist_ok=True)
    profiler.dump_stats(profile_path)

    report = build_stats_report(
        profiler=profiler,
        sort_key=args.sort,
        row_limit=args.limit,
        text_filter=args.filter,
    )
    print(report)

    if args.stats_output:
        stats_path = args.stats_output.expanduser().resolve()
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        stats_path.write_text(report, encoding="utf-8")

    if args.result_output:
        write_json(args.result_output.expanduser().resolve(), result)

    if not args.quiet_result:
        print_summary(input_path, profile_path, result, elapsed_seconds, args.repeat)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
