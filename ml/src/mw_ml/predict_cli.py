"""Command-line inference tool for single-run JSON predictions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pydantic import ValidationError

from mw_ml.inference import DEFAULT_MANIFEST_PATH, DEFAULT_MODEL_PATH, Predictor


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Predict machine failure probability for one JSON telemetry run.",
        epilog=(
            "Example:\n"
            "  python -m mw_ml.predict_cli '{\"type\": \"L\", \"air_temperature_k\": 298.1, "
            "\"process_temperature_k\": 308.6, \"rotational_speed_rpm\": 1551, "
            "\"torque_nm\": 42.8, \"tool_wear_min\": 20}'"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "json_input",
        nargs="?",
        help="JSON string representing a single machine run.",
    )
    source_group.add_argument(
        "--file",
        type=Path,
        help="Path to a JSON file containing a single machine run.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Path to serialized model joblib (default: {DEFAULT_MODEL_PATH}).",
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help=f"Path to model manifest JSON (default: {DEFAULT_MANIFEST_PATH}).",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip SHA-256 verification before loading model.joblib.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for single-run JSON prediction."""
    args = build_parser().parse_args(argv)

    if args.file is not None:
        if not args.file.exists():
            print(f"Error: input file not found: {args.file}", file=sys.stderr)
            return 1
        raw_text = args.file.read_text(encoding="utf-8")
    else:
        raw_text = str(args.json_input)

    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        print(f"Invalid JSON input: {exc}", file=sys.stderr)
        return 2

    if not isinstance(payload, dict):
        print("Input JSON must decode to a single object representing one run.", file=sys.stderr)
        return 2

    try:
        predictor = Predictor.load(
            args.model_path,
            manifest_path=args.manifest_path,
            verify=not args.no_verify,
        )
        result = predictor.predict_one(payload)
    except ValidationError as exc:
        print(exc.json(indent=2), file=sys.stderr)
        return 2

    print(result.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
