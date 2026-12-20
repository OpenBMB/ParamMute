#!/usr/bin/env python3
"""Standalone integrity checker for local CoFaithfulQA benchmark data files.

The evaluation scripts in this repository (``parammute/eval_cofaithfulqa.py``,
``src/3_evaluate/eval_CoFaithfulQA.py``) consume CoFaithfulQA data files,
which are distributed as JSON arrays or JSON Lines records.  Unparsable lines,
records with missing or blank fields, and duplicate questions (including
accidental train/test overlap across files) silently invalidate benchmark
results.  This script checks a local copy of the data, reports every violation
it finds, and exits non-zero when any occurred.

Only the Python standard library is used, so the script runs offline in any
environment and adds no dependencies.

Examples:
    python parammute/validate_cofaithfulqa.py --data cofaithfulqa_test.jsonl
    python parammute/validate_cofaithfulqa.py --data data_dir --key question
    python parammute/validate_cofaithfulqa.py --data split.json --fields question,answer
"""

import argparse
import json
import sys
from pathlib import Path

DATA_SUFFIXES = (".json", ".jsonl")
DEFAULT_KEY = "question"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Integrity-check local CoFaithfulQA data files (.json/.jsonl): "
            "JSON parse errors, missing or empty required fields, and "
            "duplicate records on a configurable key."
        )
    )
    parser.add_argument(
        "--data",
        required=True,
        help="Path to a .json/.jsonl file, or a directory containing such files.",
    )
    parser.add_argument(
        "--fields",
        default=None,
        help=(
            "Comma-separated list of required fields. "
            "Default: the field set of the first record of each file."
        ),
    )
    parser.add_argument(
        "--key",
        default=None,
        help=(
            "Field used for duplicate detection. "
            "Default: '%s' (checked only for records that contain it)." % DEFAULT_KEY
        ),
    )
    return parser.parse_args(argv)


def collect_files(data_path):
    """Return the list of data files to check, in a deterministic order."""
    path = Path(data_path)
    if path.is_dir():
        files = sorted(
            child
            for child in path.iterdir()
            if child.is_file() and child.suffix in DATA_SUFFIXES
        )
        if not files:
            raise SystemExit("error: no .json or .jsonl files found in directory: %s" % path)
        return files
    if not path.is_file():
        raise SystemExit("error: data path does not exist: %s" % path)
    if path.suffix not in DATA_SUFFIXES:
        raise SystemExit("error: unsupported file extension (expected .json or .jsonl): %s" % path)
    return [path]


def iter_records(path):
    """Yield ``(location, record, error)`` tuples for one data file.

    ``location`` is a human-readable position ("line N" for JSON Lines files,
    "record N" for JSON arrays).  Exactly one of ``record`` and ``error`` is
    non-None.
    """
    if path.suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    yield ("line %d" % line_number, None, "invalid JSON: %s" % exc.msg)
                    continue
                yield ("line %d" % line_number, record, None)
        return
    text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        yield ("line %d" % exc.lineno, None, "invalid JSON: %s" % exc.msg)
        return
    if isinstance(data, dict):
        # Tolerate a single-record JSON object as a one-element dataset.
        yield ("record 0", data, None)
        return
    if not isinstance(data, list):
        yield ("line 1", None, "top-level JSON value is not an array of records")
        return
    for index, record in enumerate(data):
        yield ("record %d" % index, record, None)


def dedup_value(value):
    """Return a hashable representation of a record's key value."""
    try:
        hash(value)
    except TypeError:
        return json.dumps(value, sort_keys=True)
    return value


def check_file(path, explicit_fields, key, seen, violations):
    """Validate one file; return its number of well-formed records.

    ``seen`` maps key values to the ``(path, location)`` of their first
    occurrence and is shared across files, so cross-file duplicates (e.g.
    train/test leakage when a directory is passed) are also reported.
    """
    required_fields = explicit_fields
    record_count = 0
    for location, record, error in iter_records(path):
        if error is not None:
            violations.append("%s: %s: %s" % (path, location, error))
            continue
        if not isinstance(record, dict):
            violations.append("%s: %s: record is not a JSON object" % (path, location))
            continue
        if required_fields is None:
            required_fields = sorted(record.keys())
        for field in required_fields:
            if field not in record:
                violations.append("%s: %s: missing required field '%s'" % (path, location, field))
            elif isinstance(record[field], str) and not record[field].strip():
                violations.append(
                    "%s: %s: field '%s' is empty or whitespace-only" % (path, location, field)
                )
        record_count += 1
        if key in record:
            value = dedup_value(record[key])
            if value in seen:
                first_path, first_location = seen[value]
                violations.append(
                    "%s: %s: duplicate %s %r (first seen at %s: %s)"
                    % (path, location, key, value, first_path, first_location)
                )
            else:
                seen[value] = (path, location)
    return record_count


def main(argv=None):
    args = parse_args(argv)
    files = collect_files(args.data)
    explicit_fields = None
    if args.fields:
        explicit_fields = [field.strip() for field in args.fields.split(",") if field.strip()]
        if not explicit_fields:
            raise SystemExit("error: --fields did not contain any field names")
    key = args.key or DEFAULT_KEY
    violations = []
    seen = {}
    total_records = 0
    for path in files:
        total_records += check_file(path, explicit_fields, key, seen, violations)
    print("Checked %d file(s), %d record(s)." % (len(files), total_records))
    if not seen:
        print("note: no record contained the field '%s'; duplicate check skipped." % key)
    if violations:
        print("Found %d violation(s):" % len(violations))
        for violation in violations:
            print("  - %s" % violation)
        return 1
    print("No violations found.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
