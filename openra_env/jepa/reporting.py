"""Shared protocol checks for JEPA evaluation and comparison reports.

Evaluation reports are evidence only when the protocol they claim is valid and
consistent. These helpers centralise that check so the evaluator, summarizer and
baseline comparator cannot silently disagree about what a report means.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Iterable

PROTOCOL_KEYS = (
    "action_context_mode",
    "open_loop_valid",
    "shuffle_seed",
    "seq_len",
    "image_size",
    "visibility_mode",
    "require_commands",
    "min_command_transitions",
    "frame_stride",
)

ACTION_CONTEXT_MODES = frozenset({"initial", "none", "teacher"})

REQUIRED_SOURCE_KEYS = frozenset(
    {
        "source_model.py",
        "source_dataset.py",
        "source_train.py",
        "source_recording.py",
        "source_reporting.py",
        "source_collection/validation.py",
    }
)

DATA_FILES = (
    "splits/train.json",
    "splits/val.json",
    "splits/test.json",
    "episode_index.jsonl",
    "dataset_meta.json",
)


def execution_environment(
    repo_root: str | Path,
    *,
    torch_version: str | None = None,
    cuda_version: str | None = None,
) -> dict:
    """Record a compact, non-secret execution-environment snapshot.

    This is provenance, not an immutable environment: it cannot prove that a
    later process used the same libraries. It makes obvious drift visible.
    """
    root = Path(repo_root)
    result = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch_version,
        "cuda": cuda_version,
    }
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            text=True,
            capture_output=True,
            check=True,
        ).stdout.strip()
        # Scope the dirty/diff snapshot to executable code. Documentation edits
        # must not make two otherwise identical evaluation runs look like
        # different code environments.
        code_paths = ["openra_env", "scripts", "tests"]
        status = subprocess.run(
            ["git", "status", "--porcelain", "--", *code_paths],
            cwd=root,
            text=True,
            capture_output=True,
            check=True,
        ).stdout
        diff = subprocess.run(
            ["git", "diff", "--binary", "--", *code_paths],
            cwd=root,
            text=True,
            capture_output=True,
            check=True,
        ).stdout
        result["git_commit"] = commit
        result["git_dirty"] = bool(status.strip())
        result["git_diff_sha256"] = hashlib.sha256(
            diff.encode("utf-8")
        ).hexdigest()
    except (OSError, subprocess.SubprocessError):
        result["git_commit"] = None
        result["git_dirty"] = None
        result["git_diff_sha256"] = None
    return result


class ProtocolError(ValueError):
    """Raised when an evaluation report cannot support the requested claim."""


def data_files(protocol: dict | None) -> dict | None:
    data = (protocol or {}).get("data")
    return data.get("files") if isinstance(data, dict) else None


def protocol_fingerprint(protocol: dict | None) -> dict:
    """Return the fields that define what a report evaluated."""
    protocol = protocol or {}
    fingerprint = {key: protocol.get(key) for key in PROTOCOL_KEYS}
    # Split-manifest hashes, not the absolute dataset path, define the
    # evaluation data. This permits moved-but-identical datasets while
    # rejecting different split assignments.
    fingerprint["data_files"] = data_files(protocol)
    return fingerprint


def check_report_protocol(
    protocol: dict | None,
    *,
    source: str = "report",
    require_open_loop: bool = True,
) -> None:
    """Reject reports that cannot support an open-loop action claim."""
    if not isinstance(protocol, dict):
        raise ProtocolError(f"{source}: missing protocol block")

    context_mode = protocol.get("action_context_mode")
    if context_mode not in ACTION_CONTEXT_MODES:
        raise ProtocolError(
            f"{source}: unsupported action_context_mode {context_mode!r}; "
            f"expected one of {sorted(ACTION_CONTEXT_MODES)}"
        )

    if require_open_loop:
        if protocol.get("open_loop_valid") is not True:
            raise ProtocolError(
                f"{source}: open_loop_valid is not true; the report must not be "
                "used for open-loop or action-conditioning claims"
            )
        if context_mode == "teacher":
            raise ProtocolError(
                f"{source}: teacher action grounding leaks future observations"
            )

    files = data_files(protocol)
    if not files:
        raise ProtocolError(f"{source}: missing data/split fingerprint")
    missing = [name for name in DATA_FILES if not files.get(name)]
    if missing:
        raise ProtocolError(
            f"{source}: incomplete data/split fingerprint (missing {missing})"
        )

    normalization = protocol.get("normalization")
    if not isinstance(normalization, dict) or not normalization:
        raise ProtocolError(f"{source}: missing normalization fingerprint")


def check_consistent_protocols(
    protocols: Iterable[dict | None],
    *,
    require_open_loop: bool = True,
) -> dict:
    """Validate every protocol and require one shared evaluation definition."""
    protocols = list(protocols)
    if not protocols:
        raise ProtocolError("no evaluation reports supplied")
    for index, protocol in enumerate(protocols):
        check_report_protocol(
            protocol,
            source=f"report[{index}]",
            require_open_loop=require_open_loop,
        )
    fingerprints = [protocol_fingerprint(protocol) for protocol in protocols]
    first = fingerprints[0]
    if any(fingerprint != first for fingerprint in fingerprints[1:]):
        raise ProtocolError(
            "evaluation reports use different protocols or data/split "
            f"fingerprints: {json.dumps(fingerprints, sort_keys=True)}"
        )
    content_digests = [
        ((protocol or {}).get("data") or {}).get("episode_content_sha256")
        for protocol in protocols
    ]
    if any(content_digests):
        if not all(content_digests):
            raise ProtocolError(
                "evaluation reports mix complete and manifest-only data "
                "fingerprints; rerun the older reports with current code"
            )
        if len(set(content_digests)) != 1:
            raise ProtocolError(
                "evaluation reports use different episode-content digests"
            )
    return first


def evaluator_source_summary(protocols: Iterable[dict | None]) -> dict:
    """Check that every report was produced by the same evaluator source."""
    protocols = list(protocols)
    hashes = [
        (protocol or {}).get("evaluator_sources") or {}
        for protocol in protocols
    ]
    keys = sorted({key for values in hashes for key in values})
    missing = [index for index, values in enumerate(hashes) if not values]
    inconsistent = {
        key: [values.get(key) for values in hashes]
        for key in keys
        if len({values.get(key) for values in hashes}) > 1
    }
    return {
        "keys": keys,
        "missing_reports": missing,
        "inconsistent": inconsistent,
        "consistent": bool(protocols)
        and not missing
        and bool(keys)
        and not inconsistent,
    }


def _source_hashes(protocol: dict | None, key: str) -> dict:
    value = (protocol or {}).get(key)
    return value if isinstance(value, dict) else {}


def source_hash_summary(protocols: Iterable[dict | None]) -> dict:
    """Aggregate action and no-action source hashes across every run.

    A set of runs is only a frozen-code A/B when both members of every pair
    record the same non-null hash for every source file. Action and no-action
    hashes must also agree with each other within each run. Missing or partial
    hashes are reported as drift, never treated as equal.
    """
    protocols = list(protocols)
    action_keys = {
        key
        for protocol in protocols
        for key in _source_hashes(protocol, "source_hashes")
        if key.startswith("source_")
    }
    noaction_keys = {
        key
        for protocol in protocols
        for key in _source_hashes(protocol, "noaction_source_hashes")
        if key.startswith("source_")
    }
    keys = sorted(action_keys | noaction_keys)
    action_hashes = {
        key: [
            _source_hashes(protocol, "source_hashes").get(key)
            for protocol in protocols
        ]
        for key in keys
    }
    noaction_hashes = {
        key: [
            _source_hashes(protocol, "noaction_source_hashes").get(key)
            for protocol in protocols
        ]
        for key in keys
    }
    drift = {}
    for key in keys:
        action = action_hashes[key]
        noaction = noaction_hashes[key]
        values = action + noaction
        if any(value is None for value in values) or len(set(values)) > 1:
            drift[key] = {"action": action, "noaction": noaction}
    # Older reports may carry only the pairwise ``source_drift`` result. Keep
    # that information visible so aggregation cannot make a drift warning
    # disappear merely by ordering a clean report first.
    reported_drift = {}
    for index, protocol in enumerate(protocols):
        for key, values in ((protocol or {}).get("source_drift") or {}).items():
            reported_drift.setdefault(key, {})[f"report[{index}]"] = values
    every_pair_complete = bool(protocols) and all(
        bool(_source_hashes(protocol, "source_hashes"))
        and bool(_source_hashes(protocol, "noaction_source_hashes"))
        for protocol in protocols
    )
    required_missing = sorted(REQUIRED_SOURCE_KEYS - set(keys))
    return {
        "hashes": action_hashes,
        "noaction_hashes": noaction_hashes,
        "drift": drift,
        "reported_drift": reported_drift,
        "required_missing": required_missing,
        "frozen": bool(keys)
        and every_pair_complete
        and not required_missing
        and not drift
        and not reported_drift,
    }
