"""Parallel collection runner for JEPA trajectories."""

from __future__ import annotations

import concurrent.futures
import json
import multiprocessing
import shutil
import time
import traceback
from pathlib import Path

from openra_env.jepa.collection.adapter import CollectionAdapter
from openra_env.jepa.collection.config import CollectionConfig
from openra_env.jepa.collection.manifests import (
    make_splits,
    write_dataset_meta,
    write_episode_index,
)
from openra_env.jepa.collection.policies import make_policy
from openra_env.jepa.collection.tasks import (
    CollectionTask,
    append_status,
    generate_tasks,
    load_status,
    load_tasks,
    pending_tasks,
    write_tasks,
)


def _check_daemon(cfg: CollectionConfig) -> None:
    import socket

    try:
        with socket.create_connection(("127.0.0.1", int(cfg.grpc_port)), timeout=3):
            return
    except OSError as exc:
        raise RuntimeError(
            f"No OpenRA gRPC daemon on port {cfg.grpc_port}. "
            "Start the local server first: ./scripts/run_local_server.sh 8010"
        ) from exc


def _run_task(task: CollectionTask, cfg: CollectionConfig) -> dict:
    started = time.time()
    adapter = None
    status = "completed"
    error = ""
    result = ""
    end_reason = ""
    episode_dir = ""
    try:
        adapter = CollectionAdapter(cfg, task, cfg.resolved_output())
        obs = adapter.reset()
        episode_dir = str(adapter.episode_dir or "")
        policy = make_policy(cfg, task)

        while True:
            if obs.get("done"):
                result = str(obs.get("result", ""))
                break
            if adapter.ticks >= task.max_ticks:
                end_reason = "tick_limit"
                break
            if adapter.transitions >= task.max_transitions:
                end_reason = "transition_limit"
                break

            decision = policy.decide(adapter, obs)
            last_transition = adapter.transitions + 1 >= task.max_transitions
            step = adapter.step(
                decision.commands,
                decision.ticks,
                decision.phase,
                max_tick=task.max_ticks,
                last_transition=last_transition,
            )
            obs = step["obs"]
            if step["done"]:
                result = str(step.get("result", ""))
                break
            if step["tick"] >= task.max_ticks:
                end_reason = "tick_limit"
                break
            if last_transition:
                end_reason = "transition_limit"
                break

        if end_reason:
            adapter.end(result="", status="truncated")
        else:
            adapter.end(result=result, status="done")
        return {
            "task_id": task.task_id,
            "status": "completed",
            "episode_dir": episode_dir,
            "transitions": adapter.transitions,
            "ticks": adapter.ticks,
            "result": result,
            "end_reason": end_reason,
            "duration_s": round(time.time() - started, 2),
            "error": "",
        }
    except Exception as exc:
        status = "failed"
        error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
        if adapter is not None:
            try:
                adapter.end(result="", status="error")
            except Exception:
                pass
        return {
            "task_id": task.task_id,
            "status": status,
            "episode_dir": episode_dir,
            "transitions": adapter.transitions if adapter else 0,
            "ticks": adapter.ticks if adapter else 0,
            "result": result,
            "end_reason": "error",
            "duration_s": round(time.time() - started, 2),
            "error": error,
        }
    finally:
        if adapter is not None:
            adapter.close()


def _quarantine_incomplete_episodes(output: Path) -> list[dict]:
    """Move superseded or failed attempt directories outside the dataset root.

    ``_episodes`` scans ``output/*/meta.json``. A failed attempt that is later
    retried would otherwise be indexed as an extra episode and could enter
    splits. The attempt history is kept in ``task_status.jsonl``; its data is
    preserved under ``_failed_episodes`` and is never counted as training data.
    """
    statuses = load_status(output / "task_status.jsonl")
    quarantine_root = output / "_failed_episodes"
    moved = []
    for task_id, history in statuses.items():
        completed_dirs = {
            str(Path(record.get("episode_dir", "")).resolve())
            for record in history
            if record.get("status") == "completed" and record.get("episode_dir")
        }
        for record in history:
            if record.get("status") == "completed":
                continue
            episode_dir = Path(record.get("episode_dir", "") or "")
            if not episode_dir.exists():
                continue
            resolved = str(episode_dir.resolve())
            if resolved in completed_dirs or episode_dir.parent.resolve() != output.resolve():
                continue
            quarantine_root.mkdir(parents=True, exist_ok=True)
            destination = quarantine_root / (
                f"{episode_dir.name}-{record.get('status', 'failed')}"
            )
            suffix = 1
            while destination.exists():
                destination = quarantine_root / (
                    f"{episode_dir.name}-{record.get('status', 'failed')}-{suffix}"
                )
                suffix += 1
            shutil.move(str(episode_dir), str(destination))
            entry = {
                "task_id": task_id,
                "status": record.get("status"),
                "from": str(episode_dir),
                "to": str(destination),
                "error": record.get("error", ""),
            }
            moved.append(entry)
            with open(
                quarantine_root / "quarantine.jsonl", "a", encoding="utf-8"
            ) as handle:
                handle.write(json.dumps(entry, separators=(",", ":")) + "\n")
    return moved


def _worker_entry(task_dict: dict, cfg_dict: dict) -> dict:
    return _run_task(CollectionTask.from_dict(task_dict), CollectionConfig(**cfg_dict))


def run_collection(
    cfg: CollectionConfig,
    *,
    resume: bool = False,
    dry_run: bool = False,
) -> dict:
    output = cfg.resolved_output()
    output.mkdir(parents=True, exist_ok=True)

    free_gb = shutil.disk_usage(output).free / (1024**3)
    if free_gb < cfg.min_free_gb:
        raise RuntimeError(
            f"Only {free_gb:.1f} GiB free under {output}; "
            f"refusing to collect (min_free_gb={cfg.min_free_gb})"
        )

    tasks_path = output / "tasks.jsonl"
    status_path = output / "task_status.jsonl"
    config_snapshot = output / "collection_config.json"

    existing_episodes = list(output.glob("*/meta.json"))
    if existing_episodes and not resume:
        raise RuntimeError(
            f"{output} already contains {len(existing_episodes)} episode(s); "
            "use --resume to continue or choose a new output directory"
        )

    if tasks_path.exists() and resume:
        if config_snapshot.exists():
            old = json.loads(config_snapshot.read_text(encoding="utf-8"))
            # Resume must keep the task-defining configuration stable. Adopt it
            # from the snapshot instead of silently generating different tasks.
            for key in (
                "maps",
                "opponents",
                "opponent_weights",
                "policies",
                "seed",
                "max_ticks_per_episode",
                "max_transitions_per_episode",
                "estimated_transitions_per_episode",
            ):
                if key in old:
                    setattr(cfg, key, old[key])
            print("Resuming with the task configuration stored in collection_config.json")
        tasks = load_tasks(tasks_path)
    else:
        tasks = generate_tasks(cfg)
        write_tasks(tasks_path, tasks)
        config_snapshot.write_text(json.dumps(cfg.model_dump(), indent=2), encoding="utf-8")

    statuses = load_status(status_path)
    pending = pending_tasks(tasks, statuses, cfg.retry_limit)

    print(f"Output:   {output}")
    print(f"Tasks:    {len(tasks)} total, {len(pending)} pending")
    print(f"Workers:  {cfg.workers}")
    print(f"Free:     {free_gb:.1f} GiB")
    print(f"Target:   {cfg.target_transitions} transitions, min {cfg.min_episodes} episodes")

    if dry_run:
        for task in pending[:10]:
            print(" ", task.to_dict())
        return {"tasks": len(tasks), "pending": len(pending), "dry_run": True}

    _check_daemon(cfg)
    cfg_dict = cfg.model_dump()

    results: list[dict] = []
    started = time.time()
    attempts = {
        task.task_id: len(statuses.get(task.task_id, [])) for task in pending
    }

    def record_result(record: dict) -> None:
        append_status(status_path, record)
        results.append(record)
        print(_format_result(record), flush=True)

    queue = list(pending)
    if cfg.workers <= 1:
        while queue:
            retries = []
            for task in queue:
                record = _run_task(task, cfg)
                record_result(record)
                attempts[task.task_id] = attempts.get(task.task_id, 0) + 1
                if record["status"] != "completed" and attempts[task.task_id] <= cfg.retry_limit:
                    retries.append(task)
            queue = retries
    else:
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=cfg.workers,
            mp_context=ctx,
        ) as pool:
            while queue:
                futures = {
                    pool.submit(_worker_entry, task.to_dict(), cfg_dict): task
                    for task in queue
                }
                retries = []
                for future in concurrent.futures.as_completed(futures):
                    task = futures[future]
                    try:
                        record = future.result()
                    except Exception as exc:
                        record = {
                            "task_id": task.task_id,
                            "status": "failed",
                            "episode_dir": "",
                            "transitions": 0,
                            "ticks": 0,
                            "result": "",
                            "end_reason": "worker_crash",
                            "duration_s": 0,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    record_result(record)
                    attempts[task.task_id] = attempts.get(task.task_id, 0) + 1
                    if record["status"] != "completed" and attempts[task.task_id] <= cfg.retry_limit:
                        retries.append(task)
                queue = retries

    final_statuses = load_status(status_path)
    quarantined = _quarantine_incomplete_episodes(output)
    if quarantined:
        print(
            f"Quarantined {len(quarantined)} failed/superseded episode "
            f"attempt(s) under {output / '_failed_episodes'}"
        )
    completed_ids = {
        task.task_id
        for task in tasks
        if any(r.get("status") == "completed" for r in final_statuses.get(task.task_id, []))
    }

    episodes = write_episode_index(output)
    transitions = sum(e.get("frames", 0) for e in episodes)
    ticks = sum(e.get("ticks", 0) for e in episodes)
    if cfg.make_splits:
        split_info = make_splits(output, seed=cfg.seed)
    else:
        split_info = {}
    write_dataset_meta(output, cfg, transitions=transitions, episodes=len(episodes), ticks=ticks)

    summary = {
        "tasks": len(tasks),
        "completed": len(completed_ids),
        "failed": len(tasks) - len(completed_ids),
        "episodes": len(episodes),
        "transitions": transitions,
        "duration_s": round(time.time() - started, 1),
        "splits": split_info,
        "output": str(output),
    }
    print(
        f"\nCollected {summary['transitions']} transitions across "
        f"{summary['episodes']} episodes in {summary['duration_s']:.0f}s"
    )
    print(f"Completed: {summary['completed']} | failed: {summary['failed']}")
    if split_info:
        print(f"Splits: {split_info}")

    if cfg.validate_after:
        from openra_env.jepa.collection.validation import (
            build_validation_report,
            write_validation_report,
        )

        report = build_validation_report(output, cfg.coverage_profile)
        write_validation_report(output, report)
        print(f"Validation errors: {len(report['errors'])} | warnings: {len(report['warnings'])}")
        for error in report["coverage_errors"]:
            print(f"  COVERAGE {error}")
        if report["errors"]:
            raise RuntimeError(
                f"Dataset validation failed with {len(report['errors'])} errors; "
                f"see {output / 'validation_report.json'}"
            )

    return summary


def _format_result(record: dict) -> str:
    return (
        f"{record['task_id']}: {record['status']} | "
        f"transitions={record.get('transitions', 0)} ticks={record.get('ticks', 0)} "
        f"result={record.get('result', '') or '-'} "
        f"reason={record.get('end_reason', '') or '-'} "
        f"time={record.get('duration_s', 0)}s"
        + (f" | {record.get('error')}" if record.get("error") else "")
    )
