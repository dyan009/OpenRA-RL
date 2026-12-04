"""Bounded cooperative cancellation for policy and cleanup tasks.

``asyncio.Task.cancel`` is cooperative. Awaiting ``gather`` after cancel is
unbounded if a policy catches ``CancelledError`` and keeps waiting. This helper
waits only for the configured grace, reports what remains, and quarantines the
stuck task so the caller can still abort the match and return. It does not
claim to kill a coroutine; hard termination requires a separate worker/process.
"""

from __future__ import annotations

import asyncio
from typing import Any, Iterable

# Keep a strong reference until a quarantined task actually finishes. Without
# this, the event loop may garbage-collect a still-running task and emit a
# misleading "Task was destroyed but it is pending" warning.
_DETACHED: set[asyncio.Task] = set()


def _consume(task: asyncio.Task) -> None:
    _DETACHED.discard(task)
    try:
        task.exception()
    except asyncio.CancelledError:
        pass
    except Exception:
        pass


async def cancel_tasks_bounded(
    tasks: Iterable[asyncio.Task],
    grace_s: float,
) -> dict[str, Any]:
    """Cancel ``tasks`` and wait at most ``grace_s`` for them to finish.

    Returns a status record with ``completed`` false when a task ignored
    cancellation. Stuck tasks are quarantined (strongly referenced and their
    eventual exception consumed) so the caller is not blocked by them.
    """
    pending = [task for task in tasks if not task.done()]
    for task in pending:
        task.cancel()
    done: set[asyncio.Task] = set()
    stuck: set[asyncio.Task] = set()
    if pending:
        done, stuck = await asyncio.wait(
            pending, timeout=max(0.0, float(grace_s))
        )
    errors: list[str] = []
    for task in done:
        if task.cancelled():
            continue
        try:
            exc = task.exception()
        except asyncio.CancelledError:
            continue
        except Exception as exc:  # pragma: no cover - defensive
            errors.append(f"{type(exc).__name__}: {exc}")
            continue
        if exc is not None:
            errors.append(f"{type(exc).__name__}: {exc}")
    for task in stuck:
        _DETACHED.add(task)
        task.add_done_callback(_consume)
    return {
        "attempted": len(pending),
        "completed": not stuck,
        "completed_count": len(done) - len(stuck),
        "stuck_count": len(stuck),
        "errors": errors[:10],
    }


async def close_policy_bounded(policy: Any, grace_s: float) -> dict[str, Any]:
    """Close an optional policy object without letting it block shutdown."""
    close = getattr(policy, "close", None)
    if close is None:
        return {"attempted": 0, "completed": True, "stuck_count": 0, "errors": []}
    task = asyncio.create_task(close())
    return await cancel_tasks_bounded([task], grace_s)
