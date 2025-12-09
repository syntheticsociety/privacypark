"""Ray cluster monitoring utilities."""

from dataclasses import dataclass
from typing import NamedTuple

from ray.util.state import summarize_tasks
from ray.util.state.exception import RayStateApiException


class RayTask(NamedTuple):
    """Ray task information."""

    func_or_class_name: str
    type: str
    state: str
    count: int


@dataclass
class RayClusterSummary:
    """Summary of Ray cluster task state."""

    tasks: list[RayTask]
    running: int
    pending: int
    total: int


def get_task_summary() -> RayClusterSummary:
    """Get Ray cluster task summary."""
    try:
        summary_data = summarize_tasks()
    except (RayStateApiException, ConnectionError) as e:
        return RayClusterSummary(
            tasks=[RayTask("Error fetching task data", str(e), "", 0)], running=0, pending=0, total=0
        )

    cluster = summary_data.get("cluster", {})
    summary = cluster.get("summary", {})

    # Build task list and count in single pass
    tasks = []
    running_count = 0
    pending_count = 0

    for details in summary.values():
        func_name = details.get("func_or_class_name", "Unknown")
        task_type = details.get("type", "Unknown")

        for state, count in details.get("state_counts", {}).items():
            if state != "FINISHED":
                tasks.append(RayTask(func_name, task_type, state, count))
                if state == "RUNNING":
                    running_count += count
                elif state == "PENDING_NODE_ASSIGNMENT":
                    pending_count += count

    total = cluster.get("total_tasks", 0) + cluster.get("total_actor_tasks", 0)
    return RayClusterSummary(tasks, running_count, pending_count, total)
