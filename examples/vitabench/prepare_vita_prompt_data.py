"""
Prepare a jsonl prompt dataset for slime VitaBench training.

Each output line contains only the Vita task id. The custom generate function
uses that id to load the full task definition from VitaBench.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
VITABENCH_SRC = REPO_ROOT / "vitabench" / "src"
if str(VITABENCH_SRC) not in sys.path:
    sys.path.insert(0, str(VITABENCH_SRC))


try:
    from vita.registry import registry
except ImportError as exc:
    raise RuntimeError(
        "Failed to import VitaBench. Make sure the VitaBench dependencies are installed "
        "and that vitabench/src is on PYTHONPATH."
    ) from exc


def load_tasks(task_set_name: str, language: str | None):
    loader_name = "cross_domain" if "," in task_set_name else task_set_name
    task_loader = registry.get_tasks_loader(loader_name)
    return task_loader(language)


def main():
    parser = argparse.ArgumentParser(description="Create slime prompt-data from VitaBench task ids.")
    parser.add_argument("--task-set-name", required=True, help="Vita task set name, e.g. ota or delivery,instore,ota")
    parser.add_argument("--output", required=True, help="Output jsonl path")
    parser.add_argument("--language", default=None, help="Optional Vita language")
    parser.add_argument("--limit", type=int, default=None, help="Optional max number of tasks")
    args = parser.parse_args()

    tasks = load_tasks(args.task_set_name, args.language)
    if args.limit is not None:
        tasks = tasks[: args.limit]

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for task in tasks:
            f.write(json.dumps({"task_id": task.id}, ensure_ascii=False) + "\n")

    print(f"Wrote {len(tasks)} task ids to {output_path}")


if __name__ == "__main__":
    main()
