"""Download the ToolMaze benchmark from Hugging Face into ``data/``.

The dataset (https://huggingface.co/datasets/dongsheng/ToolMaze) is stored as
Parquet. This script rebuilds the per-task JSON files read by the evaluation
scripts:

    data/perturbed_tasks/{c1..c4}/C*_task_*_P*.json
    data/tasks/{c1..c4}/C*_task_*.json
    data/templates/{c1..c4}/C*_template_*.json

Usage:
    python download_data.py
    python download_data.py --out data --revision main
"""
import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

REPO_ID = "dongsheng/ToolMaze"
SPLITS = ["c1", "c2", "c3", "c4"]

# Top-level keys of each JSON file, in their original order.
KEY_ORDER = {
    "perturbed_tasks": [
        "task_id", "template_id", "complexity", "task_description", "user_input",
        "execution_trace", "expected_result", "valid_paths", "alternative_tools",
        "domains", "perturbation_mode", "perturbation_point", "perturbation_target",
        "corruption_type",
    ],
    "tasks": [
        "task_id", "template_id", "complexity", "task_description", "user_input",
        "execution_trace", "expected_result", "valid_paths", "domains",
    ],
    "templates": [
        "template_id", "complexity", "task_goal", "domains", "dag",
        "alternative_groups", "parameter_bindings", "parameter_bindings_by_node",
        "user_input_schema",
    ],
}
# Column that gives the file name of each row.
FILE_NAME_COLUMN = {
    "perturbed_tasks": "instance_id",
    "tasks": "task_id",
    "templates": "template_id",
}
# Columns stored as JSON strings in Parquet.
JSON_COLUMNS = {
    "user_input", "execution_trace", "expected_result", "valid_paths",
    "perturbation_target", "dag", "alternative_groups", "parameter_bindings",
    "parameter_bindings_by_node", "user_input_schema",
}
# Keys written even when their value is null. Other null columns are omitted.
KEEP_NULL = {"perturbation_point"}


def row_to_record(row, keys):
    record = {}
    for key in keys:
        value = row.get(key)
        if value is None:
            if key in KEEP_NULL:
                record[key] = None
            continue
        record[key] = json.loads(value) if key in JSON_COLUMNS else value
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="data", help="Output directory (default: data)")
    parser.add_argument("--revision", default="main", help="Dataset revision on Hugging Face")
    args = parser.parse_args()

    snapshot = Path(snapshot_download(
        REPO_ID, repo_type="dataset", revision=args.revision, allow_patterns=["parquet/*"],
    ))
    for config, keys in KEY_ORDER.items():
        for split in SPLITS:
            rows = pq.read_table(snapshot / "parquet" / config / f"{split}.parquet").to_pylist()
            out_dir = Path(args.out) / config / split
            out_dir.mkdir(parents=True, exist_ok=True)
            for row in rows:
                text = json.dumps(row_to_record(row, keys), indent=4, ensure_ascii=False)
                (out_dir / f"{row[FILE_NAME_COLUMN[config]]}.json").write_text(text, encoding="utf-8")
            print(f"{config}/{split}: {len(rows)} files -> {out_dir}")


if __name__ == "__main__":
    main()
