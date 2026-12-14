import csv
import hashlib
import json
from pathlib import Path
from typing import Any


def source_fingerprints(root: Path, relative_paths: list[str]) -> dict[str, str]:
    """为核心代码和配置计算 SHA-256，弥补无 Git commit 时的版本定位。"""
    fingerprints = {}
    for relative_path in relative_paths:
        path = root / relative_path
        fingerprints[relative_path] = hashlib.sha256(path.read_bytes()).hexdigest()
    return fingerprints


HISTORY_FIELDS = [
    "epoch",
    "train_loss",
    "val_loss",
    "val_accuracy",
    "val_macro_f1",
]


def save_json(path: str | Path, payload: dict[str, Any]) -> None:
    """以可读、可复现的 UTF-8 JSON 保存实验元数据。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
        file.write("\n")


def write_csv(
    path: str | Path,
    rows: list[dict[str, Any]],
    fieldnames: list[str] | None = None,
) -> None:
    """使用统一字段顺序保存 history、run 或汇总记录。"""
    if not rows:
        raise ValueError("不能保存空 CSV。")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = fieldnames or list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def save_history(
    path: str | Path,
    history: list[dict[str, float | int]],
) -> None:
    """逐 epoch 保存训练与验证历史。"""
    write_csv(path, history, fieldnames=HISTORY_FIELDS)
