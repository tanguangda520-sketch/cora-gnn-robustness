import json
import platform
import shutil
import statistics
import subprocess
from dataclasses import asdict
from pathlib import Path

import torch
import torch_geometric

from src.data import inspect_masks, load_cora
from src.results import save_history, save_json, source_fingerprints, write_csv
from src.runner import RunConfig, evaluate, save_checkpoint, train_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "baseline.json"
OUTPUT_ROOT = PROJECT_ROOT / "results" / "cora_baseline_v1"
TEMP_ROOT = PROJECT_ROOT / "results" / "cora_baseline_v1_tmp"
SOURCE_PATHS = [
    "configs/baseline.json",
    "src/data.py",
    "src/metrics.py",
    "src/models/mlp.py",
    "src/models/gcn.py",
    "src/runner.py",
]


def code_version() -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        return "working-tree-no-commit"
    return completed.stdout.strip()


def mean_std(values: list[float]) -> dict[str, float | int]:
    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "sample_std": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def main() -> None:
    """按锁定配置运行正式基线；每个 run 在恢复最佳状态后测试一次。"""
    if OUTPUT_ROOT.exists():
        raise FileExistsError(
            f"正式结果目录已存在，拒绝覆盖：{OUTPUT_ROOT}"
        )
    if TEMP_ROOT.exists():
        shutil.rmtree(TEMP_ROOT)
    TEMP_ROOT.mkdir(parents=True)

    with CONFIG_PATH.open(encoding="utf-8") as file:
        config = json.load(file)

    data = load_cora()
    split_counts = inspect_masks(data)
    seeds = config["seed_list"]
    model_names = ["mlp", "gcn"]
    version = code_version()
    fingerprints = source_fingerprints(PROJECT_ROOT, SOURCE_PATHS)
    run_records = []

    for model_name in model_names:
        run_config = RunConfig(**config["models"][model_name])
        for seed in seeds:
            result = train_model(
                model_name=model_name,
                data=data,
                config=run_config,
                seed=seed,
                device=config["device"],
            )
            run_dir = TEMP_ROOT / model_name / f"seed_{seed:02d}"
            save_history(run_dir / "history.csv", result.history)
            save_checkpoint(
                run_dir / "best.pt",
                result,
                in_dim=data.num_node_features,
                out_dim=7,
            )

            # 测试标签在训练结束、最佳验证状态恢复后使用。
            test_metrics = evaluate(
                result.model,
                data,
                mask=data.test_mask,
            )
            record = {
                "model": model_name,
                "seed": seed,
                "best_epoch": result.best_epoch,
                "stopped_epoch": result.stopped_epoch,
                "parameter_count": sum(
                    parameter.numel()
                    for parameter in result.model.parameters()
                ),
                "val_loss": result.best_val_metrics["loss"],
                "val_accuracy": result.best_val_metrics["accuracy"],
                "val_macro_f1": result.best_val_metrics["macro_f1"],
                "test_loss": test_metrics["loss"],
                "test_accuracy": test_metrics["accuracy"],
                "test_macro_f1": test_metrics["macro_f1"],
            }
            run_records.append(record)
            save_json(
                run_dir / "run.json",
                {
                    "schema_version": 1,
                    "experiment": config["experiment"],
                    "model": model_name,
                    "dataset": config["dataset"],
                    "split": config["split"],
                    "split_counts": split_counts,
                    "seed": seed,
                    "code_version": version,
                    "source_sha256": fingerprints,
                    "device": config["device"],
                    "python_version": platform.python_version(),
                    "torch_version": torch.__version__,
                    "torch_geometric_version": torch_geometric.__version__,
                    "config": asdict(run_config),
                    "selection": config["selection"],
                    "best_epoch": result.best_epoch,
                    "stopped_epoch": result.stopped_epoch,
                    "parameter_count": record["parameter_count"],
                    "best_val_metrics": result.best_val_metrics,
                    "final_test_metrics": test_metrics,
                    "history_file": "history.csv",
                    "checkpoint_file": "best.pt",
                },
            )
            print(
                f"{model_name} seed={seed}: best_epoch={result.best_epoch}, "
                f"val_acc={record['val_accuracy']:.4f}, "
                f"val_f1={record['val_macro_f1']:.4f}, "
                f"test_acc={record['test_accuracy']:.4f}, "
                f"test_f1={record['test_macro_f1']:.4f}",
                flush=True,
            )

    summary_rows = []
    for model_name in model_names:
        records = [row for row in run_records if row["model"] == model_name]
        row = {
            "model": model_name,
            "runs": len(records),
            "best_epoch_mean": statistics.mean(
                record["best_epoch"] for record in records
            ),
        }
        for split in ("val", "test"):
            for metric in ("accuracy", "macro_f1"):
                key = f"{split}_{metric}"
                stats = mean_std([record[key] for record in records])
                row[f"{key}_mean"] = stats["mean"]
                row[f"{key}_sample_std"] = stats["sample_std"]
        summary_rows.append(row)

    gain_records = []
    for seed in seeds:
        mlp = next(
            row for row in run_records
            if row["model"] == "mlp" and row["seed"] == seed
        )
        gcn = next(
            row for row in run_records
            if row["model"] == "gcn" and row["seed"] == seed
        )
        gain_records.append(
            {
                "seed": seed,
                "delta_val_accuracy": gcn["val_accuracy"] - mlp["val_accuracy"],
                "delta_val_macro_f1": gcn["val_macro_f1"] - mlp["val_macro_f1"],
                "delta_test_accuracy": gcn["test_accuracy"] - mlp["test_accuracy"],
                "delta_test_macro_f1": (
                    gcn["test_macro_f1"] - mlp["test_macro_f1"]
                ),
            }
        )

    graph_gain_summary = {
        metric: mean_std([row[metric] for row in gain_records])
        for metric in (
            "delta_val_accuracy",
            "delta_val_macro_f1",
            "delta_test_accuracy",
            "delta_test_macro_f1",
        )
    }
    save_json(TEMP_ROOT / "config_snapshot.json", config)
    save_json(
        TEMP_ROOT / "source_sha256.json",
        {"code_version": version, "files": fingerprints},
    )
    write_csv(TEMP_ROOT / "runs.csv", run_records)
    write_csv(TEMP_ROOT / "summary.csv", summary_rows)
    write_csv(TEMP_ROOT / "graph_gain.csv", gain_records)
    save_json(
        TEMP_ROOT / "summary.json",
        {
            "schema_version": 1,
            "experiment": config["experiment"],
            "code_version": version,
            "source_sha256": fingerprints,
            "seed_list": seeds,
            "models": {
                row["model"]: row for row in summary_rows
            },
            "graph_gain_gcn_minus_mlp": graph_gain_summary,
        },
    )

    TEMP_ROOT.rename(OUTPUT_ROOT)
    print(f"\n正式结果已保存：{OUTPUT_ROOT}")
    for row in summary_rows:
        print(
            f"{row['model']}: test_accuracy="
            f"{row['test_accuracy_mean']:.4f} ± "
            f"{row['test_accuracy_sample_std']:.4f}, "
            f"test_macro_f1={row['test_macro_f1_mean']:.4f} ± "
            f"{row['test_macro_f1_sample_std']:.4f}"
        )
    print(
        "图结构平均测试收益："
        f"ΔAccuracy={graph_gain_summary['delta_test_accuracy']['mean']:.4f}, "
        f"ΔMacro-F1={graph_gain_summary['delta_test_macro_f1']['mean']:.4f}"
    )


if __name__ == "__main__":
    main()
