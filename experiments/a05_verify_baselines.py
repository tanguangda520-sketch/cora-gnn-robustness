import csv
import json
import math
import statistics
from pathlib import Path

from src.data import load_cora
from src.results import source_fingerprints
from src.runner import RunConfig, evaluate, load_best_model, train_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = PROJECT_ROOT / "results" / "cora_baseline_v1"


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def assert_close(actual: float, expected: float) -> None:
    if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-7):
        raise AssertionError(f"数值不一致：{actual} != {expected}")


def main() -> None:
    data = load_cora()
    config = read_json(RESULTS_ROOT / "config_snapshot.json")
    fingerprint_payload = read_json(RESULTS_ROOT / "source_sha256.json")
    fingerprints = fingerprint_payload["files"]
    for relative_path, saved_hash in fingerprints.items():
        current_hash = source_fingerprints(PROJECT_ROOT, [relative_path])[
            relative_path
        ]
        assert current_hash == saved_hash
    seeds = config["seed_list"]
    assert seeds == list(range(1, 11))
    run_rows = read_csv(RESULTS_ROOT / "runs.csv")
    assert len(run_rows) == 20
    parameter_counts = {}

    for model_name in ("mlp", "gcn"):
        parameter_counts[model_name] = set()
        for seed in seeds:
            run_dir = RESULTS_ROOT / model_name / f"seed_{seed:02d}"
            metadata = read_json(run_dir / "run.json")
            history = read_csv(run_dir / "history.csv")
            assert len(history) == metadata["stopped_epoch"]
            assert metadata["seed"] == seed
            assert metadata["model"] == model_name
            assert metadata["config"] == config["models"][model_name]
            assert metadata["source_sha256"] == fingerprints
            parameter_counts[model_name].add(metadata["parameter_count"])

            best_epoch = metadata["best_epoch"]
            best_row = history[best_epoch - 1]
            assert int(best_row["epoch"]) == best_epoch
            assert_close(
                float(best_row["val_accuracy"]),
                metadata["best_val_metrics"]["accuracy"],
            )
            assert_close(
                float(best_row["val_macro_f1"]),
                metadata["best_val_metrics"]["macro_f1"],
            )

            best_key = max(
                (float(row["val_macro_f1"]), float(row["val_accuracy"]))
                for row in history
            )
            saved_key = (
                metadata["best_val_metrics"]["macro_f1"],
                metadata["best_val_metrics"]["accuracy"],
            )
            assert_close(best_key[0], saved_key[0])
            assert_close(best_key[1], saved_key[1])

            model, _ = load_best_model(run_dir / "best.pt")
            val_metrics = evaluate(model, data, data.val_mask)
            for metric in ("loss", "accuracy", "macro_f1"):
                assert_close(
                    val_metrics[metric],
                    metadata["best_val_metrics"][metric],
                )

            run_row = next(
                row for row in run_rows
                if row["model"] == model_name and int(row["seed"]) == seed
            )
            for metric in ("loss", "accuracy", "macro_f1"):
                assert_close(
                    float(run_row[f"test_{metric}"]),
                    metadata["final_test_metrics"][metric],
                )

    assert all(len(counts) == 1 for counts in parameter_counts.values())
    assert parameter_counts["mlp"] == parameter_counts["gcn"]

    summary_rows = read_csv(RESULTS_ROOT / "summary.csv")
    for summary in summary_rows:
        records = [row for row in run_rows if row["model"] == summary["model"]]
        assert len(records) == 10
        for split in ("val", "test"):
            for metric in ("accuracy", "macro_f1"):
                key = f"{split}_{metric}"
                values = [float(row[key]) for row in records]
                assert_close(
                    float(summary[f"{key}_mean"]), statistics.mean(values)
                )
                assert_close(
                    float(summary[f"{key}_sample_std"]),
                    statistics.stdev(values),
                )

    gain_rows = read_csv(RESULTS_ROOT / "graph_gain.csv")
    assert len(gain_rows) == 10
    for gain in gain_rows:
        seed = int(gain["seed"])
        mlp = next(
            row for row in run_rows
            if row["model"] == "mlp" and int(row["seed"]) == seed
        )
        gcn = next(
            row for row in run_rows
            if row["model"] == "gcn" and int(row["seed"]) == seed
        )
        for split in ("val", "test"):
            for metric in ("accuracy", "macro_f1"):
                key = f"{split}_{metric}"
                expected = float(gcn[key]) - float(mlp[key])
                assert_close(float(gain[f"delta_{key}"]), expected)

    # 重跑训练与验证部分，核对种子 1 的逐轮历史可复现。
    for model_name in ("mlp", "gcn"):
        reproduced = train_model(
            model_name=model_name,
            data=data,
            config=RunConfig(**config["models"][model_name]),
            seed=1,
            device="cpu",
        )
        saved_history = read_csv(
            RESULTS_ROOT / model_name / "seed_01" / "history.csv"
        )
        assert len(reproduced.history) == len(saved_history)
        for actual_row, saved_row in zip(reproduced.history, saved_history):
            assert actual_row["epoch"] == int(saved_row["epoch"])
            for key in (
                "train_loss",
                "val_loss",
                "val_accuracy",
                "val_macro_f1",
            ):
                assert_close(float(actual_row[key]), float(saved_row[key]))

    print("结果审计通过：20 个 run、20 个检查点及所有汇总数值一致。")
    print("公平性检查通过：模型配置一致，MLP 与 GCN 参数量相同。")
    print("复现性检查通过：种子 1 的两种模型逐轮训练与验证历史一致。")
    print("审计未修改正式结果，也未重新选择模型或超参数。")


if __name__ == "__main__":
    main()
