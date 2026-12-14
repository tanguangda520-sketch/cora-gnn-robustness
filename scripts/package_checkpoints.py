import hashlib
import json
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "cora_baseline_v1"
OUTPUT = ROOT / "artifacts" / "cora_baseline_v1_checkpoints.zip"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    checkpoints = sorted(RESULTS.glob("*/seed_*/best.pt"))
    if len(checkpoints) != 20:
        raise RuntimeError(f"应有 20 个检查点，实际为 {len(checkpoints)}。")

    OUTPUT.parent.mkdir(exist_ok=True)
    manifest = {
        "experiment": "cora_mlp_gcn_baseline_v1",
        "files": {
            str(path.relative_to(ROOT)): sha256(path) for path in checkpoints
        },
    }
    with zipfile.ZipFile(OUTPUT, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in checkpoints:
            archive.write(path, arcname=str(path.relative_to(ROOT)))
        archive.writestr(
            "checkpoint_manifest.json",
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        )

    with zipfile.ZipFile(OUTPUT) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("ZIP 校验失败。")
        packed = [name for name in archive.namelist() if name.endswith("best.pt")]
        if len(packed) != 20:
            raise RuntimeError("ZIP 内检查点数量不正确。")

    archive_hash = sha256(OUTPUT)
    checksum_path = OUTPUT.with_suffix(".sha256")
    checksum_path.write_text(
        f"{archive_hash}  {OUTPUT.name}\n",
        encoding="utf-8",
    )
    print(f"检查点数量：{len(checkpoints)}")
    print(f"ZIP 大小：{OUTPUT.stat().st_size / 1024 / 1024:.2f} MiB")
    print(f"ZIP 路径：{OUTPUT}")
    print(f"SHA-256：{archive_hash}")


if __name__ == "__main__":
    main()
