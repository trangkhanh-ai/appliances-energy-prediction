"""Kiểm bản đã chốt trong thư mục tạm, không ghi đè model/kết quả gốc.

Chạy tại thư mục repo: python tools/check_project.py
Lưu log riêng nếu cần: python tools/check_project.py --out runs/check-20261111
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = (
    "appliances_core.py", "ridge_scratch.py", "run_all.py", "verify_results.py",
    "monitor_check.py", "draw_architecture.py", "test_core.py",
)
# Hai tệp này thuộc bản giao diện HTML tại commit b7a3883.
HISTORICAL_UI_FILES = {"demo_replay.py", "test_contract.py"}


def check_frozen_files(root):
    """Kiểm mã băm trước khi tiến trình kiểm chứng nạp model joblib."""
    manifest = json.loads((root / "out/verification.json").read_text(encoding="utf-8"))
    if manifest.get("passed") is not True:
        raise ValueError("Phiên kết quả gốc chưa có verification passed=true")
    if set(manifest["source_sha256"]) != set(SOURCE_FILES) | HISTORICAL_UI_FILES:
        raise ValueError("Danh sách mã nguồn khác phiên đã chốt; cần kiểm chứng phiên mới")
    expected = {
        **{name: manifest["source_sha256"][name] for name in SOURCE_FILES},
        "data/energydata_complete.csv": manifest["data_sha256"],
        "out/bundle.joblib": manifest["model_sha256"],
    }
    for name, digest in expected.items():
        actual = hashlib.sha256((root / name).read_bytes()).hexdigest()
        if actual != digest:
            raise ValueError(f"SHA-256 không khớp: {name}")
    return manifest


def run_step(folder, name, arguments, logs, environment):
    """Dùng đúng Python hiện tại; lỗi ở bước nào thì dừng tại bước đó."""
    result = subprocess.run(
        [sys.executable, *arguments], cwd=folder, env=environment,
        capture_output=True, text=True, encoding="utf-8", timeout=180,
    )
    output = result.stdout + result.stderr
    if logs is not None:
        (logs / f"{name}.log").write_text(output, encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError(f"{name} thất bại (exit {result.returncode}):\n{output[-4000:]}")
    print(f"OK: {name}")
    return output


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Thư mục mới để lưu log và summary.json")
    args = parser.parse_args()
    logs = args.out.resolve() if args.out is not None else None
    try:
        if logs is not None:
            logs.mkdir(parents=True, exist_ok=False)
        original = check_frozen_files(ROOT)
        print(f"OK: mã băm của dữ liệu, model và {len(SOURCE_FILES)} tệp mã nguồn v1")
        environment = os.environ.copy()
        environment.pop("PYTHONOPTIMIZE", None)
        environment.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
                           OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
        with TemporaryDirectory(prefix="appliances-check-") as temporary:
            folder = Path(temporary)
            files = [*SOURCE_FILES, "test_contract.py", "data/energydata_complete.csv", "out/bundle.joblib",
                     "out/results.json", "out/test_predictions.csv", "out/verification.json",
                     "tools/check_project.py", "tools/export_v1_metrics.py"]
            for name in files:
                destination = folder / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, destination)
            tests = run_step(folder, "unit-tests", ["-m", "unittest", "discover", "-v"], logs, environment)
            run_step(folder, "report-metrics", ["tools/export_v1_metrics.py"], logs, environment)
            run_step(folder, "verify-results", ["verify_results.py"], logs, environment)
            report_metrics = json.loads((folder / "out/v1_report_metrics.json").read_text(encoding="utf-8"))
            verification = json.loads((folder / "out/verification.json").read_text(encoding="utf-8"))
        # Check again: the frozen release must still have its original hashes.
        if check_frozen_files(ROOT) != original:
            raise ValueError("Manifest gốc đã thay đổi trong lúc kiểm tra")
        test_count = re.search(r"Ran (\d+) tests?", tests)
        if test_count is None or verification.get("passed") is not True:
            raise ValueError("Thiếu kết quả kiểm thử hoặc kiểm chứng")
        summary = {
            "passed": True, "unit_tests": int(test_count.group(1)),
            "labels_checked": verification["labels_checked"],
            "online_200_max_abs_diff": verification["online_200_max_abs_diff"],
            "mae_hour_Wh": verification["mae_hour_Wh"], "coverage": verification["coverage"],
            "independent_counts": verification["independent_counts"],
            "report_metrics_checked": report_metrics["passed"],
            "validation_is_fold_B": report_metrics["validation_is_fold_B"],
            "scope": "Kiểm model đã lưu trong thư mục tạm; không huấn luyện lại",
        }
        if logs is not None:
            (logs / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"KIỂM TRA KHÔNG ĐẠT: {error}\n")


if __name__ == "__main__":
    main()
