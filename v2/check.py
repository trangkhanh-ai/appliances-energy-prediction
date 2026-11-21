"""Kiểm thử lõi, đối chiếu kết quả đã khóa và chạy thử Streamlit."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(include_lstm=False):
    env = {**os.environ, "PYTHONUTF8": "1", "OMP_NUM_THREADS": "2",
           "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
    env.pop("PYTHONOPTIMIZE", None)
    verify = ["-m", "v2.verify"]
    if include_lstm:
        verify.append("--include-lstm")
    for command in (["-m", "unittest", "discover"], ["tools/check_project.py"],
                    verify, ["-m", "tools.check_dashboard"], ["-m", "tools.check_notebooks"]):
        subprocess.run([sys.executable, *command], cwd=ROOT, env=env,
                       check=True, timeout=240)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-lstm", action="store_true")
    main(parser.parse_args().include_lstm)
