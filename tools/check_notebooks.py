"""Kiểm kết quả lưu và phát hiện notebook mã nguồn lệch với repo."""

import json

from tools.build_notebooks import DIRECTORY, ROOT, SOURCE_DIRECTORY, source_files


def main():
    walkthroughs = sorted(DIRECTORY.glob("*.ipynb"))
    assert len(walkthroughs) == 4
    expected = {p.relative_to(ROOT).as_posix() for p in source_files()}
    present = set()
    cells_checked = 0
    for path in [*walkthroughs, *sorted(SOURCE_DIRECTORY.glob("*.ipynb"))]:
        notebook = json.loads(path.read_text(encoding="utf-8"))
        code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
        assert code and all(cell["execution_count"] is not None for cell in code), path
        assert not any(out["output_type"] == "error" for cell in code for out in cell["outputs"]), path
        cells_checked += len(code)
        if path.parent == SOURCE_DIRECTORY:
            module = notebook["metadata"]["source_module"]
            assert module in expected and module not in present, path
            present.add(module)
            content = "".join(
                "".join(cell["source"]).split("\n", 1)[1]
                for cell in code if "module_source" in cell["metadata"].get("tags", [])
            )
            assert content == (ROOT / module).read_text(encoding="utf-8"), module
    assert present == expected, sorted(expected - present)
    print(f"PASS: {len(walkthroughs)} notebook quy trình, {len(present)} notebook mã nguồn, {cells_checked} cell đã chạy.")


if __name__ == "__main__":
    main()
