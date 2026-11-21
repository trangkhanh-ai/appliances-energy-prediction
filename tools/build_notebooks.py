"""Tạo notebook quy trình và bản đọc mã nguồn từ các mô-đun dùng để chạy app."""
import argparse
import ast
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "notebooks"
SOURCE_DIRECTORY = DIRECTORY / "ma_nguon"


def source_files():
    paths = list(ROOT.glob("*.py"))
    for folder in ("demo_app", "tools", "v2"):
        paths.extend((ROOT / folder).glob("*.py"))
    return sorted(paths)


def source_notebook(path, cells):
    name = path.relative_to(ROOT).as_posix()
    source = path.read_text(encoding="utf-8")
    lines = source.splitlines(keepends=True)
    boundaries = {0: "Khai báo và cấu hình"}
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = min([node.lineno, *(d.lineno for d in node.decorator_list)]) - 1
            boundaries[start] = node.name
    indices = [*sorted(boundaries), len(lines)]
    notebook_cells = [
        cells.new_markdown_cell(f"# {name}\n\n[Bản dùng để chạy](../../{name}). "
                                "Các cell xuất từng khối mã vào thư mục tạm rồi kiểm tra cú pháp."),
        cells.new_code_cell("from pathlib import Path\nfrom tempfile import TemporaryDirectory\n"
                            f"temp = TemporaryDirectory()\ntarget = Path(temp.name) / {path.name!r}"),
    ]
    for i, (start, end) in enumerate(zip(indices, indices[1:])):
        notebook_cells.append(cells.new_markdown_cell(f"## `{boundaries[start]}`"))
        append = "" if i == 0 else "-a "
        notebook_cells.append(cells.new_code_cell(
            f'%%writefile {append}"{{target}}"\n' + "".join(lines[start:end]),
            metadata={"tags": ["module_source"]},
        ))
    notebook_cells.append(cells.new_code_cell(
        "compile(target.read_text(encoding='utf-8'), str(target), 'exec')\n"
        "temp.cleanup()\nprint('Mã nguồn hợp lệ.')"
    ))
    return notebook_cells


SETUP = '''from pathlib import Path
import os
import sys, json
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(key, '2')
import numpy as np
import pandas as pd
from IPython.display import display, Image
ROOT = Path.cwd()
if not (ROOT / 'appliances_core.py').exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
import appliances_core as v1
from v2 import core
'''


def main(execute=True):
    if sys.platform == 'win32':
        import asyncio
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    import nbformat
    from nbclient import NotebookClient
    cells = nbformat.v4
    notebooks = {
        '01_du_lieu_va_tien_xu_ly.ipynb': [
            cells.new_markdown_cell('# Dữ liệu và tiền xử lý\nUCI Appliances ghi điện năng thiết bị của một ngôi nhà. Mục tiêu là Wh trong sáu khoảng 10 phút tiếp theo. Không suy ra công suất đỉnh hoặc tiết kiệm thực tế từ các số đo này.'),
            cells.new_code_cell(SETUP),
            cells.new_code_cell("df, audit = v1.load_raw(ROOT/'data/energydata_complete.csv')\ndisplay(pd.DataFrame([audit]))\ndisplay(df.head())"),
            cells.new_markdown_cell('## Vì sao giữ đỉnh và chia theo thời gian\nCSV gốc không có ô thiếu hoặc khoảng trống trên lưới 10 phút. Giữ các đỉnh hợp lệ để đánh giá nhóm cao. Scaler chỉ học TRAIN; không xáo trộn chuỗi hoặc dùng SMOTE cho hồi quy này.'),
            cells.new_code_cell("X, Y = core.build_features(df), v1.build_labels(df)\ndisplay(X[core.FEATURE_SETS['F']].iloc[144:149])\ndisplay(pd.DataFrame({'ten': ['A', 'F'], 'so_dac_trung': [18, 22]}))"),
            cells.new_code_cell("i = 5000\nchanged = df.copy()\nchanged.loc[i+1:, 'Appliances'] *= 9\nnp.testing.assert_array_equal(X.iloc[i].to_numpy(), core.build_features(changed).iloc[i].to_numpy())\nprint('PASS: sửa tương lai không làm đổi đặc trưng tại t')\ndisplay(Image(filename=str(ROOT/'out/figures/f32_distribution.png')))"),
        ],
        '02_huan_luyen_va_chon_mo_hinh.ipynb': [
            cells.new_markdown_cell('# Thực nghiệm và lựa chọn mô hình\nNotebook trình bày kết quả đã chạy trên hai fold phát triển. VAL trùng fold B. Tuning không dùng TEST; kết quả TEST cũ vẫn là đánh giá hồi cứu.'),
            cells.new_code_cell(SETUP),
            cells.new_code_cell("dev = json.loads((ROOT/'out_v2/development.json').read_text(encoding='utf-8'))\ndisplay(pd.DataFrame(dev['folds']).T)"),
            cells.new_code_cell("rows = [{'cau_hinh': r['config']['name'], 'fold': r['fold'], **r['metrics']} for r in dev['rows']]\ndisplay(pd.DataFrame(rows))"),
            cells.new_markdown_cell('## Quy tắc chốt\nChấp nhận phần dự báo mới khi MAE nhóm cao giảm ít nhất 5% và MAE toàn bộ tăng không quá 3% trên cả hai fold. Chính sách cảnh báo được hiệu chỉnh trên nửa đầu mỗi giai đoạn, đánh giá ở nửa sau có purge. Giữ chính sách v1 là phương án dự phòng, không phải bằng chứng đã cải thiện cảnh báo.'),
            cells.new_code_cell("display(pd.DataFrame([{'cau_hinh': r['config']['name'], 'dat_tieu_chi': r['point_gate_passed'], 'mae_trung_binh': r['mean_mae'], 'ty_le_mae_nhom_cao': r['mean_relative_high_mae']} for r in dev['ranking']]))\ndisplay(dev['selection']['selected_point'])\ndisplay(Image(filename=str(ROOT/'out_v2/figures/f_v2_development.png')))"),
            cells.new_markdown_cell("## Huấn luyện lại cấu hình đã chốt\nHGB-L1 dùng 22 đặc trưng. "
                                    "Mẫu tiêu thụ cao có trọng số 4 theo ngưỡng học từ TRAIN. "
                                    "Chấm lại trên TEST để đối chiếu với CSV đã lưu."),
            cells.new_code_cell("""from v2.run import fit, predict
df, _ = v1.load_raw(ROOT / 'data/energydata_complete.csv')
x, y = core.build_features(df), v1.build_labels(df)
config = dev['selection']['selected_point']
columns = core.FEATURE_SETS[config['features']]
values = x[columns].to_numpy(float)
train = v1.origin_mask(df.t, *v1.SPLITS['train'], values, y)
test = v1.origin_mask(df.t, *v1.SPLITS['test'], values, y)
model = fit(config, values[train], y[train], df, train, v1.SPLITS['train'][1])
check = predict(config, model, values[test], df, test)
saved = pd.read_csv(ROOT / 'out_v2/test_predictions.csv')
np.testing.assert_allclose(check, saved.selected_hour_prediction, atol=1e-8, rtol=0)
print(f'Đã huấn luyện lại trên {train.sum():,} mẫu TRAIN.')
print(f'{len(check):,} dự báo TEST khớp CSV đã chốt.')"""),
        ],
        '03_danh_gia_va_giam_sat.ipynb': [
            cells.new_markdown_cell('# Kết quả, cảnh báo và giới hạn\nĐọc các file đã chốt để đối chiếu với Word. Notebook này không gọi huấn luyện hoặc tìm cấu hình theo TEST.'),
            cells.new_code_cell(SETUP),
            cells.new_code_cell("r = json.loads((ROOT/'out_v2/results.json').read_text(encoding='utf-8'))\nv = json.loads((ROOT/'out_v2/verification.json').read_text(encoding='utf-8'))\nprint('Phiên được chọn:', r['version'])\ndisplay(pd.DataFrame([{'phuong_an': k, **item['metrics']} for k, item in r['finalists'].items()]))\ndisplay(v['counts'])"),
            cells.new_code_cell("pred = pd.read_csv(ROOT/'out_v2/test_predictions.csv')\nactual = pred[[f'actual_{i}m' for i in range(10, 61, 10)]].sum(axis=1)\nnp.testing.assert_allclose(actual, pred.actual_hour_total)\nmae = np.abs(actual-pred.selected_hour_prediction).mean()\nnp.testing.assert_allclose(mae, r['selected']['mae'])\nprint('MAE được tính lại từ CSV:', mae)\ndisplay(pred[['issue_time','actual_hour_total','point_hour_total','selected_hour_prediction','p90','upper_cal','alert']].head())"),
            cells.new_code_cell("display(Image(filename=str(ROOT/'out_v2/figures/f_v2_models.png')))\ndisplay(Image(filename=str(ROOT/'out_v2/figures/f_v2_policies.png')))"),
            cells.new_markdown_cell('## Cần diễn giải đúng\nGiảm MAE là giảm sai số dự báo. Chưa có số đo tiết kiệm điện hoặc tiền điện, tải điều khiển được hay nghiệm thu người dùng. Các cửa sổ tổng giờ chồng lấn; lead của cụm dự báo không đồng nghĩa báo trước thời điểm bật thiết bị. Chưa có dữ liệu ngoài để xác nhận tổng quát.'),
            cells.new_code_cell("display(pd.DataFrame(r['robustness']))\ndisplay(r['bootstrap'])\ndisplay(r['system'])"),
            cells.new_code_cell("monitoring = json.loads((ROOT/'out_v2/monitoring.json').read_text(encoding='utf-8'))\ndisplay(pd.DataFrame(monitoring['weeks']))"),
        ],
        '04_demo_streamlit_va_kiem_thu.ipynb': [
            cells.new_markdown_cell("# Demo Streamlit và kiểm thử\nPhát lại số đo theo đồng hồ mô phỏng, "
                                    "dự báo 60 phút, giải thích cảnh báo và cập nhật tổng thực đo sau một giờ."),
            cells.new_code_cell(SETUP),
            cells.new_code_cell("""import joblib
from v2.serve import forecast_one
df, _ = v1.load_raw(ROOT / 'data/energydata_complete.csv')
model = joblib.load(ROOT / 'out_v2/bundle.joblib')
issue = pd.Timestamp('2016-05-26 17:40')
forecast = forecast_one(model, df[df.t <= issue])
display(pd.DataFrame({
    'Mốc dự báo': [issue + i * v1.STEP for i in range(1, 7)],
    'Điện năng dự báo (Wh)': forecast['point_steps_Wh'],
}))
for key in ('hour_prediction_Wh', 'upper_cal', 'threshold', 'alert'):
    print(f'{key}: {forecast[key]}')"""),
            cells.new_code_cell("""from tools.check_dashboard import check_dashboard
from v2.verify import verify
match = verify()
print('Đối chiếu v2:', match['counts'])
print(f'Đã chạy thử giao diện: {check_dashboard()} dự báo khớp CSV.')"""),
            cells.new_markdown_cell("## Mở ứng dụng\nDùng Terminal tại thư mục gốc. "
                                    "Bấm **Đến ví dụ trong báo cáo**, rồi tiến đến 18:40 để đối chiếu với số đo. "
                                    "Xem lệnh cài môi trường và ảnh tại [README](../README.md#chạy-demo)."),
            cells.new_code_cell("""print('python -m streamlit run demo_app/dashboard.py '
      '--server.address 127.0.0.1 --server.port 8781 --theme.base light')"""),
        ],
    }
    SOURCE_DIRECTORY.mkdir(parents=True, exist_ok=True)
    entries = [(DIRECTORY/name, content, None) for name, content in notebooks.items()]
    for path in source_files():
        name = path.relative_to(ROOT).as_posix()
        notebook = SOURCE_DIRECTORY / (name.removesuffix('.py').replace('/', '__') + '.ipynb')
        entries.append((notebook, source_notebook(path, cells), name))
    with TemporaryDirectory(prefix='appliances-kernel-') as temporary:
        kernel = Path(temporary)/'kernels/appliances-local'
        kernel.mkdir(parents=True)
        (kernel/'kernel.json').write_text(json.dumps({'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'], 'display_name': 'Appliances local', 'language': 'python'}), encoding='utf-8')
        previous = os.environ.get('JUPYTER_PATH')
        os.environ['JUPYTER_PATH'] = temporary
        os.environ['PYTHONUTF8'] = '1'
        try:
            for path, content, module in entries:
                meta = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}}
                if module is not None:
                    meta['source_module'] = module
                nb = cells.new_notebook(cells=content, metadata=meta)
                if execute:
                    NotebookClient(nb, timeout=240, kernel_name='appliances-local', resources={'metadata': {'path': str(ROOT)}}).execute()
                    for cell in nb.cells:
                        if "module_source" in cell.metadata.get("tags", []):
                            # Bỏ đường dẫn tệp tạm của máy thực thi khỏi đầu ra công khai.
                            cell.outputs = []
                nbformat.write(nb, path)
                print(path.relative_to(ROOT), 'executed' if execute else 'created', flush=True)
        finally:
            if previous is None:
                os.environ.pop('JUPYTER_PATH', None)
            else:
                os.environ['JUPYTER_PATH'] = previous


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-execute', action='store_true')
    main(not parser.parse_args().no_execute)
