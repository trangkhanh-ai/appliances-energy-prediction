# Dự báo tiêu thụ năng lượng của tòa nhà

Dự báo điện năng thiết bị trong **60 phút tới** từ số đo lịch sử của một ngôi nhà tại Bỉ. Demo Streamlit cho phép phát lại từng mốc đo, xem sáu dự báo 10 phút và kiểm tra vì sao hệ thống phát cảnh báo.

[Chạy demo](#chạy-demo) · [Thử một ca cảnh báo](#thử-một-ca-cảnh-báo) · [Notebook](#notebook) · [Kiến trúc](#kiến-trúc) · [Kết quả](#kết-quả)

![Demo Streamlit lúc 17:40. Dự báo tổng giờ là 1.715,25 Wh, cận trên 2.296,08 Wh và hệ thống phát cảnh báo.](media/streamlit-du-bao.png)

## Chạy demo

Cần **Python 3.12**. CSV UCI và mô hình đã huấn luyện có sẵn trong repo. Demo chạy trên CPU.

```powershell
git clone https://github.com/trangkhanh-ai/appliances-energy-prediction.git
cd appliances-energy-prediction
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-demo.txt
.venv\Scripts\python -m streamlit run demo_app/dashboard.py --server.address 127.0.0.1 --server.port 8781 --theme.base light
```

Mở [127.0.0.1:8781](http://127.0.0.1:8781/) trên máy đang chạy demo. Trên macOS hoặc Linux, tạo môi trường bằng `python3.12 -m venv .venv` và dùng `.venv/bin/python` thay cho `.venv\Scripts\python`.

## Thử một ca cảnh báo

1. Chọn ngày và kéo thanh giờ. **Tự phát** tiến đồng hồ theo từng bước 10 phút. **Tạm dừng** giữ mốc hiện tại để xem biểu đồ.
2. Bấm **Đến ví dụ trong báo cáo**. Tại **17:40 ngày 26/05/2016**, dự báo điểm là **1.715,25 Wh**. Cận trên **2.296,08 Wh** vượt ngưỡng nghiên cứu **1.720 Wh**, nên ứng dụng phát cảnh báo và đề nghị xem lại số đo cùng tải đang chạy.
3. Tiến đến **18:40**. Trong **Đối chiếu sau dự báo**, chọn lại mốc **17:40**. Tổng thực đo **1.250 Wh** cho thấy đây là một lần báo nhầm. Mở **Xem số đo và dự báo từng bước** để xem sai lệch theo từng khoảng 10 phút.
4. **Đánh dấu đã xem** ghi một thao tác trong phiên mô phỏng. Mở **Nhật ký phiên** để xem các dự báo đã phát. Tệp SQLite nằm ở `runs/interactive_demo/<phiên>/monitor.sqlite3`.

![Khung đối chiếu tại 18:40 cho dự báo phát lúc 17:40. Thực đo 1.250 Wh và sai số tuyệt đối 465,25 Wh.](media/streamlit-doi-chieu.png)

## Notebook

Mở các notebook bằng Jupyter hoặc VS Code và chọn kernel của môi trường đã cài bên dưới. Tất cả notebook có đầu ra đã lưu để đọc ngay trên GitHub.

```powershell
.venv\Scripts\python -m pip install -r requirements-notebooks.txt
```

| Notebook | Nội dung khi chạy từng cell |
| --- | --- |
| [01 · Dữ liệu và tiền xử lý](notebooks/01_du_lieu_va_tien_xu_ly.ipynb) | Kiểm CSV, phân bố tải, cửa sổ lịch sử và thử thay đổi dữ liệu tương lai để phát hiện rò rỉ |
| [02 · Huấn luyện và chọn mô hình](notebooks/02_huan_luyen_va_chon_mo_hinh.ipynb) | Đọc kết quả hai lượt phát triển, huấn luyện lại cấu hình HGB-L1 đã chốt trên TRAIN rồi đối chiếu với dự báo đã lưu |
| [03 · Đánh giá và giám sát](notebooks/03_danh_gia_va_giam_sat.ipynb) | Tính lại số liệu TEST, đọc độ phủ, phép thử nhiễu và giám sát theo tuần |
| [04 · Demo Streamlit và kiểm thử](notebooks/04_demo_streamlit_va_kiem_thu.ipynb) | Tính sáu giá trị của ca 17:40, chạy kiểm thử giao diện và in lệnh khởi động |
| [Mã nguồn theo hàm](notebooks/ma_nguon/) | Toàn bộ mô-đun Python hiện hành, chia thành cell và đối chiếu với tệp chạy tương ứng |

Các tệp `.py` là đầu vào của Streamlit và bộ kiểm thử. Sau khi sửa mã nguồn, chạy `python -m tools.build_notebooks` để cập nhật notebook và lưu lại đầu ra. Bước huấn luyện trong notebook 02 chỉ tái lập cấu hình HGB-L1, còn kết quả LSTM được đọc từ lần chạy đã lưu. Tùy chọn đối chiếu độc lập cho LSTM cần thêm [PyTorch](https://pytorch.org/get-started/locally/) theo phiên bản trong [requirements-research.txt](requirements-research.txt).

## Kiến trúc

```mermaid
flowchart TD
    A["UCI Appliances · điện năng mỗi 10 phút"] --> B["Phát lại theo đồng hồ mô phỏng"]
    B --> C["Lịch sử đến mốc t · đặc trưng tải và lịch"]
    C --> D["HGB-L1 · 6 dự báo và tổng 60 phút"]
    C --> E["Mô hình phân vị · dải dự báo tổng 60 phút"]
    D --> F["Giao diện Streamlit"]
    E --> G{"Cận trên vượt 1.720 Wh?"}
    G --> F
    F --> H["Người xem xác minh số đo và tải"]
    F --> I["SQLite · lưu dự báo theo mốc"]
    B --> J["Khi đủ 6 số đo tiếp theo"]
    J --> I
    I --> K["Đối chiếu sai số và báo nhầm"]
```

| Đường dẫn | Vai trò |
| --- | --- |
| [`demo_app/`](demo_app/) | Đồng hồ, điều khiển Streamlit, biểu đồ và nhật ký theo phiên |
| [`data/`](data/) · [`appliances_core.py`](appliances_core.py) | CSV UCI, kiểm chất lượng, tạo nhãn và đặc trưng |
| [`v2/`](v2/) | Thực nghiệm, đánh giá và suy luận bằng mô hình đã chốt |
| [`out_v2/`](out_v2/) | Mô hình, dự báo TEST và số liệu v2 đã lưu |
| [`out/`](out/) · [`run_all.py`](run_all.py) | Mô hình, số liệu và pipeline đối chứng v1 |
| [`tools/`](tools/) | Kiểm chứng và tạo lại notebook |

## Kết quả

Các chỉ số dưới đây lấy từ **3.847 mốc TEST hồi cứu**. Mỗi mốc dự báo một cửa sổ 60 phút.

| Nội dung | Kết quả |
| --- | ---: |
| MAE tổng giờ | 153,55 Wh |
| RMSE tổng giờ | 296,28 Wh |
| MAE nhóm tiêu thụ cao | 905,61 Wh |
| Precision cảnh báo | 19,03% |
| Recall cảnh báo | 68,33% |
| Cảnh báo đúng / báo nhầm / bỏ sót | 82 / 349 / 38 |

So với HGB-L1 không trọng số, phương án đã chọn giảm **24,64% MAE nhóm cao**, trong khi MAE toàn tập tăng **4,61%**. Chính sách cảnh báo giữ nguyên từ phương án đã kiểm chứng. Kết quả mô tả một ngôi nhà và một giai đoạn lịch sử. Ngưỡng 1.720 Wh lấy từ dữ liệu huấn luyện, dùng để nghiên cứu tình huống tiêu thụ cao. Đồ án chưa đo mức tiết kiệm điện hoặc tiền điện sau can thiệp. [Kết quả lưu](out_v2/results.json) · [Dự báo từng mốc](out_v2/test_predictions.csv)

## Kiểm chứng

Sau khi cài `requirements-notebooks.txt`, chạy:

```powershell
.venv\Scripts\python -m v2.check
```

Bộ kiểm tra đối chiếu mô hình với CSV, chạy giao diện, kiểm thời điểm số đo xuất hiện, kiểm tua lại và so từng notebook mã nguồn với file Python. [Bản dùng để đối chiếu báo cáo đã nộp](https://github.com/trangkhanh-ai/appliances-energy-prediction/tree/b7a3883dce9da47e21de2b39114ef69ab0988a8a).

## Dữ liệu và tác giả

Dữ liệu gốc gồm 19.735 bản ghi, cách nhau 10 phút. Đồ án dùng cột `Appliances` (Wh) làm biến dự báo. Nguồn [UCI Appliances Energy Prediction](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction) và bài báo của [Candanedo, Feldheim và Deramaix](https://orbi.umons.ac.be/handle/20.500.12907/23357).

Đồ án học phần Ứng dụng trí tuệ nhân tạo trong công nghiệp · Nhóm 04: Nguyễn Bảo Duy, Trang Mai Quốc Khánh, Lê Trần Nhật Huy.
