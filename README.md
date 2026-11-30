# Nhóm 04 · Dự báo tiêu thụ điện năng của một tòa nhà

Mỗi đầu giờ, mô hình HGB-L1 dùng số đo đã có để dự báo **một tổng điện năng của nhóm thiết bị trong 60 phút tiếp theo**, tính bằng Wh. Ví dụ, lúc 16:00 mô hình dự báo cho 16:00–17:00. Đến 17:00, khi có đủ số đo, ứng dụng mới đối chiếu dự báo với tổng điện năng thực tế của cùng giờ.

Trên **653 giờ kiểm thử**, mô hình đạt **MAE 156,35 Wh**, giảm **20,78%** so với cách lấy số đo giờ vừa qua. Quy tắc nhắc kiểm tra theo ngưỡng 1.740 Wh bỏ sót cả 21 giờ tiêu thụ cao trong tập này. Demo Streamlit phát lại dữ liệu của một ngôi nhà ở Bỉ. Nhóm chưa kiểm chứng quy tắc trên công tơ trực tuyến hoặc đo hiệu quả can thiệp tại tòa nhà.

## Luồng của dự án

```mermaid
flowchart TD
    Raw["UCI CSV · 19.735 bản ghi cách nhau 10 phút"]
    Prepare["01 · Gộp giờ, tạo đầu vào và nhãn"]
    Train["02 · Thử 15 cấu hình, huấn luyện một HGB-L1"]
    Model["Mô hình đã lưu"]
    Results["653 dự báo TEST và bảng chỉ số"]
    Evaluate["03 · Đọc sai số, ca dự báo và biểu đồ"]
    Demo["Streamlit · Phát dự báo đầu giờ, đối chiếu cuối giờ"]
    Verify["04 · Kiểm dữ liệu, dự báo đã lưu và giao diện"]

    Raw --> Prepare --> Train
    Train --> Model
    Train --> Results
    Results --> Evaluate
    Raw --> Demo
    Model --> Demo
    Model --> Verify
    Results --> Verify
    Demo --> Verify
```

Notebook 01 minh họa bước chuẩn bị. Notebook 02 và demo gọi lại các hàm gộp giờ, tạo đặc trưng trong `hourly/forecast.py`. Demo đọc CSV gốc và mô hình đã lưu để tính dự báo tại mốc được chọn. Notebook 03 đọc các dự báo đã lưu để tính lại bảng kết quả.

## Chạy nhanh demo

Kho đã kèm dữ liệu, mô hình và kết quả của lần chạy dùng trong báo cáo. Có thể mở demo ngay sau khi cài môi trường.

**Windows PowerShell**

```powershell
git clone https://github.com/trangkhanh-ai/appliances-energy-prediction.git
cd appliances-energy-prediction
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-notebooks.txt
.\.venv\Scripts\python -m streamlit run hourly/dashboard.py --server.address 127.0.0.1 --server.port 8782
```

**macOS hoặc Linux**

```bash
git clone https://github.com/trangkhanh-ai/appliances-energy-prediction.git
cd appliances-energy-prediction
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-notebooks.txt
.venv/bin/python -m streamlit run hourly/dashboard.py --server.address 127.0.0.1 --server.port 8782
```

Nếu đã có bản sao cục bộ, mở thư mục đó thay cho hai dòng `git clone` và `cd`. Mở [Streamlit tại 127.0.0.1:8782](http://127.0.0.1:8782). Nếu cổng đang được dùng, đổi `--server.port` và mở địa chỉ tương ứng.

| Thao tác | Dự báo ở phần trên | Số đo ở phần đối chiếu |
| --- | --- | --- |
| Bấm **Ca trong báo cáo** để đến **16:00 ngày 30/04/2016** | **798,1 Wh** cho 16:00–17:00 | **1.110,0 Wh** thuộc giờ trước, 15:00–16:00 |
| Bấm **Tiến một giờ** để đến **17:00** | **1.323,1 Wh** cho 17:00–18:00 | Dự báo đã phát **798,1 Wh**, thực đo **2.190,0 Wh** và sai số **1.391,9 Wh** cho 16:00–17:00 |

Bảng báo cáo ghi dự báo 798,05 Wh và sai số 1.391,95 Wh. Giao diện tính sai số từ số gốc rồi làm tròn đến một chữ số thập phân. Xem Hình 5.2–5.3, trang 23–24 của báo cáo.

## Bốn notebook theo thứ tự

Trong VS Code, mở thư mục gốc của kho, cài phần mở rộng **Python** và **Jupyter**, rồi chọn kernel Python của `.venv`. Dùng **Run All** cho từng notebook. Để đọc kết quả đã công bố, có thể mở thẳng notebook 03 hoặc 04.

| Notebook | Việc thực hiện | Đối chiếu trong báo cáo |
| --- | --- | --- |
| [01 · Dữ liệu theo giờ](notebooks/01_du_lieu_theo_gio.ipynb) | Kiểm dữ liệu UCI, gộp giờ, tạo đặc trưng và nhãn, chia TRAIN/TEST. | Chương 3, Hình 3.1–3.2, Bảng 3.2–3.6 |
| [02 · Huấn luyện dự báo trực tiếp](notebooks/02_huan_luyen_du_bao_truc_tiep.ipynb) | Xem MAE theo hai lượt của cả 15 cấu hình, biểu đồ chọn cấu hình, rồi huấn luyện lại và ghi kết quả vào `out_hourly/`. | Bảng 4.1 và C.1 |
| [03 · Đánh giá dự báo theo giờ](notebooks/03_danh_gia_du_bao_theo_gio.ipynb) | Tính lại MAE, RMSE, sai lệch trung bình, kiểm ngưỡng, xem các ca cụ thể và sai số theo tuần. | Bảng 4.2–4.5 và 5.3, Hình 4.1–4.3 và 5.4 |
| [04 · Demo và kiểm thử](notebooks/04_demo_du_bao_theo_gio.ipynb) | Đối chiếu từng dự báo TEST với mô hình và kiểm thời điểm thực đo hiển thị trên Streamlit. | Hình 5.2–5.3, Phụ lục C.4 |

Notebook 02 ghi đè các kết quả theo giờ khi chạy. Để tái lập đúng số đã công bố, nhóm dùng **Windows x64, Python 3.12.3** với phiên bản thư viện ghim trong [requirements-notebooks.txt](requirements-notebooks.txt). Một lần huấn luyện lại trên Linux đã chọn cấu hình khác. Trên Linux hoặc macOS, nên kiểm tra các tệp đã lưu trước khi huấn luyện lại.

## Dữ liệu và cách huấn luyện

Nguồn là bộ **Appliances Energy Prediction**, ghi tại một ngôi nhà ở Bỉ từ 17:00 ngày 11/01/2016 đến 18:00 ngày 27/05/2016. Tệp có 19.735 dòng và 29 cột. `Appliances` là điện năng thiết bị trong từng khoảng 10 phút. Điện chiếu sáng được ghi riêng ở cột `lights`. [Bộ dữ liệu UCI](https://archive.ics.uci.edu/dataset/374/appliances-energy-prediction) · [Mô tả cột](data/variables%20description.txt) · [Bài báo gốc](https://orbi.umons.ac.be/handle/20.500.12907/23357)

- **Gộp và gắn nhãn.** Nhóm quy ước dấu thời gian là cuối khoảng đo. Tổng 16:00–17:00 là sáu giá trị từ 16:10 đến 17:00. Lúc phát dự báo 16:00, tổng giờ này chưa có và chỉ dùng làm nhãn khi học hoặc khi chấm. Nhóm có **3.289 giờ đủ số đo** và **3.265 mẫu có đủ đầu vào và nhãn**.
- **Chia theo thời gian.** **2.612 mẫu đầu (80%)** dùng để chọn cấu hình và huấn luyện. **653 mẫu cuối (20%)** dùng để kiểm thử với mô hình đã chốt. Mốc phát TEST đầu tiên là 13:00 ngày 30/04/2016. Ở mỗi mốc TEST, mô hình có thể dùng số đo của những giờ đã kết thúc.
- **Chọn cấu hình.** Nhóm thử năm bộ đầu vào với ba mức số lá tối đa (7, 15 và 31). Hai lượt phát triển dùng lần lượt 1.632 và 2.122 mẫu để học rồi chấm trên 490 giờ liền sau mỗi lượt. Cấu hình được chọn đạt MAE trung bình **182,93 Wh** qua hai lượt và gần bằng cấu hình chỉ dùng lịch sử điện năng.
- **Huấn luyện mô hình cuối.** HGB-L1 dùng `HistGradientBoostingRegressor` với hàm mất mát sai số tuyệt đối và tối đa 7 lá mỗi cây. Bộ **12 đặc trưng** gồm 6 biến lịch sử điện năng, 4 biến mã hóa giờ và thứ, 2 biến nhiệt độ và độ ẩm đo ngay ngoài nhà (`T6`, `RH_6`). Nhóm dùng giá trị cảm biến trung bình của giờ vừa kết thúc.

## Kết quả kiểm thử

Ba cách dự báo được chấm trên cùng 653 giờ. Hai cách tham chiếu lấy tổng điện năng của **giờ vừa qua** hoặc của **cùng khung giờ hôm qua**.

| Cách dự báo | MAE (Wh) | RMSE (Wh) | Sai lệch trung bình (Wh) |
| --- | ---: | ---: | ---: |
| **HGB-L1** | **156,35** | **307,62** | −47,50 |
| Giờ vừa qua | 197,37 | 371,46 | +1,23 |
| Cùng giờ hôm qua | 260,29 | 475,11 | +0,51 |

MAE là độ lệch tuyệt đối trung bình. RMSE nhạy hơn với các giờ sai nhiều. Sai lệch trung bình được tính bằng dự báo trừ thực đo. Với 4.000 lượt bootstrap theo ngày, khoảng tin cậy 95% của **MAE HGB-L1 trừ MAE giờ vừa qua** là **−52,68 đến −29,83 Wh**. Mức giảm 20,78% mô tả sai số dự báo trên tập kiểm thử của ngôi nhà trong dữ liệu.

| Mức tiêu thụ theo thực đo | Số giờ | MAE HGB-L1 (Wh) | MAE giờ vừa qua (Wh) |
| --- | ---: | ---: | ---: |
| Dưới 1.740 Wh | 632 | 127,80 | 176,46 |
| Từ 1.740 Wh trở lên | 21 | 1.015,56 | 826,67 |

**1.740 Wh** là phân vị 95% của nhãn TRAIN, dùng làm ngưỡng tham khảo. So dự báo điểm với ngưỡng cho **0 báo đúng, 2 báo nhầm, 21 bỏ sót và 630 giờ đúng dưới ngưỡng**. MAE chung giảm chủ yếu nhờ nhóm dưới ngưỡng. Để xem chi tiết từng ca, mở [CSV dự báo TEST](out_hourly/test_predictions.csv) hoặc notebook 03.

## Tái lập và kiểm tra từ terminal

Chạy tại thư mục gốc sau khi cài môi trường. Khối lệnh dùng Windows PowerShell. Trên macOS hoặc Linux, dùng `.venv/bin/python` thay cho `.\.venv\Scripts\python`.

```powershell
# Kiểm tra mô hình, dữ liệu và kết quả có sẵn trong Git
.\.venv\Scripts\python -m hourly.check

# Huấn luyện lại từ CSV và kiểm tra ba tệp vừa tạo
.\.venv\Scripts\python -m hourly.run
.\.venv\Scripts\python -m hourly.check

# Xuất sơ đồ vận hành, biểu đồ phân bố và hình phân tán TEST
.\.venv\Scripts\python -m hourly.figures --output figures-hourly --preview
```

`hourly.check` kiểm phép gộp và nhãn theo giờ, thay đổi dữ liệu sau mốc phát để kiểm đặc trưng, so dự báo từ mô hình với từng dòng CSV và đối chiếu các chỉ số của báo cáo. AppTest kiểm thao tác phát lại và thời điểm hiển thị thực đo. [GitHub Actions](.github/workflows/checks.yml) kiểm tệp đã lưu trên Windows và Linux, đồng thời huấn luyện lại trên Windows.

## Tra cứu mã và kết quả

| Tệp | Vai trò |
| --- | --- |
| [data/energydata_complete.csv](data/energydata_complete.csv) | Dữ liệu UCI gốc để chuẩn bị mẫu, huấn luyện và phát lại. |
| [hourly/forecast.py](hourly/forecast.py) | Đọc CSV, gộp giờ, tạo đầu vào và nhãn, chia theo thời gian và định nghĩa HGB-L1. |
| [hourly/run.py](hourly/run.py) | Chọn cấu hình trên TRAIN, huấn luyện lại, chấm TEST và ghi kết quả. |
| [hourly/dashboard.py](hourly/dashboard.py) | Chạy giao diện Streamlit và đối chiếu khi đồng hồ mô phỏng đi qua giờ cần dự báo. |
| [hourly/check.py](hourly/check.py) · [hourly/figures.py](hourly/figures.py) | Kiểm tra dữ liệu, mô hình, chỉ số và giao diện. Xuất các hình chính từ dữ liệu và dự báo đã lưu. |
| [out_hourly/model.joblib](out_hourly/model.joblib) | Mô hình, danh sách đặc trưng, ngưỡng và thông tin cần cho demo. |
| [out_hourly/results.json](out_hourly/results.json) | Thống kê dữ liệu, cấu hình, mốc chia tập, khoảng bootstrap và kết quả theo ngưỡng, theo tuần. |
| [out_hourly/test_predictions.csv](out_hourly/test_predictions.csv) | 653 dòng dự báo để kiểm từng giờ. |

**Ví dụ tra ca Streamlit trong CSV.** Lọc `issued_at` bằng `2016-04-30 16:00:00`. `target_ends_at` là mốc kết thúc 17:00. `pred_wh` và `actual_wh` là các tổng của 16:00–17:00. `flag` cho biết dự báo đạt ngưỡng, còn `actual_high` cho biết thực đo đạt ngưỡng. Ca này có `flag=False` và `actual_high=True`, nên được tính là bỏ sót.

Đồ án học phần Ứng dụng trí tuệ nhân tạo trong công nghiệp · Nguyễn Bảo Duy, Trang Mai Quốc Khánh, Lê Trần Nhật Huy.
