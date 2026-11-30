# Nhóm 04 – Dự báo tiêu thụ điện năng của một tòa nhà

Đồ án dự báo **tổng điện năng của nhóm thiết bị trong giờ kế tiếp** bằng một mô hình HGB-L1. Ví dụ, lúc 16:00 mô hình dùng dữ liệu đã có đến 16:00 để dự báo lượng điện tiêu thụ trong khoảng 16:00–17:00. Kết quả là một giá trị tính bằng Wh. Đến 17:00, khi có đủ số đo, demo mới đối chiếu dự báo đó với tổng thực đo của cùng giờ.

Kho mã nguồn này đi cùng báo cáo Nhóm 04 ngày **30/11/2026**. Mở các notebook trên GitHub để xem kết quả đã lưu hoặc chạy lại toàn bộ quy trình trên máy.

## 1. Dữ liệu và cách tạo mẫu

Nguồn là bộ [Appliances Energy Prediction của UCI](https://archive.ics.uci.edu/dataset/374/appliances-energy-prediction), doi:10.24432/C5VC8G. Tệp [energydata_complete.csv](data/energydata_complete.csv) có **19.735 dòng, 29 cột**, từ 17:00 ngày 11/01/2016 đến 18:00 ngày 27/05/2016, tại một ngôi nhà ở Bỉ. Xem [mô tả các cột](data/variables%20description.txt) và [bài báo gốc](https://orbi.umons.ac.be/handle/20.500.12907/23357).

- Mỗi giá trị trong cột `Appliances` là điện năng của một khoảng 10 phút, tính bằng Wh. Cột `lights` ghi điện chiếu sáng riêng.
- Với quy ước dấu thời gian là cuối khoảng đo, tổng của giờ 16:00–17:00 là tổng sáu số đo lúc 16:10, 16:20, …, 17:00. Chỉ giữ giờ đủ sáu số đo. Nhiệt độ và độ ẩm theo giờ là trung bình của sáu giá trị.
- Có **3.289 giờ đầy đủ** và **3.265 mẫu dự báo có nhãn** sau khi loại những mốc thiếu lịch sử hoặc chưa có tổng thực đo của giờ kế tiếp. TRAIN có 2.612 mẫu, TEST có 653 mẫu. Mốc phát đầu tiên của TEST là 13:00 ngày 30/04/2016.
- Mỗi hàng đầu vào của mô hình cuối gồm sáu biến lịch sử điện năng, bốn biến mã hóa giờ và thứ, hai biến cảm biến ngoài nhà `T6` và `RH_6`. Ví dụ, `lag_24h` ở mốc 16:00 hôm nay lấy tổng của 16:00–17:00 hôm qua.

## 2. Huấn luyện và kiểm thử

Nhóm thử **15 cấu hình** gồm năm nhóm đầu vào và ba mức số lá tối đa (7, 15, 31). Hai lượt phát triển dùng lần lượt 1.632 và 2.122 mẫu huấn luyện, mỗi lượt chấm trên 490 giờ liền sau. Mọi nhãn huấn luyện đều kết thúc trước hoặc đúng lúc bắt đầu giai đoạn đánh giá tiếp theo.

Mô hình được chọn dùng `HistGradientBoostingRegressor` với hàm mất mát sai số tuyệt đối (`absolute_error`), 12 đặc trưng và tối đa 7 lá mỗi cây. MAE hai lượt phát triển là 179,27 và 186,58 Wh, trung bình 182,93 Wh. Cấu hình chỉ dùng lịch sử điện năng có kết quả gần bằng. Sau khi chốt cấu hình, nhóm huấn luyện lại trên 2.612 mẫu TRAIN và đánh giá trên 653 mẫu TEST.

| Cách dự báo | MAE (Wh) | RMSE (Wh) | Sai lệch trung bình (Wh) |
| --- | ---: | ---: | ---: |
| HGB-L1 trực tiếp | **156,35** | **307,62** | −47,50 |
| Dùng mức giờ vừa qua | 197,37 | 371,46 | 1,23 |
| Dùng mức cùng giờ hôm qua | 260,29 | 475,11 | 0,51 |

MAE giảm **20,78%** so với cách lấy số đo giờ vừa qua. Khoảng tin cậy bootstrap 95% của chênh lệch MAE là **−52,68 đến −29,83 Wh**, tính từ 4.000 lượt lấy lại mẫu theo ngày. Sai lệch âm cho biết mô hình dự báo thấp hơn thực đo khi tính trung bình trên TEST.

Ngưỡng tham khảo **1.740 Wh** lấy từ phân vị 95% của nhãn TRAIN. Trên TEST, quy tắc so dự báo với ngưỡng có **0 báo đúng, 2 báo nhầm và 21 bỏ sót**. MAE của HGB-L1 trên 21 giờ thực đo đạt ngưỡng là **1.015,56 Wh**. Khi xem dự báo, người quản lý cần đọc cùng số đo công tơ và lịch chạy thiết bị. Đây là kết quả phát lại dữ liệu của một ngôi nhà, trong phạm vi thời gian của bộ dữ liệu.

## 3. Mở notebook theo thứ tự

Bốn notebook trong thư mục `notebooks/` đi theo quy trình của báo cáo: chuẩn bị dữ liệu, huấn luyện, đánh giá và kiểm tra demo. Mở từ 01 đến 04 khi chạy lại từ đầu.

| Notebook | Vai trò |
| --- | --- |
| [01 · Dữ liệu theo giờ](notebooks/01_du_lieu_theo_gio.ipynb) | Kiểm tra dữ liệu gốc, cộng sáu số đo thành tổng giờ, tạo đầu vào và nhãn, chia tập theo thời gian. |
| [02 · Huấn luyện dự báo trực tiếp](notebooks/02_huan_luyen_du_bao_truc_tiep.ipynb) | Chạy 15 cấu hình qua hai lượt, chọn mô hình và tạo lại ba tệp trong `out_hourly/`. |
| [03 · Đánh giá dự báo theo giờ](notebooks/03_danh_gia_du_bao_theo_gio.ipynb) | Tính lại sai số từ CSV, xem kết quả theo ngưỡng, ba ca trong báo cáo và MAE theo tuần. |
| [04 · Demo và kiểm thử](notebooks/04_demo_du_bao_theo_gio.ipynb) | So mô hình với dự báo đã lưu và kiểm tra thời điểm giao diện hiển thị thực đo. |

Để chạy trên máy, dùng **Python 3.12**. Từ thư mục gốc của kho, chạy trên Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-notebooks.txt
```

Trên macOS hoặc Linux, tạo môi trường bằng `python3.12 -m venv .venv` và thay đường dẫn Python trong các lệnh bằng `.venv/bin/python`. Trong VS Code, cài phần mở rộng Python và Jupyter, mở notebook 01, chọn kernel thuộc `.venv`, rồi bấm **Run All** cho từng notebook. Notebook 02 huấn luyện lại trên CPU và ghi đè kết quả theo giờ. Có thể mở thẳng notebook 03 và 04 để đọc kết quả đã lưu.

Để tái lập đúng số đã công bố, nhóm dùng Windows x64 với Python 3.12.3 và các gói ở trên. GitHub kiểm tra mô hình và kết quả đã lưu trên Windows và Linux. Bước huấn luyện lại để đối chiếu báo cáo chạy trên Windows, vì một lần huấn luyện trên Linux đã chọn cấu hình khác. Trên Linux hoặc macOS, chạy bước kiểm tra với các tệp đã lưu trước khi huấn luyện lại.

## 4. Chạy demo Streamlit

Từ thư mục gốc của kho:

```powershell
.\.venv\Scripts\python -m streamlit run hourly/dashboard.py --server.address 127.0.0.1 --server.port 8782
```

Mở [demo tại cổng 8782](http://127.0.0.1:8782) rồi làm theo hai bước:

1. Bấm **Ca trong báo cáo**. Đồng hồ đến 16:00 ngày 30/04/2016. Phần trên dự báo **798,1 Wh** cho 16:00–17:00. Nếu thấy số đo ở phần dưới, đó là số đo của giờ **15:00–16:00**.
2. Bấm **Tiến một giờ**. Phần đối chiếu lúc 17:00 hiển thị thực đo **2.190,0 Wh** và sai số **1.391,9 Wh** cho 16:00–17:00. Bảng đánh giá dùng hai chữ số thập phân (dự báo **798,05 Wh**), còn demo hiển thị một chữ số thập phân.

Demo dùng mô hình và dữ liệu có sẵn trong kho. Nếu cổng 8782 đang bận, đổi `--server.port` sang cổng khác.

## 5. Tái lập từ dòng lệnh

```powershell
.\.venv\Scripts\python -m hourly.run
.\.venv\Scripts\python -m hourly.check
.\.venv\Scripts\python -m hourly.figures --output figures-hourly --preview
```

`hourly.run` tạo lại mô hình, dự báo và thống kê từ CSV gốc. `hourly.check` kiểm tra phép cộng giờ, việc chỉ dùng dữ liệu đã có, kết quả trên từng dòng CSV, số liệu trong báo cáo và thao tác trên Streamlit. Lệnh cuối xuất Hình 1.1, 3.1 và 4.3. Các notebook 01 và 03 cũng tạo biểu đồ để đối chiếu phần dữ liệu và đánh giá.

| Vị trí | Nội dung |
| --- | --- |
| [hourly/forecast.py](hourly/forecast.py) | Đọc CSV, gộp giờ, tạo đặc trưng, tạo nhãn và chia tập. |
| [hourly/run.py](hourly/run.py) | Chọn cấu hình, huấn luyện lại và tính sai số trên TEST. |
| [hourly/dashboard.py](hourly/dashboard.py) | Phát lại dự báo đầu giờ và đối chiếu thực đo sau khi giờ kết thúc. |
| [hourly/check.py](hourly/check.py) | Kiểm chứng số liệu báo cáo, mốc thời gian và giao diện. |
| [out_hourly/results.json](out_hourly/results.json) | Cấu hình, mốc chia tập, chỉ số, sai số theo mức tải và theo tuần. |
| [out_hourly/test_predictions.csv](out_hourly/test_predictions.csv) | 653 dự báo. `issued_at` là mốc phát, `target_ends_at` là mốc kết thúc, `actual_wh` và `pred_wh` là tổng thực đo và dự báo. `flag` và `actual_high` cho biết giá trị tương ứng có đạt ngưỡng hay không. |
| [out_hourly/model.joblib](out_hourly/model.joblib) | Mô hình HGB-L1 đã huấn luyện và thông tin cần để chạy demo. |

Đồ án học phần Ứng dụng trí tuệ nhân tạo trong công nghiệp · Nguyễn Bảo Duy, Trang Mai Quốc Khánh, Lê Trần Nhật Huy.
