# Nhóm 4 - Dự báo tiêu thụ điện năng của một tòa nhà

Nhóm 04 dự báo trực tiếp một tổng điện năng tính bằng Wh cho giờ kế tiếp. Ví dụ, lúc 16:00 mô hình dùng số đo đã có để ước lượng điện năng thiết bị trong khoảng 16:00–17:00. Tổng số đo thực tế của khoảng này chỉ xuất hiện trên demo khi đồng hồ phát lại đến 17:00.

Dữ liệu là [Appliances Energy Prediction](https://archive.ics.uci.edu/dataset/374/appliances-energy-prediction) của UCI. CSV gồm 19.735 bản ghi cách nhau 10 phút, thu tại một ngôi nhà ở Bỉ. Khi tạo dữ liệu theo giờ, nhóm quy ước dấu thời gian là cuối khoảng đo và chỉ gộp giờ đủ sáu số đo. Cách này tạo 3.289 tổng giờ và 3.265 mẫu có đủ dữ liệu để dự báo và đánh giá. Cột `Appliances` mô tả điện năng của nhóm thiết bị. Cột chiếu sáng `lights` được ghi riêng. Xem [bài báo gốc](https://orbi.umons.ac.be/handle/20.500.12907/23357).

## Chạy từ notebook

Cần Python 3.12. Từ thư mục gốc của repo trên Windows, chạy:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-notebooks.txt
```

Trên macOS/Linux, dùng `python3.12 -m venv .venv` và `.venv/bin/python`. Chọn kernel của môi trường này trong VS Code hoặc Jupyter. Các notebook bên dưới đã có đầu ra lưu sẵn.

| Notebook | Việc thực hiện |
| --- | --- |
| [05 · Dữ liệu theo giờ](notebooks/hourly/05_du_lieu_theo_gio.ipynb) | Kiểm tra CSV, gộp lịch sử và tạo nhãn cho giờ tới. |
| [06 · Huấn luyện dự báo trực tiếp](notebooks/hourly/06_huan_luyen_du_bao_truc_tiep.ipynb) | Thử các nhóm đặc trưng qua hai lượt phát triển và huấn luyện lại HGB-L1. |
| [07 · Đánh giá theo giờ](notebooks/hourly/07_danh_gia_du_bao_theo_gio.ipynb) | Tính sai số, so với cách dự báo đơn giản và đọc một ca dự báo thấp. |
| [08 · Demo và kiểm thử](notebooks/hourly/08_demo_du_bao_theo_gio.ipynb) | Kiểm tra thời điểm dữ liệu xuất hiện và sự khớp nhau giữa mô hình, CSV và giao diện. |

## Chạy demo Streamlit

Repo có sẵn mô hình và số đo để phát lại trên CPU. HGB-L1 là HistGradientBoostingRegressor của scikit-learn với hàm mất mát sai số tuyệt đối. Bản này dùng 2.612 mẫu để huấn luyện mô hình cuối, mỗi mẫu có 12 đặc trưng.

```powershell
.venv\Scripts\python -m streamlit run hourly/dashboard.py --server.address 127.0.0.1 --server.port 8782
```

Mở [Streamlit tại cổng 8782](http://127.0.0.1:8782). Bấm **Ca trong báo cáo** để đến 16:00 ngày 30/04/2016. Dự báo cho giờ tiếp theo là **798,1 Wh**. Bấm **Tiến một giờ** để thấy mục **Tổng số đo thực tế** là **2.190 Wh** và sai số tuyệt đối **1.391,9 Wh**. Đây là một giờ tiêu thụ cao mà phép so ngưỡng theo dự báo điểm bỏ sót.

## Kết quả trên 653 giờ kiểm thử

| Cách dự báo | MAE (Wh) | RMSE (Wh) |
| --- | ---: | ---: |
| HGB-L1 trực tiếp | 156,35 | 307,62 |
| Dùng mức tiêu thụ giờ vừa qua | 197,37 | 371,46 |
| Dùng mức tiêu thụ cùng giờ ngày hôm qua | 260,29 | 475,11 |

Mô hình giảm MAE **20,78%** so với lấy giờ vừa qua. Ở **21 giờ thực đo từ 1.740 Wh trở lên**, MAE là **1.015,56 Wh**. Nếu dùng dự báo điểm để so với cùng ngưỡng, ứng dụng có **0 báo đúng, 2 báo nhầm và 21 giờ cao bị bỏ sót**. Ngưỡng là phân vị 95% của tập huấn luyện. Người quản lý tòa nhà có thể xem dự báo cùng công tơ và lịch chạy thiết bị. Chỉ cân nhắc dời giờ chạy nếu việc đó không ảnh hưởng đến hoạt động của tòa nhà. Nhóm giữ riêng 653 giờ cuối của cùng bộ dữ liệu lịch sử để kiểm thử theo thời gian. Với 4.000 lượt bootstrap theo ngày, khoảng tin cậy 95% cho MAE của HGB-L1 trừ MAE của cách lấy giờ vừa qua là từ −52,68 đến −29,83 Wh.

## Tái lập

```powershell
.venv\Scripts\python -m hourly.run
.venv\Scripts\python -m hourly.check
```

[Tệp số liệu](out_hourly/results.json) có kết quả phát triển, kiểm thử và sai số theo tuần. [CSV dự báo](out_hourly/test_predictions.csv) có từng mốc phát, mốc kết thúc giờ, tổng số đo thực tế và dự báo. [Mã nguồn theo giờ](hourly/) có xử lý dữ liệu, huấn luyện, demo và kiểm thử. Mốc tách tập được đặt theo thời gian, và mọi nhãn dùng khi huấn luyện kết thúc trước hoặc đúng tại mốc dự báo đầu TEST.

## Vẽ các hình theo giờ

```powershell
.venv\Scripts\python -m hourly.figures --output figures-hourly
```

Lệnh tạo Hình 1.1 và Hình 3.1 của báo cáo. Hai biểu đồ con trong Hình 3.1 cũng xuất hiện trong notebook 05 với nhãn **Hình 3.1.1** và **Hình 3.1.2**. Thêm `--preview` để xuất Hình 4.3, biểu đồ đối chiếu dự báo với số đo thực tế trên 653 giờ kiểm thử. Notebook 07 cũng vẽ Hình 4.3 bằng cùng hàm và cùng dữ liệu.

Ở phương án trước, sáu dự báo điểm tương ứng với sáu khoảng 10 phút. Nhóm mô hình riêng ở [bản 29ebd95](https://github.com/trangkhanh-ai/appliances-energy-prediction/tree/29ebd950d865b1eddce9cad803219acde072dc9d) dự báo P10, P50 và P90 của tổng điện năng 60 phút. P50 là trung vị. Hai phương án dùng mốc phát và tập đánh giá khác nhau.

Đồ án học phần Ứng dụng trí tuệ nhân tạo trong công nghiệp · Nguyễn Bảo Duy, Trang Mai Quốc Khánh, Lê Trần Nhật Huy.
