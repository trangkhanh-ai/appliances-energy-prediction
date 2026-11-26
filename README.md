# Dự báo điện năng thiết bị trong 60 phút tiếp theo

Nhóm 04 dự báo trực tiếp một tổng điện năng tính bằng Wh cho giờ kế tiếp. Ví dụ, lúc 16:00 mô hình dùng số đo đã có để ước lượng điện năng thiết bị trong khoảng 16:00–17:00. Kết quả thực đo của khoảng này chỉ xuất hiện trên demo khi đồng hồ phát lại đến 17:00.

Dữ liệu là [Appliances Energy Prediction](https://archive.ics.uci.edu/dataset/374/appliances-energy-prediction) của UCI. CSV ghi mỗi 10 phút trong một ngôi nhà tại Bỉ. Cột `Appliances` mô tả điện năng của nhóm thiết bị. Cột chiếu sáng `lights` được ghi riêng. Xem [bài báo gốc](https://orbi.umons.ac.be/handle/20.500.12907/23357).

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

Repo có sẵn mô hình và số đo để phát lại trên CPU.

```powershell
.venv\Scripts\python -m streamlit run hourly/dashboard.py --server.address 127.0.0.1 --server.port 8782
```

Mở [Streamlit tại cổng 8782](http://127.0.0.1:8782). Bấm **Ca trong báo cáo** để đến 16:00 ngày 30/04/2016. Dự báo cho giờ tiếp theo là **798,1 Wh**. Bấm **Tiến một giờ** để thấy thực đo **2.190 Wh** và sai số tuyệt đối **1.391,9 Wh**. Đây là một giờ tiêu thụ cao mà phép so ngưỡng theo dự báo điểm bỏ sót.

## Kết quả trên 653 giờ kiểm thử

| Cách dự báo | MAE (Wh) | RMSE (Wh) |
| --- | ---: | ---: |
| HGB-L1 trực tiếp | 156,35 | 307,62 |
| Dùng mức tiêu thụ giờ vừa qua | 197,37 | 371,46 |
| Dùng mức tiêu thụ cùng giờ ngày hôm qua | 260,29 | 475,11 |

Mô hình giảm MAE **20,78%** so với lấy giờ vừa qua. Ở **21 giờ thực đo từ 1.740 Wh trở lên**, MAE là **1.015,56 Wh**. Nếu dùng dự báo điểm để so với cùng ngưỡng, ứng dụng có **0 báo đúng, 2 báo nhầm và 21 giờ cao bị bỏ sót**. Ngưỡng lấy từ tập huấn luyện để nghiên cứu. Người vận hành cần xem công tơ và lịch chạy thiết bị trước khi quyết định. Bài thử dùng dữ liệu lịch sử của một ngôi nhà.

## Tái lập

```powershell
.venv\Scripts\python -m hourly.run
.venv\Scripts\python -m hourly.check
```

[Tệp số liệu](out_hourly/results.json) có kết quả phát triển, kiểm thử và sai số theo tuần. [CSV dự báo](out_hourly/test_predictions.csv) có từng mốc phát, mốc kết thúc giờ, thực đo và dự báo. [Mã nguồn theo giờ](hourly/) có xử lý dữ liệu, huấn luyện, demo và kiểm thử. Mốc tách tập được đặt theo thời gian, và mọi nhãn dùng khi huấn luyện kết thúc trước hoặc đúng tại mốc dự báo đầu TEST.

Lịch sử thí nghiệm dự báo theo bước 10 phút và phân vị nằm ở [bản 29ebd95](https://github.com/trangkhanh-ai/appliances-energy-prediction/tree/29ebd950d865b1eddce9cad803219acde072dc9d). Kết quả của hai giao thức dùng các mốc chấm khác nhau.

Đồ án học phần Ứng dụng trí tuệ nhân tạo trong công nghiệp · Nguyễn Bảo Duy, Trang Mai Quốc Khánh, Lê Trần Nhật Huy.
