# Dự báo tiêu thụ năng lượng của tòa nhà

Mở và Run All lần lượt 01 → 02 → 03 → 04. Notebook 02 huấn luyện lại mô hình chính; notebook 03 tính lại chỉ số từ CSV; notebook 04 chạy kiểm thử, đối chiếu cả LSTM đã lưu và demo SQLite.

`ma_nguon/`: toàn bộ 25 tệp Python gốc được chuyển thành notebook, mỗi hàm một cell. Có đầy đủ baseline, feature engineering, tuning, huấn luyện cây/LSTM, hiệu chỉnh, đánh giá, demo và tests. Chạy các cell định nghĩa không tự khởi động tìm kiếm hay ghi đè TEST.

`ket_qua_goc/`: ba notebook đã chốt của phiên báo cáo để bộ kiểm cũ đối chiếu.

Notebook tự tạo `_runtime/` từ các cell mã nguồn đúng SHA-256 và bản sao dữ liệu/kết quả. Đây là thư mục chạy sinh tự động; nguồn để đọc và chỉnh sửa là notebook. Không cần tải lại dataset. Không cần có repo cũ hoặc file Python bên ngoài gói.

Cài Python 3.12, `pip install -r requirements-lock.txt`, `pip install -r requirements-research.txt`, và PyTorch 2.11.0 theo README gốc nếu chưa có. Mở Jupyter từ thư mục này. Huấn luyện HGB dùng CPU; LSTM đã lưu được kiểm suy luận bằng PyTorch.

Không tự train lại toàn bộ nghiên cứu khi Run All: vòng tuning/LSTM gốc đã có kết quả lưu, mã huấn luyện nằm trong các notebook nguồn. Việc tái lập mô hình chính được chạy thật. Không dùng TEST để chọn lại cấu hình. Thời gian, GPU và kích thước mô hình trong báo cáo thuộc phiên đo gốc.

Notebook nguồn `ma_nguon/run_all.ipynb` thực thi lại toàn bộ pipeline mốc cũ nếu Run All, có thể mất vài phút; chỉ ghi vào `_runtime/out`. Các notebook nguồn khác chủ yếu định nghĩa hàm. Cả 32 notebook đã được thực thi và kiểm không có cell lỗi. Bộ kiểm thử ứng dụng chạy trong notebook 04.
