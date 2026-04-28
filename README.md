**Predict_IT_Score — ML demo (Tin Học HKII Lớp 10)**

Ngắn gọn

- Dự án chứa: mã huấn luyện, model đã lưu, và web demo (Flask) tại `web_demo/`.
- Giao diện web cho phép dự đoán điểm cuối kỳ và xem thông tin dataset + features.

Yêu cầu

- Windows/ macOS / Linux (hướng dẫn dưới dùng bash/zsh)
- Python 3.8+ (khuyến nghị dùng venv)

Thiết lập (môi trường local)

1. Tạo và kích hoạt virtualenv

- a. Với máy macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

- b. Với máy Windows: mở PowerShell (hoặc Command Prompt):

```powershell
python -m venv .venv
# PowerShell
.\.venv\Scripts\Activate.ps1
# hoặc Command Prompt
.\.venv\Scripts\activate
```

2. Cài dependencies:

````
  ```powershell
  pip install -r requirements.txt
````

Lưu ý: nếu PowerShell chặn việc chạy script khi activate (`ExecutionPolicy`), chạy `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` với quyền administrator, hoặc dùng Command Prompt activation above.

Chuẩn bị dữ liệu & mô hình

- Dữ liệu xử lý sẵn: `outputs/data/processed_dataset.csv`
- Mô hình đã huấn luyện: `outputs/models/best_model.pkl` và `outputs/models/all_models.pkl`.
- Biểu đồ (nếu có): `outputs/charts/` (PNG files).

Nếu bạn cần tái tạo dữ liệu/mô hình, chạy các notebook trong `notebooks/` (ví dụ):

```bash
# tạo/chuẩn hoá dữ liệu và huấn luyện model (các notebook có thể mất thời gian)
python3 notebooks/predict_it_score_v4.py
```

Chạy web demo (Flask)

1. Kích hoạt virtualenv (nếu chưa): `source .venv/bin/activate`
2. Khởi chạy server:

```bash
python web_demo/app.py
```

- Mặc định server chạy ở `http://localhost:3001`.
- Trang chính: `http://localhost:3001/` (giao diện trong `web_demo/templates/index.html`).

API endpoints

- `POST /predict` — body JSON chứa các trường sau (định dạng ví dụ):

  ```json
  {
    "dgtx_1": 8.0,
    "dgtx_2": 7.5,
    "dgtx_3": 8.0,
    "dggk": 8.0,
    "tong_vang": 0,
    "sv_yeu_thich": 3,
    "sv_co_gang": 4,
    "sv_thoi_gian_tu_hoc": 1,
    "sv_lam_bai_tap": 3,
    "sv_tap_trung": 4,
    "sv_hieu_bai": 4,
    "sv_on_bai": 3,
    "sv_dien_thoai": 4,
    "sv_muc_tieu": 5,
    "sv_thuc_hanh": 3
  }
  ```

  Response: JSON với `best_prediction`, `all_predictions`, `best_model`, ...

- `GET /api/dataset` — trả về thống kê dataset và `class_data` (toàn bộ dữ liệu theo lớp). Trường chính:
  - `overview` — tổng quan dataset
  - `grade_distribution` — phân bố xếp loại
  - `class_distribution` — số học sinh mỗi lớp
  - `feature_groups` — mô tả nhóm features
  - `class_data` — dict: `10A1`... chứa danh sách học sinh (có `ho_ten`, `dgck`, `dgtx_*`, ...)

- `GET /charts/<filename>` — phục vụ file ảnh từ `outputs/charts/`.

Frontend thay đổi quan trọng

- `web_demo/templates/index.html` hiện hiển thị toàn bộ dữ liệu theo lớp (scroll dọc) và cho phép chọn từng lớp.

Gợi ý debug / troubleshooting

- Nếu server báo thiếu file (ví dụ `best_model.pkl` hoặc `processed_dataset.csv`), chạy notebook tương ứng để sinh ra `outputs/`.
- Nếu port 3001 đã dùng, dừng tiến trình khác hoặc sửa `app.py` để đổi port.
  - Dùng `lsof -i :3001` để tìm PID và `kill` nếu cần.
- Nếu gặp lỗi package, kiểm tra virtualenv đã active và `pip install -r requirements.txt`.

Đóng góp

- Code chính server: `web_demo/app.py`
- Template: `web_demo/templates/index.html`
- Ghi chú: giữ thư mục `outputs/` (models, data, charts) cùng cấp repo để web demo hoạt động.
