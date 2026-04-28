# Mô Tả Các Mô Hình Machine Learning

## Đề tài: Dự đoán Điểm Học Kì II Môn Tin Học Lớp 10

---

## 1. Tổng Quan Hệ Thống

### Dữ liệu đầu vào

| Nguồn             | Mô tả                          | Số mẫu           |
| ----------------- | ------------------------------ | ---------------- |
| Điểm danh         | 18 lớp 10, trường THPT         | 836 bản ghi      |
| Điểm số HK1       | ĐGTX1/2/3, ĐGGK, ĐGCK          | 863 bản ghi      |
| Khảo sát học sinh | Google Form, 10 câu hỏi Likert | 347 bản ghi      |
| **Sau merge**     | Giao giữa điểm danh & điểm số  | **815 học sinh** |

### Biến đầu ra (Target)

- **ĐGCK** (Điểm cuối kỳ HK1 Tin Học) — thang điểm 0–10

### Thống kê target

| Chỉ số       | Giá trị |
| ------------ | ------- |
| Mean         | 8.46    |
| Std          | 0.77    |
| Min          | 5.0     |
| P25          | 8.0     |
| P50 (Median) | 8.5     |
| P75          | 9.0     |
| Max          | 10.0    |

> **Lưu ý:** Phân bố target rất hẹp (75% học sinh đạt 8.0–9.0), khiến R² bị thấp về mặt toán học dù sai số tuyệt đối nhỏ.

---

## 2. Feature Engineering (47 đặc trưng)

### 2.1 Nhóm Điểm Số Cơ Bản (4 features)

| Feature  | Mô tả                            | Nguồn   |
| -------- | -------------------------------- | ------- |
| `dgtx_1` | Điểm đánh giá thường xuyên lần 1 | Điểm số |
| `dgtx_2` | Điểm đánh giá thường xuyên lần 2 | Điểm số |
| `dgtx_3` | Điểm đánh giá thường xuyên lần 3 | Điểm số |
| `dggk`   | Điểm giữa kỳ                     | Điểm số |

### 2.2 Thống Kê ĐGTX (6 features)

| Feature      | Công thức                 | Ý nghĩa                                |
| ------------ | ------------------------- | -------------------------------------- |
| `dgtx_avg`   | mean(ĐGTX1, ĐGTX2, ĐGTX3) | Điểm trung bình thường xuyên           |
| `dgtx_std`   | std(ĐGTX1, ĐGTX2, ĐGTX3)  | Độ biến thiên điểm thường xuyên        |
| `dgtx_min`   | min(ĐGTX1, ĐGTX2, ĐGTX3)  | Điểm thường xuyên thấp nhất            |
| `dgtx_max`   | max(ĐGTX1, ĐGTX2, ĐGTX3)  | Điểm thường xuyên cao nhất             |
| `dgtx_range` | dgtx_max − dgtx_min       | Khoảng điểm thường xuyên               |
| `dgtx_trend` | ĐGTX3 − ĐGTX1             | Xu hướng tiến bộ qua từng lần kiểm tra |

### 2.3 Điểm Danh (6 features)

| Feature              | Mô tả                                  | Nguồn     |
| -------------------- | -------------------------------------- | --------- |
| `tong_vang`          | Tổng số buổi nghỉ (tuyệt đối)          | Điểm danh |
| `ty_le_vang`         | Tỷ lệ vắng = tong_vang / tổng số buổi  | Điểm danh |
| `vang_nua_dau`       | Số buổi vắng nửa đầu HK                | Điểm danh |
| `vang_nua_sau`       | Số buổi vắng nửa sau HK                | Điểm danh |
| `xu_huong_vang`      | vang_nua_sau − vang_nua_dau (xu hướng) | Điểm danh |
| `vang_lien_tiep_max` | Số buổi vắng liên tiếp dài nhất        | Điểm danh |

### 2.4 Tương Tác Điểm–Vắng (2 features)

| Feature              | Công thức             | Ý nghĩa                                 |
| -------------------- | --------------------- | --------------------------------------- |
| `dggk_x_absence`     | ĐGGK × ty_le_vang     | Tác động vắng học lên điểm giữa kỳ      |
| `dgtx_avg_x_absence` | dgtx_avg × ty_le_vang | Tác động vắng học lên điểm thường xuyên |

### 2.5 Polynomial & Tương Tác Điểm – V4 (5 features)

| Feature           | Công thức       | Ý nghĩa                            |
| ----------------- | --------------- | ---------------------------------- |
| `dggk_sq`         | ĐGGK²           | Phi tuyến hóa điểm giữa kỳ         |
| `dgtx_avg_sq`     | dgtx_avg²       | Phi tuyến hóa điểm ĐGTX trung bình |
| `dggk_x_dgtx_avg` | ĐGGK × dgtx_avg | Tương tác giữa GK và ĐGTX          |
| `dggk_x_dgtx_max` | ĐGGK × dgtx_max | Tương tác GK và điểm ĐGTX cao nhất |
| `progression`     | ĐGGK − dgtx_avg | Mức độ tiến bộ từ ĐGTX sang GK     |

### 2.6 Điểm Tổng Hợp – V4 (1 feature)

| Feature          | Công thức                                    | Ý nghĩa                               |
| ---------------- | -------------------------------------------- | ------------------------------------- |
| `weighted_score` | 0.4×ĐGGK + 0.3×ĐGTX3 + 0.2×ĐGTX2 + 0.1×ĐGTX1 | Điểm tổng hợp theo trọng số thời gian |

### 2.7 Thứ Hạng & Z-score Trong Lớp – V4 (4 features)

| Feature                  | Công thức                          | Ý nghĩa                         |
| ------------------------ | ---------------------------------- | ------------------------------- |
| `rank_dggk_in_class`     | percentile rank ĐGGK trong lớp     | Vị trí tương đối (0–1)          |
| `rank_dgtx_avg_in_class` | percentile rank dgtx_avg trong lớp | Vị trí tương đối (0–1)          |
| `zscore_dggk`            | (ĐGGK − mean_lớp) / std_lớp        | Hiệu suất so với trung bình lớp |
| `zscore_dgtx_avg`        | (dgtx_avg − mean_lớp) / std_lớp    | Hiệu suất ĐGTX so với lớp       |

### 2.8 Khảo Sát Học Sinh (10 features – Likert 1–5)

| Feature               | Câu hỏi                    | Scale                                         |
| --------------------- | -------------------------- | --------------------------------------------- |
| `sv_yeu_thich`        | Mức độ yêu thích môn học   | 1 (rất không thích) → 5 (rất thích)           |
| `sv_co_gang`          | Mức độ cố gắng             | 1 (không CG) → 5 (rất CG) —**đảo chiều**      |
| `sv_thoi_gian_tu_hoc` | Thời gian tự học/tuần      | 1 (<30 phút) → 5 (>3 giờ)                     |
| `sv_lam_bai_tap`      | Tần suất làm bài tập       | 1 (không bao giờ) → 5 (luôn luôn)             |
| `sv_tap_trung`        | Mức độ tập trung trên lớp  | 1 (rất mất TC) → 5 (rất tập trung)            |
| `sv_hieu_bai`         | Mức độ hiểu bài trên lớp   | 1 (không hiểu) → 5 (hiểu hoàn toàn)           |
| `sv_on_bai`           | Thói quen ôn bài           | 1 (không bao giờ) → 5 (luôn luôn)             |
| `sv_dien_thoai`       | Sử dụng điện thoại khi học | 1 (rất nhiều) → 5 (không dùng) —**đảo chiều** |
| `sv_muc_tieu`         | Mục tiêu điểm HK2          | 2–5 ứng với mục tiêu điểm khác nhau           |
| `sv_thuc_hanh`        | Khả năng tự thực hành      | 1 (rất kém) → 5 (rất tốt)                     |

### 2.9 Tổng Hợp Khảo Sát (3 features)

| Feature       | Công thức                              | Ý nghĩa                 |
| ------------- | -------------------------------------- | ----------------------- |
| `sv_dong_luc` | mean(yeu_thich, co_gang, muc_tieu)     | Chỉ số động lực học tập |
| `sv_ky_luat`  | mean(tap_trung, on_bai, dien_thoai)    | Chỉ số kỷ luật học tập  |
| `sv_nang_luc` | mean(hieu_bai, thuc_hanh, lam_bai_tap) | Chỉ số năng lực học tập |

### 2.10 Survey × Mask – V4 (4 features)

| Feature            | Công thức                       | Ý nghĩa                              |
| ------------------ | ------------------------------- | ------------------------------------ |
| `sv_dong_luc_real` | sv_dong_luc × has_survey        | Thực sự có khảo sát (0 nếu imputed)  |
| `sv_ky_luat_real`  | sv_ky_luat × has_survey         | Thực sự có khảo sát (0 nếu imputed)  |
| `sv_nang_luc_real` | sv_nang_luc × has_survey        | Thực sự có khảo sát (0 nếu imputed)  |
| `has_survey`       | 1 nếu HS điền form, 0 nếu không | Cờ phân biệt dữ liệu thực vs imputed |

### 2.11 Tương Tác Khảo Sát × Điểm (2 features)

| Feature           | Công thức               | Ý nghĩa                               |
| ----------------- | ----------------------- | ------------------------------------- |
| `dong_luc_x_dgtx` | sv_dong_luc × dgtx_avg  | Tương tác động lực và thành tích ĐGTX |
| `ky_luat_x_vang`  | sv_ky_luat × ty_le_vang | Kỷ luật bù trừ nghỉ học               |

---

## 3. Phương Pháp Huấn Luyện

### 3.1 Chia dữ liệu

- **Train/Test split**: 80% / 20% (stratified random, random_state=42)
- **Train**: 652 học sinh | **Test**: 163 học sinh

### 3.2 Tối ưu siêu tham số (Optuna – Bayesian Search)

- **Thư viện**: [Optuna](https://optuna.org/) v3.x
- **Phương pháp**: TPE (Tree-structured Parzen Estimator) — Bayesian optimization
- **Số lần thử**: 60 trials/model
- **CV nội bộ**: KFold(5) trên tập train

### 3.3 Đánh giá mô hình

- **Cross-Validation**: `RepeatedKFold(n_splits=5, n_repeats=3)` = **15 folds**
- **Metric chính**: RMSE (Root Mean Squared Error)
- **Metric phụ**: MAE, R²

---

## 4. Bốn Mô Hình ML

---

### 4.1 Ridge Regression

#### Lý thuyết

Ridge Regression là hồi quy tuyến tính có regularization L2:

$$
\hat{\beta} = \arg\min_{\beta} \left[ \sum_{i=1}^{n}(y_i - \mathbf{x}_i^T\beta)^2 + \alpha\|\beta\|_2^2 \right]
$$

- **Alpha (α)**: Hệ số phạt — càng lớn, trọng số càng nhỏ và mô hình càng đơn giản
- **Cần chuẩn hóa**: Tất cả features được scale bằng `StandardScaler` trước khi đưa vào Ridge

#### Ưu điểm

- Đơn giản, dễ giải thích
- Ổn định khi features có tương quan cao (multicollinearity)
- Nhanh, không overfit khi alpha lớn
- Cung cấp hệ số hồi quy rõ ràng cho từng feature

#### Nhược điểm

- Giả định quan hệ **tuyến tính** giữa features và target
- Không tự chọn features (khác Lasso)
- Khó nắm bắt phi tuyến trong dữ liệu thực

#### Siêu tham số tối ưu (ví dụ từ các lần chạy)

| Tham số | Phạm vi tìm               | Giá trị tìm được |
| ------- | ------------------------- | ---------------- |
| `alpha` | [0.001, 1000] (log-scale) | ~10–50           |

#### Chuẩn hóa

Features được `StandardScaler` (trừ mean, chia std) trước khi fit.

---

### 4.2 Random Forest Regressor

#### Lý thuyết

Random Forest là ensemble của nhiều Decision Tree, mỗi cây được train trên:

1. **Bootstrap sample**: Lấy mẫu có hoàn lại từ tập train
2. **Random feature subset**: Mỗi split chỉ xem xét `max_features` features ngẫu nhiên

Dự đoán cuối = trung bình của tất cả cây:

$$
\hat{y} = \frac{1}{T}\sum_{t=1}^{T} f_t(\mathbf{x})
$$

#### Ưu điểm

- Xử lý tốt **phi tuyến** và tương tác features
- Robust với outliers và dữ liệu thiếu (sau imputation)
- Cung cấp **feature importance** tự nhiên
- Ít hyperparameter nhạy cảm hơn XGBoost
- Không cần chuẩn hóa features

#### Nhược điểm

- Chậm hơn khi n_estimators lớn
- Có thể overfit nếu cây quá sâu
- Không extrapolate tốt ngoài phạm vi train

#### Siêu tham số tối ưu (Optuna)

| Tham số             | Phạm vi tìm                | Ý nghĩa                      |
| ------------------- | -------------------------- | ---------------------------- |
| `n_estimators`      | [100, 400]                 | Số lượng cây                 |
| `max_depth`         | [3, 20]                    | Độ sâu tối đa của cây        |
| `min_samples_split` | [2, 10]                    | Số mẫu tối thiểu để split    |
| `min_samples_leaf`  | [1, 5]                     | Số mẫu tối thiểu ở lá        |
| `max_features`      | ['sqrt', 'log2', 0.5, 0.7] | Tỷ lệ features xét mỗi split |

---

### 4.3 XGBoost Regressor

#### Lý thuyết

XGBoost (eXtreme Gradient Boosting) là Gradient Boosting với nhiều tối ưu hóa:

Gradient Boosting huấn luyện tuần tự, mỗi cây mới học **phần dư (residuals)** của tổng thể:

$$
F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \eta \cdot h_m(\mathbf{x})
$$

XGBoost thêm:

- **Regularization**: L1 (`reg_alpha`) + L2 (`reg_lambda`) trên leaf weights
- **Column subsampling**: `colsample_bytree` — ngăn overfitting
- **Row subsampling**: `subsample` — stochastic boosting
- **Second-order gradient**: Hội tụ nhanh hơn

#### Ưu điểm

- Thường là model mạnh nhất cho tabular data
- Regularization tích hợp sẵn
- Hỗ trợ early stopping
- Xử lý missing values tự động (không cần imputation)
- Tốc độ nhanh, song song hóa

#### Nhược điểm

- Nhiều hyperparameter nhạy cảm
- Dễ overfit nếu không regularize đúng
- Khó giải thích hơn Ridge

#### Siêu tham số tối ưu (Optuna)

| Tham số            | Phạm vi tìm        | Ý nghĩa                     |
| ------------------ | ------------------ | --------------------------- |
| `n_estimators`     | [100, 500]         | Số vòng boosting            |
| `max_depth`        | [2, 8]             | Độ sâu tối đa mỗi cây       |
| `learning_rate`    | [0.01, 0.3] (log)  | Bước học (shrinkage)        |
| `subsample`        | [0.6, 1.0]         | Tỷ lệ mẫu train mỗi vòng    |
| `colsample_bytree` | [0.5, 1.0]         | Tỷ lệ features mỗi cây      |
| `reg_alpha`        | [0.0001, 10] (log) | L1 regularization           |
| `reg_lambda`       | [0.0001, 10] (log) | L2 regularization           |
| `min_child_weight` | [1, 10]            | Tổng Hessian tối thiểu ở lá |

---

### 4.4 Stacking Ensemble

#### Lý thuyết

Stacking (Stacked Generalization) kết hợp nhiều base models thông qua một meta-learner:

**Layer 1 (Base models)**: Mỗi base model tạo ra dự đoán cross-validation (out-of-fold predictions):

- Ridge Regression
- Random Forest
- XGBoost

**Layer 2 (Meta-learner)**: Dùng dự đoán của 3 base models làm features mới để train một model con:

- **Meta-learner**: Ridge Regression (`alpha=1.0`) — linear, ít overfit

```
Input Features (47) → Ridge   ─┐
Input Features (47) → RF      ─┤─ [Ridge_pred, RF_pred, XGB_pred] → Meta-Ridge → Prediction
Input Features (47) → XGBoost ─┘
```

Sklearn `StackingRegressor` sử dụng **CV=5** để tạo out-of-fold predictions, tránh leak.

#### Ưu điểm

- Khai thác điểm mạnh của từng model con
- Tự động học cách "kết hợp" tối ưu qua meta-learner
- Thường đạt RMSE thấp hơn từng model đơn lẻ
- Giảm variance (như voting/averaging)

#### Nhược điểm

- Chậm hơn nhiều (train n_base × CV_folds lần)
- Phức tạp hơn, khó giải thích
- Cần đủ dữ liệu để tránh overfitting meta-learner

#### Cấu hình

```python
StackingRegressor(
    estimators=[
        ('ridge', Pipeline([scaler, Ridge(alpha=best_alpha)])),
        ('rf',    RandomForestRegressor(**best_rf_params)),
        ('xgb',   XGBRegressor(**best_xgb_params)),
    ],
    final_estimator=Ridge(alpha=1.0),
    cv=5,
    passthrough=False,
)
```

---

## 5. Kết Quả & Đánh Giá

### 5.1 Metrics chính

| Mô hình       | Train RMSE | Test RMSE | Test MAE | Test R² | CV RMSE |
| ------------- | ---------- | --------- | -------- | ------- | ------- |
| Ridge         | —          | —         | —        | —       | —       |
| Random Forest | —          | —         | —        | —       | —       |
| XGBoost       | —          | —         | —        | —       | —       |
| **Stacking**  | —          | —         | —        | —       | —       |

> _Bảng kết quả đầy đủ xem tại `outputs/data/model_comparison_results.csv`_

### 5.2 Tại sao R² thấp (~0.08–0.19)?

R² bị "phạt" vì mẫu số (total variance) rất nhỏ:

$$
R^2 = 1 - \frac{SS_{res}}{SS_{tot}} = 1 - \frac{\sum(y_i - \hat{y}_i)^2}{\sum(y_i - \bar{y})^2}
$$

Khi std(target) = 0.77 (phân bố hẹp), SS_tot nhỏ → R² thấp dù RMSE ổn.

**Cách giải thích đúng**: RMSE ~0.67–0.69 nghĩa là dự đoán sai trung bình **dưới 1 điểm** trên thang 10 — chấp nhận được cho bài toán tư vấn học sinh.

### 5.3 Feature quan trọng nhất (theo tương quan Pearson với ĐGCK)

| Rank | Feature           | Pearson r | Ý nghĩa                   |
| ---- | ----------------- | --------- | ------------------------- |
| 1    | `weighted_score`  | ~0.39     | Điểm tổng hợp ĐGGK + ĐGTX |
| 2    | `dggk_x_dgtx_max` | ~0.38     | Tương tác GK × ĐGTX max   |
| 3    | `dggk_x_dgtx_avg` | ~0.37     | Tương tác GK × ĐGTX avg   |
| 4    | `dgtx_avg_sq`     | ~0.36     | Bình phương ĐGTX avg      |
| 5    | `dgtx_max`        | ~0.36     | Điểm ĐGTX cao nhất        |

---

## 6. Pipeline Tóm Tắt

```
[Điểm Danh Excel] ────┐
[Điểm Số Excel]   ────┤ → Merge → Feature Engineering (47 features) → Train/Test Split
[Khảo Sát Google] ────┘                                                     │
                                                                             ▼
                                        ┌─────────────────────────────────────────┐
                                        │   Optuna Bayesian Search (60 trials)    │
                                        │   ┌──────────┐  ┌─────┐  ┌─────────┐  │
                                        │   │  Ridge   │  │ RF  │  │ XGBoost │  │
                                        │   └──────────┘  └─────┘  └─────────┘  │
                                        └─────────────────────────────────────────┘
                                                            │
                                                            ▼
                                              ┌─────────────────────┐
                                              │  Stacking Ensemble  │
                                              │  (Meta: Ridge)      │
                                              └─────────────────────┘
                                                            │
                                              RepeatedKFold 3×5 Evaluation
                                                            │
                                              best_model.pkl + all_models.pkl
```

---

## 7. Cách Sử Dụng Mô Hình

### Dự đoán với Flask API

```bash
curl -X POST http://localhost:3000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "dgtx_1": 8.5, "dgtx_2": 9.0, "dgtx_3": 8.5,
    "dggk": 8.0, "tong_vang": 1,
    "sv_yeu_thich": 4, "sv_co_gang": 4,
    "sv_thoi_gian_tu_hoc": 2, "sv_lam_bai_tap": 3,
    "sv_tap_trung": 4, "sv_hieu_bai": 4,
    "sv_on_bai": 3, "sv_dien_thoai": 4,
    "sv_muc_tieu": 5, "sv_thuc_hanh": 3
  }'
```

### Response mẫu

```json
{
  "best_prediction": 8.73,
  "best_model": "Stacking",
  "rating": "Giỏi",
  "rating_class": "excellent",
  "all_predictions": {
    "ridge": 8.65,
    "random_forest": 8.71,
    "xgboost": 8.68,
    "stacking": 8.73
  }
}
```

---

## 8. Thư Viện Sử Dụng

| Thư viện     | Version | Mục đích                         |
| ------------ | ------- | -------------------------------- |
| scikit-learn | ≥1.3    | Ridge, RF, Stacking, CV, metrics |
| xgboost      | ≥2.0    | XGBoost model                    |
| optuna       | ≥3.0    | Bayesian hyperparameter search   |
| pandas       | ≥2.0    | Data manipulation                |
| numpy        | ≥1.24   | Numerical operations             |
| openpyxl     | ≥3.1    | Đọc file Excel                   |
| Flask        | ≥3.0    | Web demo API                     |

---

_Tài liệu này mô tả pipeline phiên bản V4. Cập nhật lần cuối: 2026._
