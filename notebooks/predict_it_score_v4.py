# %% [markdown]
# # Dự đoán Điểm Học Kì II Môn Tin Học Lớp 10 (V4 – Improved)
#
# **Cải tiến so với V3:**
# 1. `has_survey` flag – phân biệt dữ liệu thực vs điền median
# 2. Thêm feature thứ hạng trong lớp & hiệu suất tương đối
# 3. Polynomial features cho cặp điểm quan trọng nhất
# 4. **4 Models**: Ridge, Random Forest, XGBoost, Stacking Ensemble
# 5. **Stacking Ensemble** – kết hợp 3 base models (Ridge, RF, XGB) → meta Ridge
# 6. **Optuna** – Bayesian hyper-parameter optimization (60 trials/model)
# 7. **RepeatedKFold (3×5)** – đánh giá ổn định hơn

# %% [markdown]
# ## 1. SETUP

# %%
import matplotlib
matplotlib.use('Agg')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os, re, warnings, pickle, json, zipfile
from pathlib import Path
from datetime import datetime

from sklearn.model_selection import (
    cross_val_score, KFold, RepeatedKFold, StratifiedKFold,
    train_test_split, GridSearchCV, cross_val_predict
)
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.base import clone
import xgboost as xgb
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)
import openpyxl

warnings.filterwarnings('ignore')
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 12
plt.rcParams['figure.dpi'] = 150
sns.set_style('whitegrid')
sns.set_palette('Set2')

if os.path.exists('/kaggle/input'):
    DATA_DIR = '/kaggle/input/predict-it-score/datasets'
    OUTPUT_DIR = '/kaggle/working/outputs'
else:
    DATA_DIR = 'datasets'
    OUTPUT_DIR = 'outputs'

os.makedirs(f'{OUTPUT_DIR}/charts', exist_ok=True)
os.makedirs(f'{OUTPUT_DIR}/models', exist_ok=True)
os.makedirs(f'{OUTPUT_DIR}/data', exist_ok=True)

print(f"Data: {DATA_DIR} | Output: {OUTPUT_DIR}")
print("Setup complete (V4)!")

# %% [markdown]
# ## 2. ĐỌC DỮ LIỆU (giữ nguyên từ V3)

# %%
def extract_class_number(filename):
    match = re.search(r'10[aA](\d+)', filename)
    return int(match.group(1)) if match else None


def load_attendance_data(filepath):
    wb = openpyxl.load_workbook(filepath)
    ws = wb.active
    tiet_col = None
    row4 = {c.column: c.value for c in ws[4]}
    for col_idx, val in row4.items():
        if val == 'TIẾT':
            tiet_col = col_idx
            break
    if tiet_col is None:
        for col_idx, val in row4.items():
            if val == 1:
                tiet_col = col_idx - 1
                break
    if tiet_col is None:
        wb.close()
        return []
    attendance_start = tiet_col + 1
    attendance_end = attendance_start
    for col_idx in range(attendance_start, ws.max_column + 1):
        val = row4.get(col_idx)
        if isinstance(val, (int, float)):
            attendance_end = col_idx
        else:
            break
    total_sessions = attendance_end - attendance_start + 1
    dates = [ws.cell(6, c).value for c in range(attendance_start, attendance_end + 1)]
    hk1_cutoff = datetime(2026, 1, 15)
    students = []
    for r in range(8, ws.max_row + 1):
        stt = ws.cell(r, 1).value
        if stt is None or not isinstance(stt, (int, float)):
            continue
        name = ws.cell(r, 2).value
        if name is None:
            continue
        name = str(name).strip()
        total_absent = hk1_absent = hk2_absent = 0
        first_half_absent = second_half_absent = 0
        max_consecutive = current_consecutive = 0
        mid_point = total_sessions // 2
        for i, c in enumerate(range(attendance_start, attendance_end + 1)):
            val = ws.cell(r, c).value
            is_absent = (str(val).strip().upper() == 'V') if val is not None else False
            if is_absent:
                total_absent += 1
                current_consecutive += 1
                max_consecutive = max(max_consecutive, current_consecutive)
                if i < mid_point:
                    first_half_absent += 1
                else:
                    second_half_absent += 1
                try:
                    if i < len(dates) and dates[i] is not None:
                        if dates[i] < hk1_cutoff:
                            hk1_absent += 1
                        else:
                            hk2_absent += 1
                except (AttributeError, TypeError):
                    pass
            else:
                current_consecutive = 0
        absence_rate = total_absent / total_sessions if total_sessions > 0 else 0
        students.append({
            'ho_ten': name,
            'tong_so_buoi': total_sessions,
            'tong_vang': total_absent,
            'ty_le_vang': round(absence_rate, 4),
            'vang_nua_dau': first_half_absent,
            'vang_nua_sau': second_half_absent,
            'xu_huong_vang': second_half_absent - first_half_absent,
            'vang_lien_tiep_max': max_consecutive,
        })
    wb.close()
    return students


def load_score_data(filepath):
    wb = openpyxl.load_workbook(filepath)
    ws = wb.active
    data_start_row = None
    for r in range(1, ws.max_row + 1):
        if ws.cell(r, 1).value == 1:
            data_start_row = r
            break
    if data_start_row is None:
        wb.close()
        return []
    def safe_float(v):
        if v is None:
            return np.nan
        try:
            return float(v)
        except (ValueError, TypeError):
            return np.nan
    students = []
    for r in range(data_start_row, ws.max_row + 1):
        stt = ws.cell(r, 1).value
        if stt is None or not isinstance(stt, (int, float)):
            continue
        name = ws.cell(r, 2).value
        if name is None:
            continue
        students.append({
            'ho_ten': str(name).strip(),
            'dgtx_1': safe_float(ws.cell(r, 3).value),
            'dgtx_2': safe_float(ws.cell(r, 4).value),
            'dgtx_3': safe_float(ws.cell(r, 5).value),
            'dggk': safe_float(ws.cell(r, 6).value),
            'dgck': safe_float(ws.cell(r, 7).value),
        })
    wb.close()
    return students


def load_survey_data(filepath):
    df_s = pd.read_excel(filepath)
    df_s.columns = [c.strip() for c in df_s.columns]
    col_rename = {
        'Họ và tên': 'ho_ten',
        'Lớp': 'lop_survey',
        'Mức độ yêu thích môn học': 'sv_yeu_thich',
        'Mức độ cố gắng chinh phục điểm đối với môn học này': 'sv_co_gang',
        'Trung bình mỗi tuần bạn dành bao nhiêu thời gian tự học môn này?': 'sv_thoi_gian_tu_hoc',
        'Bạn làm bài tập môn này với tần suất như thế nào?': 'sv_lam_bai_tap',
        'Mức độ tập trung trên lớp': 'sv_tap_trung',
        'Mức độ hiểu bài trên lớp': 'sv_hieu_bai',
        'Thói quen ôn bài sau giờ học': 'sv_on_bai',
        'Mức độ sử dụng điện thoại khi học': 'sv_dien_thoai',
        'Mục tiêu điểm HK2': 'sv_muc_tieu',
        'Khả năng tự thực hành': 'sv_thuc_hanh',
    }
    df_s = df_s.rename(columns=col_rename)
    def extract_likert(val):
        if pd.isna(val):
            return np.nan
        match = re.match(r'^(\d+)', str(val).strip())
        return int(match.group(1)) if match else np.nan
    survey_cols = [c for c in col_rename.values() if c.startswith('sv_')]
    for col in survey_cols:
        if col in df_s.columns:
            df_s[col] = df_s[col].apply(extract_likert)
    if 'sv_co_gang' in df_s.columns:
        df_s['sv_co_gang'] = df_s['sv_co_gang'].map({1: 5, 2: 4, 3: 3, 4: 2})
    def parse_class(val):
        if pd.isna(val):
            return None
        match = re.search(r'[aA]?(\d+)', str(val).strip())
        return int(match.group(1)) if match else None
    df_s['lop'] = df_s['lop_survey'].apply(parse_class)
    keep_cols = ['ho_ten', 'lop'] + [c for c in survey_cols if c in df_s.columns]
    return df_s[keep_cols]


# %%
def normalize_name(name):
    if pd.isna(name):
        return ''
    return ' '.join(str(name).lower().strip().split())


print("Loading data...")
attendance_dir = os.path.join(DATA_DIR, 'diem_danh')
all_attendance = []
for f in sorted(os.listdir(attendance_dir)):
    if not f.endswith('.xlsx'):
        continue
    class_num = extract_class_number(f)
    if class_num is None:
        continue
    students = load_attendance_data(os.path.join(attendance_dir, f))
    for s in students:
        s['lop'] = class_num
    all_attendance.extend(students)
df_attendance = pd.DataFrame(all_attendance)

score_dir = os.path.join(DATA_DIR, 'diem_hk1_lop10')
all_scores = []
for f in sorted(os.listdir(score_dir)):
    if not f.endswith('.xlsx'):
        continue
    class_num = extract_class_number(f)
    if class_num is None:
        continue
    students = load_score_data(os.path.join(score_dir, f))
    for s in students:
        s['lop'] = class_num
    all_scores.extend(students)
df_scores = pd.DataFrame(all_scores)

survey_path = os.path.join(DATA_DIR, 'student_responses.xlsx')
df_survey = load_survey_data(survey_path)
survey_cols = [c for c in df_survey.columns if c.startswith('sv_')]

print(f"Attendance: {len(df_attendance)} | Scores: {len(df_scores)} | Survey: {len(df_survey)}")

# Merge
for df_tmp in [df_attendance, df_scores, df_survey]:
    df_tmp['name_key'] = df_tmp['ho_ten'].apply(normalize_name)
df_attendance['merge_key'] = df_attendance['name_key'] + '_' + df_attendance['lop'].astype(str)
df_scores['merge_key'] = df_scores['name_key'] + '_' + df_scores['lop'].astype(str)
df_survey['merge_key'] = df_survey['name_key'] + '_' + df_survey['lop'].astype(str)

df = pd.merge(df_attendance, df_scores.drop(columns=['ho_ten', 'lop', 'name_key']),
              on='merge_key', how='inner')
# Xử lý duplicate survey: nếu 1 HS trả lời nhiều lần, lấy lần cuối
df_survey_dedup = df_survey.sort_values('merge_key').drop_duplicates(subset='merge_key', keep='last')
df = pd.merge(df, df_survey_dedup[['merge_key'] + survey_cols], on='merge_key', how='left')

print(f"Merged: {len(df)} students, {df[survey_cols[0]].notna().sum()} with survey data")

# %% [markdown]
# ## 3. FEATURE ENGINEERING

# %%
df = df.dropna(subset=['dgck'])

# ── Điền missing VÀ tạo cờ has_survey ──
# !! Quan trọng: has_survey=1 nếu student thực sự điền form, =0 nếu imputed
df['has_survey'] = df[survey_cols[0]].notna().astype(int)

# Điền missing điểm
for col in ['dgtx_1', 'dgtx_2', 'dgtx_3', 'dggk']:
    df[col] = df[col].fillna(df[col].median())

# Điền missing điểm danh
for col in ['tong_vang', 'ty_le_vang', 'vang_nua_dau', 'vang_nua_sau',
            'xu_huong_vang', 'vang_lien_tiep_max']:
    df[col] = df[col].fillna(0)

# Điền missing survey = median của những người ĐÃ điền (không phải toàn bộ)
for col in survey_cols:
    survey_median = df.loc[df['has_survey'] == 1, col].median()
    df[col] = df[col].fillna(survey_median if not pd.isna(survey_median) else 3)

# ── Features điểm cơ bản ──
df['dgtx_avg'] = df[['dgtx_1', 'dgtx_2', 'dgtx_3']].mean(axis=1)
df['dgtx_std'] = df[['dgtx_1', 'dgtx_2', 'dgtx_3']].std(axis=1).fillna(0)
df['dgtx_min'] = df[['dgtx_1', 'dgtx_2', 'dgtx_3']].min(axis=1)
df['dgtx_max'] = df[['dgtx_1', 'dgtx_2', 'dgtx_3']].max(axis=1)
df['dgtx_range'] = df['dgtx_max'] - df['dgtx_min']
df['dgtx_trend'] = df['dgtx_3'] - df['dgtx_1']

# ── Features tương tác điểm-vắng ──
df['dggk_x_absence'] = df['dggk'] * df['ty_le_vang']
df['dgtx_avg_x_absence'] = df['dgtx_avg'] * df['ty_le_vang']

# ── [MỚI V4] Polynomial features của điểm số quan trọng ──
df['dggk_sq'] = df['dggk'] ** 2
df['dgtx_avg_sq'] = df['dgtx_avg'] ** 2
df['dggk_x_dgtx_avg'] = df['dggk'] * df['dgtx_avg']
df['dggk_x_dgtx_max'] = df['dggk'] * df['dgtx_max']
df['progression'] = df['dggk'] - df['dgtx_avg']  # Tiến bộ từ ĐGTX → ĐGGK

# ── [MỚI V4] Weighted score (điểm tổng hợp theo trọng số) ──
df['weighted_score'] = 0.4 * df['dggk'] + 0.3 * df['dgtx_3'] + 0.2 * df['dgtx_2'] + 0.1 * df['dgtx_1']

# ── [MỚI V4] Thứ hạng trong lớp (rank features) ──
df['rank_dggk_in_class'] = df.groupby('lop')['dggk'].rank(pct=True)  # percentile rank 0-1
df['rank_dgtx_avg_in_class'] = df.groupby('lop')['dgtx_avg'].rank(pct=True)

# ── [MỚI V4] Z-score trong lớp (hiệu suất tương đối) ──
df['zscore_dggk'] = df.groupby('lop')['dggk'].transform(lambda x: (x - x.mean()) / (x.std() + 1e-6))
df['zscore_dgtx_avg'] = df.groupby('lop')['dgtx_avg'].transform(lambda x: (x - x.mean()) / (x.std() + 1e-6))

# ── Features tổng hợp khảo sát ──
df['sv_dong_luc'] = df[['sv_yeu_thich', 'sv_co_gang', 'sv_muc_tieu']].mean(axis=1)
df['sv_ky_luat'] = df[['sv_tap_trung', 'sv_on_bai', 'sv_dien_thoai']].mean(axis=1)
df['sv_nang_luc'] = df[['sv_hieu_bai', 'sv_thuc_hanh', 'sv_lam_bai_tap']].mean(axis=1)

# ── [MỚI V4] Survey × has_survey (nhân 0 nếu không có khảo sát) ──
# Điều này cho model biết "đây là real data hay imputed"
for col in ['sv_dong_luc', 'sv_ky_luat', 'sv_nang_luc']:
    df[col + '_real'] = df[col] * df['has_survey']

# ── Tương tác khảo sát × điểm ──
df['dong_luc_x_dgtx'] = df['sv_dong_luc'] * df['dgtx_avg']
df['ky_luat_x_vang'] = df['sv_ky_luat'] * df['ty_le_vang']

print(f"Mẫu: {len(df)} | Có khảo sát: {df['has_survey'].sum()} ({df['has_survey'].mean()*100:.1f}%)")

# %%
FEATURE_COLS = [
    # Điểm số HK1 (4)
    'dgtx_1', 'dgtx_2', 'dgtx_3', 'dggk',
    # Thống kê ĐGTX (6)
    'dgtx_avg', 'dgtx_std', 'dgtx_min', 'dgtx_max', 'dgtx_range', 'dgtx_trend',
    # Điểm danh (6)
    'tong_vang', 'ty_le_vang', 'vang_nua_dau', 'vang_nua_sau',
    'xu_huong_vang', 'vang_lien_tiep_max',
    # Tương tác điểm-vắng (2)
    'dggk_x_absence', 'dgtx_avg_x_absence',
    # [V4] Polynomial điểm (5)
    'dggk_sq', 'dgtx_avg_sq', 'dggk_x_dgtx_avg', 'dggk_x_dgtx_max', 'progression',
    # [V4] Weighted score (1)
    'weighted_score',
    # [V4] Rank & z-score (4)
    'rank_dggk_in_class', 'rank_dgtx_avg_in_class',
    'zscore_dggk', 'zscore_dgtx_avg',
    # Khảo sát gốc (10)
    'sv_yeu_thich', 'sv_co_gang', 'sv_thoi_gian_tu_hoc', 'sv_lam_bai_tap',
    'sv_tap_trung', 'sv_hieu_bai', 'sv_on_bai', 'sv_dien_thoai',
    'sv_muc_tieu', 'sv_thuc_hanh',
    # Tổng hợp khảo sát (3)
    'sv_dong_luc', 'sv_ky_luat', 'sv_nang_luc',
    # [V4] Survey × has_survey mask (3)
    'sv_dong_luc_real', 'sv_ky_luat_real', 'sv_nang_luc_real',
    # [V4] has_survey flag (1)
    'has_survey',
    # Tương tác khảo sát (2)
    'dong_luc_x_dgtx', 'ky_luat_x_vang',
]
FEATURE_COLS = [c for c in FEATURE_COLS if c in df.columns]
TARGET_COL = 'dgck'

X = df[FEATURE_COLS].copy()
y = df[TARGET_COL].copy()
print(f"Features: {len(FEATURE_COLS)} | Samples: {len(X)}")

# %% [markdown]
# ## 4. TRAIN/TEST SPLIT

# %%
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Train: {len(X_train)} | Test: {len(X_test)}")
print(f"Target – Train mean: {y_train.mean():.2f}, std: {y_train.std():.2f}")

# Helper evaluation function
def evaluate(name, y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {'Model': name, 'RMSE': rmse, 'MAE': mae, 'R2': r2}

# %% [markdown]
# ## 5. HYPERPARAMETER OPTIMIZATION (Optuna – Bayesian)

# %%
print("=" * 60)
print("BAYESIAN HYPERPARAMETER SEARCH (Optuna)")
print("=" * 60)

N_TRIALS = 60   # số lần thử mỗi model
CV_FOLDS = 5

def cv_rmse(model, X_tr, y_tr, scaled=False):
    kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=42)
    _X = X_train_scaled if scaled else X_tr
    scores = cross_val_score(model, _X, y_tr, cv=kf,
                              scoring='neg_mean_squared_error', n_jobs=-1)
    return np.sqrt(-scores.mean())


# ── Ridge ──
def ridge_objective(trial):
    alpha = trial.suggest_float('alpha', 1e-3, 1e3, log=True)
    return cv_rmse(Ridge(alpha=alpha), X_train, y_train, scaled=True)

study_ridge = optuna.create_study(direction='minimize')
study_ridge.optimize(ridge_objective, n_trials=N_TRIALS, show_progress_bar=False)
best_ridge_params = study_ridge.best_params
print(f"Ridge best   – alpha={best_ridge_params['alpha']:.4f}  CV RMSE={study_ridge.best_value:.4f}")

ridge_model = Ridge(alpha=best_ridge_params['alpha'])
ridge_model.fit(X_train_scaled, y_train)


# ── Random Forest ──
def rf_objective(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 400),
        'max_depth': trial.suggest_int('max_depth', 3, 20),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 10),
        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 5),
        'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', 0.5, 0.7]),
    }
    return cv_rmse(RandomForestRegressor(random_state=42, n_jobs=-1, **params),
                   X_train, y_train, scaled=False)

study_rf = optuna.create_study(direction='minimize')
study_rf.optimize(rf_objective, n_trials=N_TRIALS, show_progress_bar=False)
best_rf_params = study_rf.best_params
print(f"RF best      – {best_rf_params}  CV RMSE={study_rf.best_value:.4f}")

rf_model = RandomForestRegressor(random_state=42, n_jobs=-1, **best_rf_params)
rf_model.fit(X_train, y_train)


# ── XGBoost ──
def xgb_objective(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 500),
        'max_depth': trial.suggest_int('max_depth', 2, 8),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-4, 10.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-4, 10.0, log=True),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
    }
    return cv_rmse(xgb.XGBRegressor(random_state=42, verbosity=0, **params),
                   X_train, y_train, scaled=False)

study_xgb = optuna.create_study(direction='minimize')
study_xgb.optimize(xgb_objective, n_trials=N_TRIALS, show_progress_bar=False)
best_xgb_params = study_xgb.best_params
print(f"XGB best     – {best_xgb_params}  CV RMSE={study_xgb.best_value:.4f}")

xgb_model = xgb.XGBRegressor(random_state=42, verbosity=0, **best_xgb_params)
xgb_model.fit(X_train, y_train)

print("\nAll base models trained!")

# %% [markdown]
# ## 6. STACKING ENSEMBLE

# %%
print("=" * 60)
print("TRAINING STACKING ENSEMBLE")
print("=" * 60)

# Base estimators (dùng lại params đã tối ưu – 3 base models)
estimators = [
    ('ridge', Pipeline([('scaler', StandardScaler()), ('model', Ridge(alpha=best_ridge_params['alpha']))])),
    ('rf', RandomForestRegressor(random_state=42, n_jobs=-1, **best_rf_params)),
    ('xgb', xgb.XGBRegressor(random_state=42, verbosity=0, **best_xgb_params)),
]

# Meta-learner: Ridge (linear, ít overfit)
stack_model = StackingRegressor(
    estimators=estimators,
    final_estimator=Ridge(alpha=1.0),
    cv=5,
    n_jobs=-1,
    passthrough=False,
)
stack_model.fit(X_train, y_train)
print("Stacking trained!")

# %% [markdown]
# ## 7. ĐÁNH GIÁ TẤT CẢ MÔ HÌNH

# %%
print("=" * 60)
print("TEST SET EVALUATION")
print("=" * 60)

preds = {
    'Ridge': (ridge_model.predict(X_test_scaled), True),
    'Random Forest': (rf_model.predict(X_test), False),
    'XGBoost': (xgb_model.predict(X_test), False),
    'Stacking': (stack_model.predict(X_test), False),
}

rows = []
for model_name_key, (y_pred, _) in preds.items():
    row = evaluate(model_name_key, y_test, y_pred)
    rows.append(row)
    print(f"  {model_name_key:<20} RMSE={row['RMSE']:.4f}  MAE={row['MAE']:.4f}  R²={row['R2']:.4f}")

df_results = pd.DataFrame(rows).sort_values('RMSE')
print()
print(df_results.round(4).to_string(index=False))

# %%
# Cross-validation (RepeatedKFold 3×5)
print("\n" + "=" * 60)
print("REPEATED K-FOLD CV (3×5 = 15 folds)")
print("=" * 60)

rkf = RepeatedKFold(n_splits=5, n_repeats=3, random_state=42)

cv_results = {}
model_cv_map = {
    'Ridge': (ridge_model, True),
    'Random Forest': (rf_model, False),
    'XGBoost': (xgb_model, False),
}

for name, (model, scaled) in model_cv_map.items():
    _X = X_train_scaled if scaled else X_train
    cv_rmse_scores = np.sqrt(-cross_val_score(model, _X, y_train, cv=rkf,
                                               scoring='neg_mean_squared_error', n_jobs=-1))
    cv_r2_scores = cross_val_score(model, _X, y_train, cv=rkf, scoring='r2', n_jobs=-1)
    cv_results[name] = {'rmse': cv_rmse_scores, 'r2': cv_r2_scores}
    print(f"  {name:<20} CV RMSE={cv_rmse_scores.mean():.4f}±{cv_rmse_scores.std():.4f}  "
          f"R²={cv_r2_scores.mean():.4f}±{cv_r2_scores.std():.4f}")

# Thêm CV Stacking
cv_rmse_stack = np.sqrt(-cross_val_score(stack_model, X_train, y_train, cv=KFold(5, shuffle=True, random_state=42),
                                          scoring='neg_mean_squared_error', n_jobs=-1))
cv_r2_stack = cross_val_score(stack_model, X_train, y_train, cv=KFold(5, shuffle=True, random_state=42),
                               scoring='r2', n_jobs=-1)
cv_results['Stacking'] = {'rmse': cv_rmse_stack, 'r2': cv_r2_stack}
print(f"  {'Stacking':<20} CV RMSE={cv_rmse_stack.mean():.4f}±{cv_rmse_stack.std():.4f}  "
      f"R²={cv_r2_stack.mean():.4f}±{cv_r2_stack.std():.4f}")

# Bảng đầy đủ
train_preds = {
    'Ridge':         ridge_model.predict(X_train_scaled),
    'Random Forest': rf_model.predict(X_train),
    'XGBoost':       xgb_model.predict(X_train),
    'Stacking':      stack_model.predict(X_train),
}

full_results = []
for i, row in df_results.iterrows():
    name = row['Model']
    if name in cv_results:
        cv = cv_results[name]
        full_results.append({
            'Model': name,
            'Train_RMSE': np.sqrt(mean_squared_error(y_train, train_preds[name])),
            'Test_RMSE': row['RMSE'],
            'Test_MAE': row['MAE'],
            'Test_R2': row['R2'],
            'CV_RMSE_Mean': cv['rmse'].mean(),
            'CV_RMSE_Std': cv['rmse'].std(),
            'CV_R2_Mean': cv['r2'].mean(),
            'CV_R2_Std': cv['r2'].std(),
        })

df_full = pd.DataFrame(full_results).sort_values('Test_RMSE')
df_full.round(4).to_csv(f'{OUTPUT_DIR}/data/model_comparison_results.csv', index=False)
print(f"\nSaved model_comparison_results.csv")

# %% [markdown]
# ## 8. CHỌN MÔ HÌNH TỐT NHẤT & LƯU

# %%
best_row = df_full.iloc[0]
best_model_name = best_row['Model']
print(f"\n★ Best model: {best_model_name}")
print(f"  Test RMSE: {best_row['Test_RMSE']:.4f}")
print(f"  Test R²:   {best_row['Test_R2']:.4f}")
print(f"  Test MAE:  {best_row['Test_MAE']:.4f}")

model_lookup = {
    'Ridge': (ridge_model, True),
    'Random Forest': (rf_model, False),
    'XGBoost': (xgb_model, False),
    'Stacking': (stack_model, False),
}
best_model, needs_scaling = model_lookup[best_model_name]

model_data = {
    'model': best_model,
    'scaler': scaler,
    'feature_cols': FEATURE_COLS,
    'model_name': best_model_name,
    'needs_scaling': needs_scaling,
    'metrics': {
        'test_rmse': best_row['Test_RMSE'],
        'test_r2': best_row['Test_R2'],
        'test_mae': best_row['Test_MAE'],
    }
}
with open(f'{OUTPUT_DIR}/models/best_model.pkl', 'wb') as f:
    pickle.dump(model_data, f)
print(f"Saved best_model.pkl")

all_models_save = {
    'ridge': {'model': ridge_model, 'scaler': scaler, 'needs_scaling': True},
    'random_forest': {'model': rf_model, 'scaler': None, 'needs_scaling': False},
    'xgboost': {'model': xgb_model, 'scaler': None, 'needs_scaling': False},
    'stacking': {'model': stack_model, 'scaler': None, 'needs_scaling': False},
}
with open(f'{OUTPUT_DIR}/models/all_models.pkl', 'wb') as f:
    pickle.dump(all_models_save, f)
print(f"Saved all_models.pkl")

with open(f'{OUTPUT_DIR}/models/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
with open(f'{OUTPUT_DIR}/models/feature_cols.json', 'w') as f:
    json.dump(FEATURE_COLS, f, indent=2)

# %% [markdown]
# ## 9. BIỂU ĐỒ SO SÁNH

# %%
colors4 = ['#2196F3', '#4CAF50', '#FF9800', '#795548']
model_names_short = ['Ridge', 'Random Forest', 'XGBoost', 'Stacking']

# Chart 1: RMSE & R² comparison
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

bars = axes[0].barh(df_full['Model'][::-1], df_full['Test_RMSE'][::-1],
                     color=[colors4[i % len(colors4)] for i in range(len(df_full))], alpha=0.85, edgecolor='white')
axes[0].set_title('Test RMSE (thap hon = tot hon)', fontsize=13, fontweight='bold')
axes[0].set_xlabel('RMSE')
for bar, val in zip(bars, df_full['Test_RMSE'][::-1]):
    axes[0].text(val + 0.002, bar.get_y() + bar.get_height() / 2,
                 f'{val:.4f}', va='center', fontsize=10)

bars2 = axes[1].barh(df_full['Model'][::-1], df_full['Test_R2'][::-1],
                     color=[colors4[i % len(colors4)] for i in range(len(df_full))], alpha=0.85, edgecolor='white')
axes[1].set_title('Test R² (cao hon = tot hon)', fontsize=13, fontweight='bold')
axes[1].set_xlabel('R²')
for bar, val in zip(bars2, df_full['Test_R2'][::-1]):
    axes[1].text(val + 0.002, bar.get_y() + bar.get_height() / 2,
                 f'{val:.4f}', va='center', fontsize=10)

plt.suptitle('SO SANH 4 MO HINH (V4)', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/charts/01_v4_rmse_r2.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 01_v4_rmse_r2.png")

# %%
# Chart 2: CV Boxplot 4 models
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

cv_models_order = ['Ridge', 'Random Forest', 'XGBoost', 'Stacking']
cv_rmse_data = [cv_results[m]['rmse'] for m in cv_models_order if m in cv_results]
cv_r2_data = [cv_results[m]['r2'] for m in cv_models_order if m in cv_results]
labels_plot = [m for m in cv_models_order if m in cv_results]

bp1 = axes[0].boxplot(cv_rmse_data, labels=labels_plot, patch_artist=True, vert=True)
for patch, color in zip(bp1['boxes'], colors4):
    patch.set_facecolor(color); patch.set_alpha(0.7)
axes[0].set_title('CV RMSE Distribution (3x5 Fold)', fontsize=13, fontweight='bold')
axes[0].set_ylabel('RMSE')
axes[0].tick_params(axis='x', rotation=20)

bp2 = axes[1].boxplot(cv_r2_data, labels=labels_plot, patch_artist=True, vert=True)
for patch, color in zip(bp2['boxes'], colors4):
    patch.set_facecolor(color); patch.set_alpha(0.7)
axes[1].set_title('CV R² Distribution (3x5 Fold)', fontsize=13, fontweight='bold')
axes[1].set_ylabel('R²')
axes[1].tick_params(axis='x', rotation=20)

plt.suptitle('CROSS-VALIDATION STABILITY – SO SANH 4 MO HINH', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/charts/02_v4_cv_boxplot.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 02_v4_cv_boxplot.png")

# %%
# Chart 3: Actual vs Predicted (all 4 models)
top_models = df_full.head(4)
fig, axes = plt.subplots(1, 4, figsize=(22, 5))
for ax, (_, row), c in zip(axes, top_models.iterrows(), colors4):
    name = row['Model']
    y_p = preds[name][0]
    ax.scatter(y_test, y_p, alpha=0.45, s=25, c=c)
    mn, mx = min(y_test.min(), y_p.min()), max(y_test.max(), y_p.max())
    ax.plot([mn, mx], [mn, mx], 'r--', linewidth=1.5)
    ax.set_title(f'{name}', fontsize=11, fontweight='bold')
    ax.set_xlabel('Thuc te')
    ax.set_ylabel('Du doan')
    ax.text(0.05, 0.95, f'R²={row["Test_R2"]:.4f}\nRMSE={row["Test_RMSE"]:.4f}',
            transform=ax.transAxes, fontsize=9, va='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.suptitle('THUC TE vs DU DOAN – 4 MO HINH', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/charts/03_v4_actual_vs_predicted.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 03_v4_actual_vs_predicted.png")

# %%
# Chart 4: Feature Importance (RF + XGBoost)
fig, axes = plt.subplots(1, 2, figsize=(20, 12))

rf_imp = pd.Series(rf_model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=True)
rf_imp.tail(25).plot(kind='barh', ax=axes[0], color='#4CAF50', edgecolor='white')
axes[0].set_title('RANDOM FOREST – Top 25 Features', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Importance')

xgb_imp = pd.Series(xgb_model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=True)
xgb_imp.tail(25).plot(kind='barh', ax=axes[1], color='#FF9800', edgecolor='white')
axes[1].set_title('XGBOOST – Top 25 Features', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Importance')

plt.suptitle('FEATURE IMPORTANCE – Random Forest vs XGBoost', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/charts/04_v4_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 04_v4_feature_importance.png")

# %%
# Chart 5: Optuna optimization history (3 base models)
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
studies = [study_ridge, study_rf, study_xgb]
study_names = ['Ridge', 'Random Forest', 'XGBoost']
for ax, study, sname, c in zip(axes.flat, studies, study_names, colors4):
    values = [t.value for t in study.trials if t.value is not None]
    running_min = np.minimum.accumulate(values)
    ax.plot(values, alpha=0.4, color='gray', linewidth=0.8, label='Trial RMSE')
    ax.plot(running_min, color='#E53935', linewidth=2, label='Best RMSE')
    ax.set_title(sname, fontsize=11, fontweight='bold')
    ax.set_xlabel('Trial')
    ax.set_ylabel('CV RMSE')
    ax.legend(fontsize=8)
    ax.text(0.98, 0.95, f'Best={min(values):.4f}', transform=ax.transAxes,
            fontsize=9, ha='right', va='top',
            bbox=dict(boxstyle='round', facecolor='#FFF9C4', alpha=0.7))

plt.suptitle('OPTUNA OPTIMIZATION HISTORY – 3 BASE MODELS (Bayesian Search)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/charts/05_v4_optuna_history.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 05_v4_optuna_history.png")

# %%
# Chart 6: Error distribution comparison

all_preds_items = list(preds.items())
fig, axes = plt.subplots(1, 4, figsize=(20, 5))
for ax, (name, (y_p, _)), c in zip(axes.flat, all_preds_items, colors4):
    errs = y_test.values - y_p
    ax.hist(errs, bins=18, edgecolor='white', color=c, alpha=0.8)
    ax.axvline(0, color='red', linewidth=2, linestyle='--')
    ax.set_title(name, fontsize=10, fontweight='bold')
    ax.text(0.05, 0.95, f'μ={errs.mean():.3f}\nσ={errs.std():.3f}',
            transform=ax.transAxes, fontsize=9, va='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.suptitle('PHAN BO SAI SO – 4 MO HINH', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/charts/06_v4_error_distributions.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 06_v4_error_distributions.png")

# %%
# Chart 7: EDA – correlation với target (V4 features)
fig, ax = plt.subplots(figsize=(12, 14))
target_corr = df[FEATURE_COLS + [TARGET_COL]].corr()[TARGET_COL].drop(TARGET_COL).sort_values()
colors_c = ['#F44336' if v < 0 else '#4CAF50' for v in target_corr]
target_corr.plot(kind='barh', ax=ax, color=colors_c, edgecolor='white', alpha=0.85)
ax.axvline(0, color='black', linewidth=0.5)
ax.set_title('TUONG QUAN FEATURES VOI DGCK (V4)', fontsize=13, fontweight='bold')
ax.set_xlabel('Pearson r')
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/charts/07_v4_feature_correlation.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 07_v4_feature_correlation.png")

# %%
# Chart 8: Residual plots (all 4 models)
fig, axes = plt.subplots(1, 4, figsize=(22, 5))
for ax, (_, row), c in zip(axes, top_models.iterrows(), colors4):
    name = row['Model']
    y_p = preds[name][0]
    residuals = y_test.values - y_p
    ax.scatter(y_p, residuals, alpha=0.45, s=25, c=c)
    ax.axhline(0, color='red', linewidth=2, linestyle='--')
    ax.set_title(name, fontsize=11, fontweight='bold')
    ax.set_xlabel('Du doan')
    ax.set_ylabel('Residual')

plt.suptitle('RESIDUAL PLOTS – 4 MO HINH', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/charts/08_v4_residuals.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 08_v4_residuals.png")

# %%
# Chart 9: So sánh V3 vs V4
fig, ax = plt.subplots(figsize=(14, 6))

v3_rmse = [0.6884, 0.6934, 0.6979]
v3_r2 = [0.1636, 0.1514, 0.1404]
v3_models = ['Ridge (V3)', 'RF (V3)', 'XGB (V3)']

v4_top = df_full.head(5)
v4_models = list(v4_top['Model'])
v4_rmse = list(v4_top['Test_RMSE'])
v4_r2 = list(v4_top['Test_R2'])

x1 = np.arange(len(v3_models))
x2 = np.arange(len(v4_models))
ax2 = ax.twinx()

ax.bar(x1 - 0.2, v3_rmse, 0.35, label='V3 RMSE', color='#B0BEC5', edgecolor='white', alpha=0.8)
ax.bar(x1 + 0.2, v3_r2, 0.35, label='V3 R²', color='#78909C', edgecolor='white', alpha=0.8)

offset = len(v3_models) + 1
ax.bar(offset + x2 - 0.2, v4_rmse, 0.35, label='V4 RMSE', color='#1565C0', edgecolor='white', alpha=0.9)
ax2.bar(offset + x2 + 0.2, v4_r2, 0.35, label='V4 R²', color='#2E7D32', edgecolor='white', alpha=0.9)

all_labels = v3_models + [''] + v4_models
ax.set_xticks(list(x1) + [len(v3_models)] + [offset + i for i in x2])
ax.set_xticklabels(all_labels, rotation=30, ha='right', fontsize=9)
ax.set_ylabel('RMSE / R² (V3)')
ax2.set_ylabel('R² (V4)')
ax.set_title('SO SANH V3 vs V4 – RMSE & R²', fontsize=13, fontweight='bold')
ax.legend(loc='upper left')
ax2.legend(loc='upper right')
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/charts/09_v3_vs_v4_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 09_v3_vs_v4_comparison.png")

# %% [markdown]
# ## 10. TEST DỰ ĐOÁN & ZIP

# %%
print("=" * 60)
print("TEST DỰ ĐOÁN")
print("=" * 60)

def build_test_features(dgtx_1, dgtx_2, dgtx_3, dggk, tong_vang,
                        sv, class_avg_dggk=8.1, class_std_dggk=0.5,
                        class_avg_dgtx=8.5, class_std_dgtx=0.5):
    dgtx_avg = np.mean([dgtx_1, dgtx_2, dgtx_3])
    dgtx_std = np.std([dgtx_1, dgtx_2, dgtx_3])
    dgtx_min_v = min(dgtx_1, dgtx_2, dgtx_3)
    dgtx_max_v = max(dgtx_1, dgtx_2, dgtx_3)
    ty_le_vang = tong_vang / 50 if tong_vang else 0.0
    sv_dong_luc = np.mean([sv[0], sv[1], sv[8]])
    sv_ky_luat = np.mean([sv[4], sv[6], sv[7]])
    sv_nang_luc = np.mean([sv[5], sv[9], sv[3]])
    has_sv = 1

    feat_dict = {
        'dgtx_1': dgtx_1, 'dgtx_2': dgtx_2, 'dgtx_3': dgtx_3, 'dggk': dggk,
        'dgtx_avg': dgtx_avg, 'dgtx_std': dgtx_std, 'dgtx_min': dgtx_min_v,
        'dgtx_max': dgtx_max_v, 'dgtx_range': dgtx_max_v - dgtx_min_v, 'dgtx_trend': dgtx_3 - dgtx_1,
        'tong_vang': tong_vang, 'ty_le_vang': ty_le_vang, 'vang_nua_dau': 0, 'vang_nua_sau': 0,
        'xu_huong_vang': 0, 'vang_lien_tiep_max': 0,
        'dggk_x_absence': dggk * ty_le_vang, 'dgtx_avg_x_absence': dgtx_avg * ty_le_vang,
        'dggk_sq': dggk ** 2, 'dgtx_avg_sq': dgtx_avg ** 2,
        'dggk_x_dgtx_avg': dggk * dgtx_avg, 'dggk_x_dgtx_max': dggk * dgtx_max_v,
        'progression': dggk - dgtx_avg,
        'weighted_score': 0.4 * dggk + 0.3 * dgtx_3 + 0.2 * dgtx_2 + 0.1 * dgtx_1,
        'rank_dggk_in_class': 0.5, 'rank_dgtx_avg_in_class': 0.5,
        'zscore_dggk': (dggk - class_avg_dggk) / (class_std_dggk + 1e-6),
        'zscore_dgtx_avg': (dgtx_avg - class_avg_dgtx) / (class_std_dgtx + 1e-6),
        'sv_yeu_thich': sv[0], 'sv_co_gang': sv[1], 'sv_thoi_gian_tu_hoc': sv[2],
        'sv_lam_bai_tap': sv[3], 'sv_tap_trung': sv[4], 'sv_hieu_bai': sv[5],
        'sv_on_bai': sv[6], 'sv_dien_thoai': sv[7], 'sv_muc_tieu': sv[8], 'sv_thuc_hanh': sv[9],
        'sv_dong_luc': sv_dong_luc, 'sv_ky_luat': sv_ky_luat, 'sv_nang_luc': sv_nang_luc,
        'sv_dong_luc_real': sv_dong_luc * has_sv, 'sv_ky_luat_real': sv_ky_luat * has_sv,
        'sv_nang_luc_real': sv_nang_luc * has_sv,
        'has_survey': has_sv,
        'dong_luc_x_dgtx': sv_dong_luc * dgtx_avg, 'ky_luat_x_vang': sv_ky_luat * ty_le_vang,
    }
    return np.array([[feat_dict[c] for c in FEATURE_COLS]])

cases = [
    (9, 8, 9, 8.5, 1, [5, 5, 3, 4, 5, 5, 3, 4, 5, 4], "HS gioi, yeu thich, it vang"),
    (6, 5, 6, 5.0, 8, [2, 2, 1, 2, 2, 2, 1, 2, 3, 2], "HS TB, it dong luc, vang nhieu"),
    (10, 10, 10, 9.5, 0, [5, 5, 5, 5, 5, 5, 5, 5, 5, 5], "HS xuat sac"),
]

for d1, d2, d3, dg, tv, sv, desc in cases:
    f = build_test_features(d1, d2, d3, dg, tv, sv)
    f_sc = scaler.transform(f)
    pred_val = float(np.clip(best_model.predict(f_sc if needs_scaling else f)[0], 0, 10))
    print(f"  {desc}: → {pred_val:.2f}")

# %%
# ZIP
df.to_csv(f'{OUTPUT_DIR}/data/processed_dataset.csv', index=False)
zip_path = f'{OUTPUT_DIR}/predict_it_score_v4_results.zip'
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
    for folder in ['charts', 'models', 'data']:
        fp = f'{OUTPUT_DIR}/{folder}'
        if os.path.exists(fp):
            for f_ in sorted(os.listdir(fp)):
                zf.write(os.path.join(fp, f_), f'{folder}/{f_}')
print(f"ZIP: {zip_path} ({os.path.getsize(zip_path)/1024/1024:.2f} MB)")

# %% [markdown]
# ## 11. TÓM TẮT

# %%
print("\n" + "=" * 70)
print("           TÓM TẮT KẾT QUẢ (V4 – IMPROVED)")
print("=" * 70)
print(f"""
Features: {len(FEATURE_COLS)}  (V3 có 33, V4 thêm poly/rank/zscore/has_survey)
Samples:  {len(df)}  | Has survey: {df['has_survey'].sum()} ({df['has_survey'].mean()*100:.0f}%)
Models:   Ridge, Random Forest, XGBoost, Stacking (3 base → Ridge meta)
Tuning:   Optuna Bayesian ({N_TRIALS} trials/model)
CV:       RepeatedKFold 3×5 (15 folds)

Kết quả Test Set:""")

print(f"  {'Model':<20} {'RMSE':>8} {'MAE':>8} {'R²':>8}")
print("  " + "-" * 50)
for _, row in df_full.iterrows():
    star = " ★" if row['Model'] == best_model_name else ""
    print(f"  {row['Model']:<20} {row['Test_RMSE']:>8.4f} {row['Test_MAE']:>8.4f} {row['Test_R2']:>8.4f}{star}")

print(f"""
★ Best: {best_model_name}
  RMSE={best_row['Test_RMSE']:.4f} | MAE={best_row['Test_MAE']:.4f} | R²={best_row['Test_R2']:.4f}

Cải tiến chính so V3:
  + has_survey flag (phân biệt real vs imputed survey data)
  + Polynomial features: dggk², dgtx_avg², dggk×dgtx_avg
  + Rank & z-score trong lớp
  + 4 models: Ridge, Random Forest, XGBoost, Stacking
  + Stacking Ensemble (Ridge + RF + XGB → Ridge meta-learner)
  + Optuna Bayesian search ({N_TRIALS} trials/model)
  + RepeatedKFold 3×5
""")
print("HOÀN THÀNH V4! ✓")
