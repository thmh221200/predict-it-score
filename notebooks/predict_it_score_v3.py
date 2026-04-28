# %% [markdown]
# # Dự đoán Điểm Học Kì II Môn Tin Học Lớp 10 (V3)
# ## (Predicting IT Final Exam Score for Grade 10 Students)
#
# **Pipeline:** Data → Feature Engineering → Train 3 Models → Evaluate → Compare → Best Model
#
# **Nguồn dữ liệu:**
# 1. **Điểm danh** (18 file) – Trích xuất thông tin vắng mặt, xu hướng vắng
# 2. **Điểm HK1** (17 file) – Điểm ĐGTX × 3, ĐGGK, ĐGCK
# 3. **Khảo sát học sinh** (student_responses.xlsx) – Thái độ, động lực, thói quen học tập
#
# **Mô hình sử dụng:**
# 1. **Ridge Regression** – Hồi quy tuyến tính có regularization
# 2. **Random Forest** – Ensemble learning dựa trên cây quyết định
# 3. **XGBoost** – Gradient Boosting nâng cao
#
# **Mục tiêu (Target):** Điểm đánh giá cuối kỳ (ĐGCK) – đại diện cho điểm HK2

# %% [markdown]
# ## 1. CÀI ĐẶT THƯ VIỆN & THIẾT LẬP MÔI TRƯỜNG

# %%
import matplotlib
matplotlib.use('Agg')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import re
import warnings
import pickle
import json
import zipfile
from pathlib import Path
from datetime import datetime

from sklearn.model_selection import (
    cross_val_score, KFold, train_test_split, GridSearchCV
)
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score
)
import xgboost as xgb
import openpyxl

warnings.filterwarnings('ignore')

matplotlib.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 12
plt.rcParams['figure.dpi'] = 150
sns.set_style('whitegrid')
sns.set_palette('Set2')

# Đường dẫn – tương thích cả local và Kaggle
if os.path.exists('/kaggle/input'):
    DATA_DIR = '/kaggle/input/predict-it-score/datasets'
    OUTPUT_DIR = '/kaggle/working/outputs'
else:
    DATA_DIR = 'datasets'
    OUTPUT_DIR = 'outputs'

os.makedirs(f'{OUTPUT_DIR}/charts', exist_ok=True)
os.makedirs(f'{OUTPUT_DIR}/models', exist_ok=True)
os.makedirs(f'{OUTPUT_DIR}/data', exist_ok=True)

print(f"Data directory: {DATA_DIR}")
print(f"Output directory: {OUTPUT_DIR}")
print("Setup complete!")

# %% [markdown]
# ## 2. ĐỌC DỮ LIỆU (Data Loading)

# %%
def extract_class_number(filename):
    """Trích xuất số lớp từ tên file (vd: '10a1' -> 1)"""
    match = re.search(r'10[aA](\d+)', filename)
    return int(match.group(1)) if match else None


def load_attendance_data(filepath):
    """Đọc file điểm danh và trích xuất thông tin vắng mặt."""
    wb = openpyxl.load_workbook(filepath)
    ws = wb.active

    # Tìm cột TIẾT trong row 4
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

    # Đọc ngày dạy từ row 6
    dates = []
    for c in range(attendance_start, attendance_end + 1):
        dates.append(ws.cell(6, c).value)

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

        total_absent = 0
        hk1_absent = 0
        hk2_absent = 0
        first_half_absent = 0
        second_half_absent = 0
        mid_point = total_sessions // 2
        max_consecutive = 0
        current_consecutive = 0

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
                if i < len(dates) and dates[i] is not None:
                    try:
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
            'vang_hk1': hk1_absent,
            'vang_hk2': hk2_absent,
        })

    wb.close()
    return students


def load_score_data(filepath):
    """Đọc file điểm HK1 và trích xuất ĐGTX, ĐGGK, ĐGCK."""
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
    """
    Đọc file khảo sát học sinh và mã hóa Likert scale thành số.
    Trả về DataFrame với các cột survey đã mã hóa.
    """
    df_survey = pd.read_excel(filepath)

    # Chuẩn hóa tên cột (bỏ khoảng trắng thừa)
    df_survey.columns = [c.strip() for c in df_survey.columns]

    # Mapping tên cột gốc → tên ngắn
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

    df_survey = df_survey.rename(columns=col_rename)

    # Hàm trích xuất số đầu chuỗi Likert (vd: "5 – Rất thích" → 5)
    def extract_likert(val):
        if pd.isna(val):
            return np.nan
        match = re.match(r'^(\d+)', str(val).strip())
        return int(match.group(1)) if match else np.nan

    survey_cols = [c for c in col_rename.values() if c.startswith('sv_')]
    for col in survey_cols:
        if col in df_survey.columns:
            df_survey[col] = df_survey[col].apply(extract_likert)

    # Đảo ngược cột "cố gắng" (1=rất cố gắng → nên thành 5 để thống nhất hướng)
    if 'sv_co_gang' in df_survey.columns:
        df_survey['sv_co_gang'] = df_survey['sv_co_gang'].map({1: 5, 2: 4, 3: 3, 4: 2})

    # Chuẩn hóa tên lớp survey (a14 → 14)
    def parse_class(val):
        if pd.isna(val):
            return None
        match = re.search(r'[aA]?(\d+)', str(val).strip())
        return int(match.group(1)) if match else None

    df_survey['lop'] = df_survey['lop_survey'].apply(parse_class)

    # Chỉ giữ cột cần thiết
    keep_cols = ['ho_ten', 'lop'] + survey_cols
    df_survey = df_survey[[c for c in keep_cols if c in df_survey.columns]]

    return df_survey


# %%
# Load attendance
print("=" * 60)
print("LOADING ATTENDANCE DATA (ĐIỂM DANH)")
print("=" * 60)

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
    print(f"  ✓ Lớp 10A{class_num}: {len(students)} HS")

df_attendance = pd.DataFrame(all_attendance)
print(f"\nTổng: {len(df_attendance)} HS từ {df_attendance['lop'].nunique()} lớp")

# %%
# Load scores
print("\n" + "=" * 60)
print("LOADING SCORE DATA (ĐIỂM HK1)")
print("=" * 60)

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
    print(f"  ✓ Lớp 10A{class_num}: {len(students)} HS")

df_scores = pd.DataFrame(all_scores)
print(f"\nTổng: {len(df_scores)} HS từ {df_scores['lop'].nunique()} lớp")

# %%
# Load survey
print("\n" + "=" * 60)
print("LOADING SURVEY DATA (KHẢO SÁT HỌC SINH)")
print("=" * 60)

survey_path = os.path.join(DATA_DIR, 'student_responses.xlsx')
df_survey = load_survey_data(survey_path)
survey_cols = [c for c in df_survey.columns if c.startswith('sv_')]

print(f"Tổng: {len(df_survey)} phản hồi từ {df_survey['lop'].nunique()} lớp")
print(f"Các cột khảo sát ({len(survey_cols)}):")
for c in survey_cols:
    print(f"  - {c}: range [{df_survey[c].min():.0f} - {df_survey[c].max():.0f}], "
          f"mean={df_survey[c].mean():.2f}, nulls={df_survey[c].isnull().sum()}")

# %% [markdown]
# ## 3. GHÉP DỮ LIỆU & TIỀN XỬ LÝ (Data Merging)

# %%
def normalize_name(name):
    """Chuẩn hóa tên: lowercase, bỏ khoảng trắng thừa, bỏ dấu."""
    if pd.isna(name):
        return ''
    return ' '.join(str(name).lower().strip().split())

# Chuẩn hóa tên cho tất cả bảng
for df_tmp in [df_attendance, df_scores, df_survey]:
    df_tmp['name_key'] = df_tmp['ho_ten'].apply(normalize_name)

# Tạo merge_key = name_key + lớp
df_attendance['merge_key'] = df_attendance['name_key'] + '_' + df_attendance['lop'].astype(str)
df_scores['merge_key'] = df_scores['name_key'] + '_' + df_scores['lop'].astype(str)
df_survey['merge_key'] = df_survey['name_key'] + '_' + df_survey['lop'].astype(str)

# Bước 1: Ghép attendance + scores (inner join)
df = pd.merge(
    df_attendance,
    df_scores.drop(columns=['ho_ten', 'lop', 'name_key']),
    on='merge_key',
    how='inner'
)
print(f"Sau ghép Điểm danh + Điểm: {len(df)} HS")

# Bước 2: Ghép thêm survey (left join – giữ tất cả HS đã ghép)
# Xử lý duplicate survey: nếu 1 HS trả lời nhiều lần, lấy lần cuối
df_survey_dedup = df_survey.sort_values('merge_key').drop_duplicates(
    subset='merge_key', keep='last'
)
print(f"Survey sau dedup: {len(df_survey_dedup)} (từ {len(df_survey)} bản gốc)")

df = pd.merge(
    df,
    df_survey_dedup[['merge_key'] + survey_cols],
    on='merge_key',
    how='left'
)

n_with_survey = df[survey_cols[0]].notna().sum()
print(f"Sau ghép Survey: {len(df)} HS (có khảo sát: {n_with_survey}, "
      f"không có: {len(df) - n_with_survey})")

# %%
print("\n" + "=" * 60)
print("DỮ LIỆU SAU GHÉP")
print("=" * 60)
print(f"Shape: {df.shape}")
print(f"\nMissing values (cột quan trọng):")
important_cols = ['dgtx_1', 'dgtx_2', 'dgtx_3', 'dggk', 'dgck',
                  'tong_vang'] + survey_cols
for c in important_cols:
    n_miss = df[c].isnull().sum()
    if n_miss > 0:
        print(f"  {c}: {n_miss} ({n_miss/len(df)*100:.1f}%)")

print(f"\nThống kê mô tả:")
desc_cols = ['tong_vang', 'ty_le_vang', 'dgtx_1', 'dgtx_2', 'dgtx_3',
             'dggk', 'dgck'] + survey_cols
print(df[desc_cols].describe().round(2).to_string())

# %% [markdown]
# ## 4. FEATURE ENGINEERING (Trích xuất đặc trưng)

# %%
# Loại bỏ mẫu không có target
df = df.dropna(subset=['dgck'])
print(f"Số mẫu sau loại NaN target: {len(df)}")

# ---- ĐIỀN MISSING VALUES ----
# Features điểm: điền median
for col in ['dgtx_1', 'dgtx_2', 'dgtx_3', 'dggk']:
    if df[col].isnull().any():
        df[col] = df[col].fillna(df[col].median())

# Features điểm danh: điền 0 (không vắng)
for col in ['tong_vang', 'ty_le_vang', 'vang_nua_dau', 'vang_nua_sau',
            'xu_huong_vang', 'vang_lien_tiep_max']:
    if df[col].isnull().any():
        df[col] = df[col].fillna(0)

# Features khảo sát: điền median (các HS không tham gia khảo sát)
for col in survey_cols:
    if df[col].isnull().any():
        df[col] = df[col].fillna(df[col].median())

# ---- TRÍCH XUẤT ĐẶC TRƯNG TỪ ĐIỂM SỐ ----
df['dgtx_avg'] = df[['dgtx_1', 'dgtx_2', 'dgtx_3']].mean(axis=1)
df['dgtx_std'] = df[['dgtx_1', 'dgtx_2', 'dgtx_3']].std(axis=1).fillna(0)
df['dgtx_min'] = df[['dgtx_1', 'dgtx_2', 'dgtx_3']].min(axis=1)
df['dgtx_max'] = df[['dgtx_1', 'dgtx_2', 'dgtx_3']].max(axis=1)
df['dgtx_range'] = df['dgtx_max'] - df['dgtx_min']
df['dgtx_trend'] = df['dgtx_3'] - df['dgtx_1']

# ---- TƯƠNG TÁC ĐIỂM - VẮNG ----
df['dggk_x_absence'] = df['dggk'] * df['ty_le_vang']
df['dgtx_avg_x_absence'] = df['dgtx_avg'] * df['ty_le_vang']

# ---- ĐẶC TRƯNG TỔNG HỢP TỪ KHẢO SÁT ----
# Điểm động lực = trung bình (yêu thích + cố gắng + mục tiêu)
motivation_cols = ['sv_yeu_thich', 'sv_co_gang', 'sv_muc_tieu']
available_motivation = [c for c in motivation_cols if c in df.columns]
if available_motivation:
    df['sv_dong_luc'] = df[available_motivation].mean(axis=1)

# Điểm kỷ luật = trung bình (tập trung + ôn bài + điện thoại)
discipline_cols = ['sv_tap_trung', 'sv_on_bai', 'sv_dien_thoai']
available_discipline = [c for c in discipline_cols if c in df.columns]
if available_discipline:
    df['sv_ky_luat'] = df[available_discipline].mean(axis=1)

# Điểm năng lực = trung bình (hiểu bài + thực hành + làm bài tập)
ability_cols = ['sv_hieu_bai', 'sv_thuc_hanh', 'sv_lam_bai_tap']
available_ability = [c for c in ability_cols if c in df.columns]
if available_ability:
    df['sv_nang_luc'] = df[available_ability].mean(axis=1)

# Tương tác: động lực × điểm trung bình
if 'sv_dong_luc' in df.columns:
    df['dong_luc_x_dgtx'] = df['sv_dong_luc'] * df['dgtx_avg']

# Tương tác: kỷ luật × vắng
if 'sv_ky_luat' in df.columns:
    df['ky_luat_x_vang'] = df['sv_ky_luat'] * df['ty_le_vang']

print(f"Số mẫu sau feature engineering: {len(df)}")

# %%
# Định nghĩa features cuối cùng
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
    # Khảo sát gốc (10)
    'sv_yeu_thich', 'sv_co_gang', 'sv_thoi_gian_tu_hoc', 'sv_lam_bai_tap',
    'sv_tap_trung', 'sv_hieu_bai', 'sv_on_bai', 'sv_dien_thoai',
    'sv_muc_tieu', 'sv_thuc_hanh',
    # Tổng hợp khảo sát (3)
    'sv_dong_luc', 'sv_ky_luat', 'sv_nang_luc',
    # Tương tác khảo sát (2)
    'dong_luc_x_dgtx', 'ky_luat_x_vang',
]

# Chỉ giữ cột thực sự tồn tại
FEATURE_COLS = [c for c in FEATURE_COLS if c in df.columns]

TARGET_COL = 'dgck'

X = df[FEATURE_COLS].copy()
y = df[TARGET_COL].copy()

print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")
print(f"\nDanh sách {len(FEATURE_COLS)} đặc trưng:")
for i, col in enumerate(FEATURE_COLS, 1):
    print(f"  {i:2d}. {col}")
print(f"\nTarget: {TARGET_COL}")
print(f"\nPhân bố target:")
print(y.describe().round(2))

# %% [markdown]
# ## 5. PHÂN TÍCH DỮ LIỆU KHÁM PHÁ (EDA)

# %%
# Chart 1: Phân bố điểm và điểm danh
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('PHAN BO DIEM SO VA DIEM DANH', fontsize=16, fontweight='bold')

axes[0, 0].hist(y, bins=20, color='#2196F3', edgecolor='white', alpha=0.8)
axes[0, 0].set_title('Phan bo Diem Cuoi Ky (DGCK)')
axes[0, 0].set_xlabel('Diem')
axes[0, 0].set_ylabel('So luong')
axes[0, 0].axvline(y.mean(), color='red', linestyle='--', label=f'Mean={y.mean():.2f}')
axes[0, 0].legend()

axes[0, 1].hist(df['dggk'], bins=20, color='#4CAF50', edgecolor='white', alpha=0.8)
axes[0, 1].set_title('Phan bo Diem Giua Ky (DGGK)')
axes[0, 1].set_xlabel('Diem')

axes[0, 2].hist(df['dgtx_avg'], bins=20, color='#FF9800', edgecolor='white', alpha=0.8)
axes[0, 2].set_title('Phan bo DGTX Trung binh')
axes[0, 2].set_xlabel('Diem')

axes[1, 0].hist(df['tong_vang'], bins=20, color='#F44336', edgecolor='white', alpha=0.8)
axes[1, 0].set_title('Phan bo So buoi vang')
axes[1, 0].set_xlabel('So buoi')

axes[1, 1].scatter(df['dggk'], y, alpha=0.4, c='#9C27B0', s=20)
axes[1, 1].set_title('DGGK vs DGCK')
axes[1, 1].set_xlabel('Diem Giua Ky')
axes[1, 1].set_ylabel('Diem Cuoi Ky')

axes[1, 2].scatter(df['tong_vang'], y, alpha=0.4, c='#E91E63', s=20)
axes[1, 2].set_title('So buoi vang vs DGCK')
axes[1, 2].set_xlabel('So buoi vang')
axes[1, 2].set_ylabel('Diem Cuoi Ky')

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/charts/01_eda_distributions.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 01_eda_distributions.png")

# %%
# Chart 2: Phân bố khảo sát
fig, axes = plt.subplots(2, 5, figsize=(22, 8))
fig.suptitle('PHAN BO CAC CHI SO KHAO SAT HOC SINH', fontsize=16, fontweight='bold')

survey_labels = {
    'sv_yeu_thich': 'Yeu thich mon hoc',
    'sv_co_gang': 'Co gang',
    'sv_thoi_gian_tu_hoc': 'Thoi gian tu hoc',
    'sv_lam_bai_tap': 'Lam bai tap',
    'sv_tap_trung': 'Tap trung',
    'sv_hieu_bai': 'Hieu bai',
    'sv_on_bai': 'On bai',
    'sv_dien_thoai': 'Ít dung DT',
    'sv_muc_tieu': 'Muc tieu HK2',
    'sv_thuc_hanh': 'Tu thuc hanh',
}

for ax, (col, label) in zip(axes.flat, survey_labels.items()):
    if col in df.columns:
        counts = df[col].value_counts().sort_index()
        ax.bar(counts.index, counts.values, color='#3F51B5', alpha=0.8, edgecolor='white')
        ax.set_title(label, fontsize=10)
        ax.set_xlabel('')
        ax.set_xticks(range(1, 6))

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/charts/02_survey_distributions.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 02_survey_distributions.png")

# %%
# Chart 3: Ma trận tương quan
fig, ax = plt.subplots(figsize=(16, 12))
corr_cols = ['dgtx_1', 'dgtx_2', 'dgtx_3', 'dgtx_avg', 'dggk', 'dgck',
             'tong_vang', 'ty_le_vang']
corr_cols += [c for c in survey_cols if c in df.columns]
corr_matrix = df[corr_cols].corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
            center=0, square=True, linewidths=0.5, ax=ax, vmin=-1, vmax=1,
            annot_kws={'size': 7})
ax.set_title('MA TRAN TUONG QUAN (Correlation Matrix)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/charts/03_correlation_matrix.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 03_correlation_matrix.png")

# %%
# Chart 4: Tương quan từng feature với target
fig, ax = plt.subplots(figsize=(12, 10))
target_corr = df[FEATURE_COLS + [TARGET_COL]].corr()[TARGET_COL].drop(TARGET_COL)
target_corr_sorted = target_corr.sort_values()
colors_corr = ['#F44336' if v < 0 else '#4CAF50' for v in target_corr_sorted]
target_corr_sorted.plot(kind='barh', ax=ax, color=colors_corr, edgecolor='white')
ax.set_title('TUONG QUAN TUNG FEATURE VOI DGCK (Target)', fontsize=14, fontweight='bold')
ax.set_xlabel('Pearson Correlation')
ax.axvline(x=0, color='black', linewidth=0.5)
for i, (val, name) in enumerate(zip(target_corr_sorted.values, target_corr_sorted.index)):
    ax.text(val + 0.01 if val >= 0 else val - 0.01, i,
            f'{val:.3f}', va='center', ha='left' if val >= 0 else 'right', fontsize=8)
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/charts/04_feature_target_correlation.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 04_feature_target_correlation.png")

# %%
# Chart 5: Điểm trung bình theo lớp
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

class_stats = df.groupby('lop').agg({
    'dgck': 'mean', 'dggk': 'mean', 'dgtx_avg': 'mean', 'tong_vang': 'mean'
}).round(2)

class_stats[['dgck', 'dggk', 'dgtx_avg']].plot(kind='bar', ax=axes[0], width=0.8)
axes[0].set_title('Diem trung binh theo lop', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Lop')
axes[0].set_ylabel('Diem')
axes[0].set_xticklabels([f'10A{int(x)}' for x in class_stats.index], rotation=45)
axes[0].legend(['DGCK', 'DGGK', 'DGTX TB'])

axes[1].bar(class_stats.index, class_stats['tong_vang'], color='#F44336', alpha=0.8)
axes[1].set_title('So buoi vang TB theo lop', fontsize=13, fontweight='bold')
axes[1].set_xlabel('Lop')
axes[1].set_ylabel('So buoi vang')
axes[1].set_xticks(class_stats.index)
axes[1].set_xticklabels([f'10A{int(x)}' for x in class_stats.index], rotation=45)

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/charts/05_class_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 05_class_comparison.png")

# %% [markdown]
# ## 6. CHIA DỮ LIỆU (Train-Test Split)

# %%
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Training set: {X_train.shape[0]} mẫu")
print(f"Test set:     {X_test.shape[0]} mẫu")
print(f"\nTarget distribution:")
print(f"  Train - Mean: {y_train.mean():.2f}, Std: {y_train.std():.2f}")
print(f"  Test  - Mean: {y_test.mean():.2f}, Std: {y_test.std():.2f}")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# %% [markdown]
# ## 7. HUẤN LUYỆN MÔ HÌNH (Model Training)
# ### 7.1 Ridge Regression

# %%
print("=" * 60)
print("TRAINING MODEL 1: RIDGE REGRESSION")
print("=" * 60)

ridge_params = {'alpha': [0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]}
ridge_cv = GridSearchCV(
    Ridge(), ridge_params, cv=5,
    scoring='neg_mean_squared_error', return_train_score=True
)
ridge_cv.fit(X_train_scaled, y_train)

ridge_model = ridge_cv.best_estimator_
print(f"Best alpha: {ridge_cv.best_params_['alpha']}")
print(f"Best CV RMSE: {np.sqrt(-ridge_cv.best_score_):.4f}")

y_pred_ridge_train = ridge_model.predict(X_train_scaled)
y_pred_ridge_test = ridge_model.predict(X_test_scaled)

print(f"\nTrain RMSE: {np.sqrt(mean_squared_error(y_train, y_pred_ridge_train)):.4f}")
print(f"Test RMSE:  {np.sqrt(mean_squared_error(y_test, y_pred_ridge_test)):.4f}")
print(f"Test MAE:   {mean_absolute_error(y_test, y_pred_ridge_test):.4f}")
print(f"Test R²:    {r2_score(y_test, y_pred_ridge_test):.4f}")

# %% [markdown]
# ### 7.2 Random Forest

# %%
print("=" * 60)
print("TRAINING MODEL 2: RANDOM FOREST")
print("=" * 60)

rf_params = {
    'n_estimators': [100, 200],
    'max_depth': [5, 10, None],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2],
}

rf_cv = GridSearchCV(
    RandomForestRegressor(random_state=42), rf_params,
    cv=5, scoring='neg_mean_squared_error', n_jobs=-1, return_train_score=True
)
rf_cv.fit(X_train, y_train)

rf_model = rf_cv.best_estimator_
print(f"Best params: {rf_cv.best_params_}")
print(f"Best CV RMSE: {np.sqrt(-rf_cv.best_score_):.4f}")

y_pred_rf_train = rf_model.predict(X_train)
y_pred_rf_test = rf_model.predict(X_test)

print(f"\nTrain RMSE: {np.sqrt(mean_squared_error(y_train, y_pred_rf_train)):.4f}")
print(f"Test RMSE:  {np.sqrt(mean_squared_error(y_test, y_pred_rf_test)):.4f}")
print(f"Test MAE:   {mean_absolute_error(y_test, y_pred_rf_test):.4f}")
print(f"Test R²:    {r2_score(y_test, y_pred_rf_test):.4f}")

# %% [markdown]
# ### 7.3 XGBoost

# %%
print("=" * 60)
print("TRAINING MODEL 3: XGBOOST")
print("=" * 60)

xgb_params = {
    'n_estimators': [100, 200],
    'max_depth': [3, 5, 7],
    'learning_rate': [0.05, 0.1],
    'subsample': [0.8, 1.0],
}

xgb_cv = GridSearchCV(
    xgb.XGBRegressor(random_state=42, verbosity=0), xgb_params,
    cv=5, scoring='neg_mean_squared_error', n_jobs=-1, return_train_score=True
)
xgb_cv.fit(X_train, y_train)

xgb_model = xgb_cv.best_estimator_
print(f"Best params: {xgb_cv.best_params_}")
print(f"Best CV RMSE: {np.sqrt(-xgb_cv.best_score_):.4f}")

y_pred_xgb_train = xgb_model.predict(X_train)
y_pred_xgb_test = xgb_model.predict(X_test)

print(f"\nTrain RMSE: {np.sqrt(mean_squared_error(y_train, y_pred_xgb_train)):.4f}")
print(f"Test RMSE:  {np.sqrt(mean_squared_error(y_test, y_pred_xgb_test)):.4f}")
print(f"Test MAE:   {mean_absolute_error(y_test, y_pred_xgb_test):.4f}")
print(f"Test R²:    {r2_score(y_test, y_pred_xgb_test):.4f}")

# %% [markdown]
# ## 8. ĐÁNH GIÁ & SO SÁNH MÔ HÌNH (Evaluation)

# %%
print("=" * 60)
print("CROSS-VALIDATION (5-Fold)")
print("=" * 60)

kfold = KFold(n_splits=5, shuffle=True, random_state=42)

cv_ridge_rmse = np.sqrt(-cross_val_score(
    ridge_model, X_train_scaled, y_train, cv=kfold, scoring='neg_mean_squared_error'))
cv_ridge_r2 = cross_val_score(
    ridge_model, X_train_scaled, y_train, cv=kfold, scoring='r2')

cv_rf_rmse = np.sqrt(-cross_val_score(
    rf_model, X_train, y_train, cv=kfold, scoring='neg_mean_squared_error'))
cv_rf_r2 = cross_val_score(
    rf_model, X_train, y_train, cv=kfold, scoring='r2')

cv_xgb_rmse = np.sqrt(-cross_val_score(
    xgb_model, X_train, y_train, cv=kfold, scoring='neg_mean_squared_error'))
cv_xgb_r2 = cross_val_score(
    xgb_model, X_train, y_train, cv=kfold, scoring='r2')

print(f"{'Model':<20} {'CV RMSE':>12} {'CV R²':>12}")
print("-" * 48)
print(f"{'Ridge':<20} {cv_ridge_rmse.mean():.4f}±{cv_ridge_rmse.std():.4f} {cv_ridge_r2.mean():.4f}±{cv_ridge_r2.std():.4f}")
print(f"{'Random Forest':<20} {cv_rf_rmse.mean():.4f}±{cv_rf_rmse.std():.4f} {cv_rf_r2.mean():.4f}±{cv_rf_r2.std():.4f}")
print(f"{'XGBoost':<20} {cv_xgb_rmse.mean():.4f}±{cv_xgb_rmse.std():.4f} {cv_xgb_r2.mean():.4f}±{cv_xgb_r2.std():.4f}")

# %%
# Bảng tổng hợp
results = {
    'Model': ['Ridge Regression', 'Random Forest', 'XGBoost'],
    'Train_RMSE': [
        np.sqrt(mean_squared_error(y_train, y_pred_ridge_train)),
        np.sqrt(mean_squared_error(y_train, y_pred_rf_train)),
        np.sqrt(mean_squared_error(y_train, y_pred_xgb_train)),
    ],
    'Test_RMSE': [
        np.sqrt(mean_squared_error(y_test, y_pred_ridge_test)),
        np.sqrt(mean_squared_error(y_test, y_pred_rf_test)),
        np.sqrt(mean_squared_error(y_test, y_pred_xgb_test)),
    ],
    'Test_MAE': [
        mean_absolute_error(y_test, y_pred_ridge_test),
        mean_absolute_error(y_test, y_pred_rf_test),
        mean_absolute_error(y_test, y_pred_xgb_test),
    ],
    'Test_R2': [
        r2_score(y_test, y_pred_ridge_test),
        r2_score(y_test, y_pred_rf_test),
        r2_score(y_test, y_pred_xgb_test),
    ],
    'CV_RMSE_Mean': [cv_ridge_rmse.mean(), cv_rf_rmse.mean(), cv_xgb_rmse.mean()],
    'CV_RMSE_Std': [cv_ridge_rmse.std(), cv_rf_rmse.std(), cv_xgb_rmse.std()],
    'CV_R2_Mean': [cv_ridge_r2.mean(), cv_rf_r2.mean(), cv_xgb_r2.mean()],
    'CV_R2_Std': [cv_ridge_r2.std(), cv_rf_r2.std(), cv_xgb_r2.std()],
}

df_results = pd.DataFrame(results)
print("\n" + "=" * 80)
print("BẢNG TỔNG HỢP KẾT QUẢ")
print("=" * 80)
print(df_results.round(4).to_string(index=False))

df_results.round(4).to_csv(f'{OUTPUT_DIR}/data/model_comparison_results.csv', index=False)
print(f"\nSaved: model_comparison_results.csv")

# %% [markdown]
# ## 9. BIỂU ĐỒ SO SÁNH (Comparison Charts)

# %%
# Chart 6: So sánh RMSE & R²
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

models = ['Ridge', 'Random Forest', 'XGBoost']
colors = ['#2196F3', '#4CAF50', '#FF9800']

x = np.arange(len(models))
width = 0.35
bars1 = axes[0].bar(x - width/2, df_results['Train_RMSE'], width,
                     label='Train RMSE', color=colors, alpha=0.6, edgecolor='white')
bars2 = axes[0].bar(x + width/2, df_results['Test_RMSE'], width,
                     label='Test RMSE', color=colors, alpha=1.0, edgecolor='white')
axes[0].set_title('SO SANH RMSE GIUA 3 MO HINH', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Mo hinh')
axes[0].set_ylabel('RMSE')
axes[0].set_xticks(x)
axes[0].set_xticklabels(models)
axes[0].legend()
for bar in bars1:
    axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                 f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=9)
for bar in bars2:
    axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                 f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=9)

bars_r2 = axes[1].bar(x, df_results['Test_R2'], width=0.5,
                       color=colors, edgecolor='white', alpha=0.9)
axes[1].set_title('SO SANH R² TREN TAP TEST', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Mo hinh')
axes[1].set_ylabel('R² Score')
axes[1].set_xticks(x)
axes[1].set_xticklabels(models)
axes[1].set_ylim(0, max(df_results['Test_R2'].max() * 1.5, 0.3))
for bar in bars_r2:
    axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
                 f'{bar.get_height():.4f}', ha='center', va='bottom', fontsize=11)

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/charts/06_rmse_r2_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 06_rmse_r2_comparison.png")

# %%
# Chart 7: CV Box Plot
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

cv_rmse_data = [cv_ridge_rmse, cv_rf_rmse, cv_xgb_rmse]
bp1 = axes[0].boxplot(cv_rmse_data, labels=models, patch_artist=True)
for patch, color in zip(bp1['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
axes[0].set_title('CROSS-VALIDATION RMSE (5-Fold)', fontsize=14, fontweight='bold')
axes[0].set_ylabel('RMSE')

cv_r2_data = [cv_ridge_r2, cv_rf_r2, cv_xgb_r2]
bp2 = axes[1].boxplot(cv_r2_data, labels=models, patch_artist=True)
for patch, color in zip(bp2['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
axes[1].set_title('CROSS-VALIDATION R² (5-Fold)', fontsize=14, fontweight='bold')
axes[1].set_ylabel('R² Score')

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/charts/07_cv_boxplot.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 07_cv_boxplot.png")

# %%
# Chart 8: Actual vs Predicted
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

predictions = [y_pred_ridge_test, y_pred_rf_test, y_pred_xgb_test]
titles = ['Ridge Regression', 'Random Forest', 'XGBoost']

for ax, y_pred, title, color in zip(axes, predictions, titles, colors):
    ax.scatter(y_test, y_pred, alpha=0.5, c=color, s=30, edgecolors='white', linewidth=0.5)
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect')
    ax.set_title(f'{title}', fontsize=13, fontweight='bold')
    ax.set_xlabel('Diem thuc te')
    ax.set_ylabel('Diem du doan')
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    ax.text(0.05, 0.95, f'R²={r2:.4f}\nRMSE={rmse:.4f}',
            transform=ax.transAxes, fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax.legend()

plt.suptitle('THUC TE vs DU DOAN - SO SANH 3 MO HINH', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/charts/08_actual_vs_predicted.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 08_actual_vs_predicted.png")

# %%
# Chart 9: Residual Plot
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for ax, y_pred, title, color in zip(axes, predictions, titles, colors):
    residuals = y_test - y_pred
    ax.scatter(y_pred, residuals, alpha=0.5, c=color, s=30, edgecolors='white', linewidth=0.5)
    ax.axhline(y=0, color='red', linestyle='--', linewidth=2)
    ax.set_title(f'{title}', fontsize=13, fontweight='bold')
    ax.set_xlabel('Diem du doan')
    ax.set_ylabel('Residual (Sai so)')

plt.suptitle('BIEU DO SAI SO (Residual Plot)', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/charts/09_residual_plots.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 09_residual_plots.png")

# %%
# Chart 10: Feature Importance
fig, axes = plt.subplots(1, 2, figsize=(16, 10))

rf_importance = pd.Series(rf_model.feature_importances_, index=FEATURE_COLS)
rf_importance.sort_values(ascending=True).plot(kind='barh', ax=axes[0],
                                                color='#4CAF50', edgecolor='white')
axes[0].set_title('RANDOM FOREST - Feature Importance', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Importance')

xgb_importance = pd.Series(xgb_model.feature_importances_, index=FEATURE_COLS)
xgb_importance.sort_values(ascending=True).plot(kind='barh', ax=axes[1],
                                                 color='#FF9800', edgecolor='white')
axes[1].set_title('XGBOOST - Feature Importance', fontsize=13, fontweight='bold')
axes[1].set_xlabel('Importance')

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/charts/10_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 10_feature_importance.png")

# %%
# Chart 11: Ridge Coefficients
fig, ax = plt.subplots(figsize=(12, 10))

ridge_coefs = pd.Series(ridge_model.coef_, index=FEATURE_COLS)
ridge_coefs_sorted = ridge_coefs.sort_values(ascending=True)
colors_coef = ['#F44336' if v < 0 else '#4CAF50' for v in ridge_coefs_sorted]
ridge_coefs_sorted.plot(kind='barh', ax=ax, color=colors_coef, edgecolor='white')
ax.set_title('RIDGE REGRESSION - He so (Coefficients)', fontsize=14, fontweight='bold')
ax.set_xlabel('Coefficient Value')
ax.axvline(x=0, color='black', linewidth=0.5)

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/charts/11_ridge_coefficients.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 11_ridge_coefficients.png")

# %%
# Chart 12: Tổng hợp metrics
fig, ax = plt.subplots(figsize=(14, 8))

metrics_names = ['Test RMSE', 'Test MAE', 'Test R²', 'CV RMSE']
ridge_vals = [df_results.loc[0, 'Test_RMSE'], df_results.loc[0, 'Test_MAE'],
              df_results.loc[0, 'Test_R2'], df_results.loc[0, 'CV_RMSE_Mean']]
rf_vals = [df_results.loc[1, 'Test_RMSE'], df_results.loc[1, 'Test_MAE'],
           df_results.loc[1, 'Test_R2'], df_results.loc[1, 'CV_RMSE_Mean']]
xgb_vals = [df_results.loc[2, 'Test_RMSE'], df_results.loc[2, 'Test_MAE'],
            df_results.loc[2, 'Test_R2'], df_results.loc[2, 'CV_RMSE_Mean']]

x = np.arange(len(metrics_names))
width = 0.25
ax.bar(x - width, ridge_vals, width, label='Ridge', color='#2196F3', alpha=0.8)
ax.bar(x, rf_vals, width, label='Random Forest', color='#4CAF50', alpha=0.8)
ax.bar(x + width, xgb_vals, width, label='XGBoost', color='#FF9800', alpha=0.8)
ax.set_title('TONG HOP METRICS - SO SANH 3 MO HINH', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(metrics_names, fontsize=12)
ax.legend(fontsize=12)

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/charts/12_all_metrics_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 12_all_metrics_comparison.png")

# %%
# Chart 13: Error Distribution
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for ax, y_pred, title, color in zip(axes, predictions, titles, colors):
    errors = y_test - y_pred
    ax.hist(errors, bins=20, color=color, edgecolor='white', alpha=0.8)
    ax.axvline(x=0, color='red', linestyle='--', linewidth=2)
    ax.set_title(f'{title}', fontsize=13, fontweight='bold')
    ax.set_xlabel('Error (Sai so)')
    ax.set_ylabel('So luong')
    ax.text(0.05, 0.95, f'Mean={errors.mean():.3f}\nStd={errors.std():.3f}',
            transform=ax.transAxes, fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.suptitle('PHAN BO SAI SO (Error Distribution)', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/charts/13_error_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 13_error_distribution.png")

# %%
# Chart 14: Khảo sát vs Điểm cuối kỳ (scatter matrix)
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('ANH HUONG CUA KHAO SAT DEN DIEM CUOI KY', fontsize=16, fontweight='bold')

plot_surveys = ['sv_dong_luc', 'sv_ky_luat', 'sv_nang_luc',
                'sv_yeu_thich', 'sv_co_gang', 'sv_muc_tieu']
plot_labels = ['Dong luc', 'Ky luat', 'Nang luc',
               'Yeu thich', 'Co gang', 'Muc tieu HK2']

for ax, col, label in zip(axes.flat, plot_surveys, plot_labels):
    if col in df.columns:
        ax.scatter(df[col], df[TARGET_COL], alpha=0.3, s=20, c='#3F51B5')
        # Thêm trend line
        z = np.polyfit(df[col].values, df[TARGET_COL].values, 1)
        p = np.poly1d(z)
        x_line = np.linspace(df[col].min(), df[col].max(), 100)
        ax.plot(x_line, p(x_line), 'r-', linewidth=2, alpha=0.7)
        corr = df[col].corr(df[TARGET_COL])
        ax.set_title(f'{label} (r={corr:.3f})', fontsize=11, fontweight='bold')
        ax.set_xlabel(label)
        ax.set_ylabel('Diem Cuoi Ky')

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/charts/14_survey_vs_score.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 14_survey_vs_score.png")

# %% [markdown]
# ## 10. CHỌN MÔ HÌNH TỐI ƯU & XUẤT MODEL

# %%
best_idx = df_results['Test_RMSE'].idxmin()
best_model_name = df_results.loc[best_idx, 'Model']
best_test_rmse = df_results.loc[best_idx, 'Test_RMSE']
best_test_r2 = df_results.loc[best_idx, 'Test_R2']

print("=" * 60)
print("MÔ HÌNH TỐT NHẤT (Best Model)")
print("=" * 60)
print(f"\n  {'Model:':<20} {best_model_name}")
print(f"  {'Test RMSE:':<20} {best_test_rmse:.4f}")
print(f"  {'Test R²:':<20} {best_test_r2:.4f}")
print(f"  {'Test MAE:':<20} {df_results.loc[best_idx, 'Test_MAE']:.4f}")
print(f"  {'CV RMSE:':<20} {df_results.loc[best_idx, 'CV_RMSE_Mean']:.4f} ± {df_results.loc[best_idx, 'CV_RMSE_Std']:.4f}")

model_map = {
    'Ridge Regression': (ridge_model, True),
    'Random Forest': (rf_model, False),
    'XGBoost': (xgb_model, False),
}
best_model, needs_scaling = model_map[best_model_name]

# %%
# Lưu best model
model_data = {
    'model': best_model,
    'scaler': scaler,
    'feature_cols': FEATURE_COLS,
    'model_name': best_model_name,
    'needs_scaling': needs_scaling,
    'metrics': {
        'test_rmse': best_test_rmse,
        'test_r2': best_test_r2,
        'test_mae': df_results.loc[best_idx, 'Test_MAE'],
    }
}

with open(f'{OUTPUT_DIR}/models/best_model.pkl', 'wb') as f:
    pickle.dump(model_data, f)
print(f"Best model saved: {OUTPUT_DIR}/models/best_model.pkl")

# Lưu tất cả models
all_models = {
    'ridge': {'model': ridge_model, 'scaler': scaler, 'needs_scaling': True},
    'random_forest': {'model': rf_model, 'scaler': None, 'needs_scaling': False},
    'xgboost': {'model': xgb_model, 'scaler': None, 'needs_scaling': False},
}
with open(f'{OUTPUT_DIR}/models/all_models.pkl', 'wb') as f:
    pickle.dump(all_models, f)
print(f"All models saved: {OUTPUT_DIR}/models/all_models.pkl")

with open(f'{OUTPUT_DIR}/models/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print(f"Scaler saved: {OUTPUT_DIR}/models/scaler.pkl")

with open(f'{OUTPUT_DIR}/models/feature_cols.json', 'w') as f:
    json.dump(FEATURE_COLS, f, indent=2)
print(f"Feature columns saved: {OUTPUT_DIR}/models/feature_cols.json")

df.to_csv(f'{OUTPUT_DIR}/data/processed_dataset.csv', index=False)
print(f"Processed dataset saved: {OUTPUT_DIR}/data/processed_dataset.csv")

# %% [markdown]
# ## 11. TEST DỰ ĐOÁN

# %%
print("=" * 60)
print("TEST DỰ ĐOÁN")
print("=" * 60)

test_cases = [
    {"dgtx_1": 9, "dgtx_2": 8, "dgtx_3": 9, "dggk": 8.5,
     "tong_vang": 2, "survey": [5, 5, 3, 4, 5, 5, 3, 4, 5, 4],
     "desc": "HS gioi, yêu thích, ít vắng"},
    {"dgtx_1": 6, "dgtx_2": 5, "dgtx_3": 6, "dggk": 5.0,
     "tong_vang": 8, "survey": [2, 2, 1, 2, 2, 2, 1, 2, 3, 2],
     "desc": "HS TB, ít động lực, vắng nhiều"},
    {"dgtx_1": 10, "dgtx_2": 10, "dgtx_3": 10, "dggk": 9.5,
     "tong_vang": 0, "survey": [5, 5, 5, 5, 5, 5, 5, 5, 5, 5],
     "desc": "HS xuất sắc, rất tích cực"},
]

for tc in test_cases:
    d1, d2, d3, dg = tc['dgtx_1'], tc['dgtx_2'], tc['dgtx_3'], tc['dggk']
    tv = tc['tong_vang']
    sv = tc['survey']  # 10 survey values

    dgtx_avg = np.mean([d1, d2, d3])
    dgtx_std = np.std([d1, d2, d3])
    dgtx_min = min(d1, d2, d3)
    dgtx_max = max(d1, d2, d3)
    ty_le_vang = tv / 50

    # Build feature vector matching FEATURE_COLS
    feat = [
        d1, d2, d3, dg,
        dgtx_avg, dgtx_std, dgtx_min, dgtx_max,
        dgtx_max - dgtx_min, d3 - d1,
        tv, ty_le_vang, 0, 0, 0, 0,
        dg * ty_le_vang, dgtx_avg * ty_le_vang,
    ]
    feat += sv  # 10 survey cols
    # Composite survey features
    sv_dong_luc = np.mean([sv[0], sv[1], sv[8]])  # yeu_thich, co_gang, muc_tieu
    sv_ky_luat = np.mean([sv[4], sv[6], sv[7]])   # tap_trung, on_bai, dien_thoai
    sv_nang_luc = np.mean([sv[5], sv[9], sv[3]])   # hieu_bai, thuc_hanh, lam_bai_tap
    feat += [sv_dong_luc, sv_ky_luat, sv_nang_luc]
    feat += [sv_dong_luc * dgtx_avg, sv_ky_luat * ty_le_vang]

    features = np.array([feat])

    if needs_scaling:
        features = scaler.transform(features)
    pred = float(np.clip(best_model.predict(features)[0], 0, 10))
    print(f"  {tc['desc']}: → Dự đoán ĐGCK = {pred:.2f}")

# %% [markdown]
# ## 12. TẠO FILE ZIP

# %%
zip_path = f'{OUTPUT_DIR}/predict_it_score_results.zip'

with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
    for folder in ['charts', 'models', 'data']:
        folder_path = f'{OUTPUT_DIR}/{folder}'
        if os.path.exists(folder_path):
            for f in sorted(os.listdir(folder_path)):
                zf.write(os.path.join(folder_path, f), f'{folder}/{f}')

print(f"ZIP file created: {zip_path}")
print(f"ZIP size: {os.path.getsize(zip_path) / 1024 / 1024:.2f} MB")

# %% [markdown]
# ## 13. TÓM TẮT KẾT QUẢ

# %%
print("=" * 70)
print("           TÓM TẮT KẾT QUẢ (SUMMARY) - V3")
print("=" * 70)
print(f"""
Dataset:
  - Tổng số học sinh: {len(df)}
  - Số lớp: {df['lop'].nunique()}
  - Nguồn dữ liệu: Điểm danh + Điểm HK1 + Khảo sát HS
  - Số đặc trưng (features): {len(FEATURE_COLS)}
    + Điểm số HK1: 4
    + Thống kê ĐGTX: 6
    + Điểm danh: 6
    + Tương tác điểm-vắng: 2
    + Khảo sát gốc: {len(survey_cols)}
    + Tổng hợp khảo sát: 3
    + Tương tác khảo sát: 2
  - Target: ĐGCK (Điểm đánh giá cuối kỳ)

Kết quả trên tập Test:
  ┌────────────────────┬──────────┬──────────┬──────────┐
  │ Model              │ RMSE     │ MAE      │ R²       │
  ├────────────────────┼──────────┼──────────┼──────────┤
  │ Ridge Regression   │ {df_results.loc[0, 'Test_RMSE']:.4f}   │ {df_results.loc[0, 'Test_MAE']:.4f}   │ {df_results.loc[0, 'Test_R2']:.4f}   │
  │ Random Forest      │ {df_results.loc[1, 'Test_RMSE']:.4f}   │ {df_results.loc[1, 'Test_MAE']:.4f}   │ {df_results.loc[1, 'Test_R2']:.4f}   │
  │ XGBoost            │ {df_results.loc[2, 'Test_RMSE']:.4f}   │ {df_results.loc[2, 'Test_MAE']:.4f}   │ {df_results.loc[2, 'Test_R2']:.4f}   │
  └────────────────────┴──────────┴──────────┴──────────┘

  ★ Mô hình tốt nhất: {best_model_name}
    - Test RMSE: {best_test_rmse:.4f}
    - Test R²:   {best_test_r2:.4f}

Outputs:
  - Charts:  {OUTPUT_DIR}/charts/ (14 biểu đồ)
  - Models:  {OUTPUT_DIR}/models/ (best_model.pkl, all_models.pkl)
  - Data:    {OUTPUT_DIR}/data/ (processed_dataset.csv, model_comparison_results.csv)
  - ZIP:     {zip_path}
""")

print("HOÀN THÀNH! ✓")
