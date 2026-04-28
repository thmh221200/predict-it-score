import os
import pickle
import json
import numpy as np
from flask import Flask, render_template, request, jsonify, send_from_directory

app = Flask(__name__)

# --- Load model ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, '..', 'outputs', 'models')
CHARTS_DIR = os.path.join(BASE_DIR, '..', 'outputs', 'charts')
DATA_DIR = os.path.join(BASE_DIR, '..', 'outputs', 'data')

with open(os.path.join(MODEL_DIR, 'best_model.pkl'), 'rb') as f:
    model_data = pickle.load(f)

best_model = model_data['model']
scaler = model_data['scaler']
feature_cols = model_data['feature_cols']
model_name = model_data['model_name']
needs_scaling = model_data['needs_scaling']
metrics = model_data['metrics']

# Load all models
with open(os.path.join(MODEL_DIR, 'all_models.pkl'), 'rb') as f:
    all_models = pickle.load(f)

# Load results CSV
import pandas as pd
df_results = pd.read_csv(os.path.join(DATA_DIR, 'model_comparison_results.csv'))
results_dict = df_results.to_dict('records')


# Global stats from training data (for z-score approximation in web demo)
_DGGK_MEAN, _DGGK_STD = 8.40, 0.72
_DGTX_MEAN, _DGTX_STD = 8.48, 0.72


def build_features(dgtx_1, dgtx_2, dgtx_3, dggk, tong_vang=0, survey=None):
    """Build feature vector matching the V4 feature set (47 features)."""
    dgtx_avg = np.mean([dgtx_1, dgtx_2, dgtx_3])
    dgtx_std = np.std([dgtx_1, dgtx_2, dgtx_3])
    dgtx_min_v = min(dgtx_1, dgtx_2, dgtx_3)
    dgtx_max_v = max(dgtx_1, dgtx_2, dgtx_3)
    ty_le_vang = tong_vang / 50 if tong_vang else 0.0

    # Survey defaults (median of survey respondents from training data)
    sv_defaults = [4, 4, 1, 3, 4, 4, 3, 4, 5, 3]
    sv = survey if survey is not None else sv_defaults

    # Survey composites
    sv_dong_luc = np.mean([sv[0], sv[1], sv[8]])   # yeu_thich, co_gang, muc_tieu
    sv_ky_luat  = np.mean([sv[4], sv[6], sv[7]])   # tap_trung, on_bai, dien_thoai
    sv_nang_luc = np.mean([sv[5], sv[9], sv[3]])   # hieu_bai, thuc_hanh, lam_bai_tap
    has_sv = 1  # user is actively filling the form

    # V4 polynomial/rank/zscore extras
    dggk_sq        = dggk ** 2
    dgtx_avg_sq    = dgtx_avg ** 2
    dggk_x_dgtx_avg = dggk * dgtx_avg
    dggk_x_dgtx_max = dggk * dgtx_max_v
    progression    = dggk - dgtx_avg
    weighted_score = 0.4*dggk + 0.3*dgtx_3 + 0.2*dgtx_2 + 0.1*dgtx_1
    # Rank: approximate percentile from empirical distribution
    rank_dggk   = float(np.clip((dggk - 5.0) / 5.0, 0.05, 0.95))
    rank_dgtx   = float(np.clip((dgtx_avg - 5.0) / 5.0, 0.05, 0.95))
    zscore_dggk     = (dggk - _DGGK_MEAN) / (_DGGK_STD + 1e-6)
    zscore_dgtx_avg = (dgtx_avg - _DGTX_MEAN) / (_DGTX_STD + 1e-6)

    features = np.array([[
        # Điểm HK1 (4)
        dgtx_1, dgtx_2, dgtx_3, dggk,
        # Thống kê ĐGTX (6)
        dgtx_avg, dgtx_std, dgtx_min_v, dgtx_max_v,
        dgtx_max_v - dgtx_min_v, dgtx_3 - dgtx_1,
        # Điểm danh (6)
        tong_vang, ty_le_vang, 0, 0, 0, 0,
        # Tương tác điểm-vắng (2)
        dggk * ty_le_vang, dgtx_avg * ty_le_vang,
        # V4 polynomial (5)
        dggk_sq, dgtx_avg_sq, dggk_x_dgtx_avg, dggk_x_dgtx_max, progression,
        # V4 weighted (1)
        weighted_score,
        # V4 rank & zscore (4)
        rank_dggk, rank_dgtx, zscore_dggk, zscore_dgtx_avg,
        # Khảo sát gốc (10)
        sv[0], sv[1], sv[2], sv[3], sv[4], sv[5], sv[6], sv[7], sv[8], sv[9],
        # Tổng hợp khảo sát (3)
        sv_dong_luc, sv_ky_luat, sv_nang_luc,
        # V4 survey×has_survey mask (3)
        sv_dong_luc * has_sv, sv_ky_luat * has_sv, sv_nang_luc * has_sv,
        # V4 has_survey flag (1)
        has_sv,
        # Tương tác khảo sát (2)
        sv_dong_luc * dgtx_avg, sv_ky_luat * ty_le_vang,
    ]])
    return features


def predict_with_model(model_key, features):
    """Predict using specific model."""
    info = all_models[model_key]
    m = info['model']
    if info['needs_scaling']:
        features = scaler.transform(features)
    pred = m.predict(features)[0]
    return round(float(np.clip(pred, 0, 10)), 2)


@app.route('/')
def index():
    charts = sorted([f for f in os.listdir(CHARTS_DIR) if f.endswith('.png')])
    return render_template('index.html',
                           model_name=model_name,
                           metrics=metrics,
                           results=results_dict,
                           charts=charts)


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        dgtx_1 = float(data.get('dgtx_1', 0))
        dgtx_2 = float(data.get('dgtx_2', 0))
        dgtx_3 = float(data.get('dgtx_3', 0))
        dggk = float(data.get('dggk', 0))
        tong_vang = int(data.get('tong_vang', 0))

        # Parse survey data
        survey_keys = ['sv_yeu_thich', 'sv_co_gang', 'sv_thoi_gian_tu_hoc',
                       'sv_lam_bai_tap', 'sv_tap_trung', 'sv_hieu_bai',
                       'sv_on_bai', 'sv_dien_thoai', 'sv_muc_tieu', 'sv_thuc_hanh']
        survey = [int(data.get(k, 3)) for k in survey_keys]

        # Validate input ranges
        for val, name in [(dgtx_1, 'ĐGTX 1'), (dgtx_2, 'ĐGTX 2'),
                          (dgtx_3, 'ĐGTX 3'), (dggk, 'ĐGGK')]:
            if not 0 <= val <= 10:
                return jsonify({'error': f'{name} phải trong khoảng 0-10'}), 400

        if tong_vang < 0:
            return jsonify({'error': 'Số buổi vắng không được âm'}), 400

        for i, val in enumerate(survey):
            if not 1 <= val <= 5:
                return jsonify({'error': f'Giá trị khảo sát phải từ 1-5'}), 400

        features = build_features(dgtx_1, dgtx_2, dgtx_3, dggk, tong_vang, survey)

        # Predict with all models
        predictions = {}
        for key in all_models:
            predictions[key] = predict_with_model(key, features.copy())

        # Best model prediction
        if needs_scaling:
            feat_scaled = scaler.transform(features)
            best_pred = float(np.clip(best_model.predict(feat_scaled)[0], 0, 10))
        else:
            best_pred = float(np.clip(best_model.predict(features)[0], 0, 10))
        best_pred = round(best_pred, 2)

        # Xếp loại
        # if best_pred >= 9.0:
        #     rating = 'Tốt'
        #     rating_class = 'excellent'
        # elif best_pred >= 7.0:
        #     rating = 'Khá'
        #     rating_class = 'good'
        # elif best_pred >= 5.0:
        #     rating = 'Đạt'
        #     rating_class = 'average'
        # else:
        #     rating = 'Chưa đạt'
        #     rating_class = 'weak'

        return jsonify({
            'best_prediction': best_pred,
            'best_model': model_name,
            'rating': None,
            'rating_class': None,
            'all_predictions': predictions,
            'input': {
                'dgtx_1': dgtx_1, 'dgtx_2': dgtx_2, 'dgtx_3': dgtx_3,
                'dggk': dggk, 'tong_vang': tong_vang
            }
        })
    except (ValueError, TypeError) as e:
        return jsonify({'error': f'Dữ liệu không hợp lệ: {str(e)}'}), 400


@app.route('/charts/<path:filename>')
def serve_chart(filename):
    return send_from_directory(CHARTS_DIR, filename)


@app.route('/api/dataset')
def dataset_info():
    """Return dataset statistics and feature descriptions."""
    try:
        df = pd.read_csv(os.path.join(DATA_DIR, 'processed_dataset.csv'))

        # Overview stats
        overview = {
            'total_samples': int(len(df)),
            'with_survey': int(df['has_survey'].sum()),
            'without_survey': int((df['has_survey'] == 0).sum()),
            'survey_pct': round(float(df['has_survey'].mean()) * 100, 1),
            'n_classes': int(df['lop'].nunique()),
            'n_features': 47,
            'target_mean': round(float(df['dgck'].mean()), 3),
            'target_std': round(float(df['dgck'].std()), 3),
            'target_min': round(float(df['dgck'].min()), 1),
            'target_max': round(float(df['dgck'].max()), 1),
        }

        # Target distribution by grade bucket
        bins = [0, 5, 6.5, 8, 9, 10.01]
        labels_b = ['Kém (<5)', 'Yếu (5–6.4)', 'TB (6.5–7.9)', 'Khá (8.0–8.9)', 'Giỏi (9–10)']
        df['grade_bucket'] = pd.cut(df['dgck'], bins=bins, labels=labels_b, right=False)
        dist = df['grade_bucket'].value_counts().sort_index().to_dict()
        grade_distribution = {str(k): int(v) for k, v in dist.items()}

        # Class distribution
        class_dist = df['lop'].value_counts().sort_index().to_dict()
        class_distribution = {f'10A{k}': int(v) for k, v in class_dist.items()}

        # Feature groups with descriptions
        feature_groups = [
            {
                'group': 'Điểm Số Cơ Bản',
                'color': '#2563eb',
                'count': 4,
                'features': [
                    {'name': 'dgtx_1', 'label': 'ĐGTX 1', 'desc': 'Điểm đánh giá thường xuyên lần 1'},
                    {'name': 'dgtx_2', 'label': 'ĐGTX 2', 'desc': 'Điểm đánh giá thường xuyên lần 2'},
                    {'name': 'dgtx_3', 'label': 'ĐGTX 3', 'desc': 'Điểm đánh giá thường xuyên lần 3'},
                    {'name': 'dggk',   'label': 'ĐGGK',   'desc': 'Điểm giữa kỳ'},
                ]
            },
            {
                'group': 'Thống Kê ĐGTX',
                'color': '#0891b2',
                'count': 6,
                'features': [
                    {'name': 'dgtx_avg',   'label': 'ĐGTX Avg',   'desc': 'Trung bình 3 lần ĐGTX'},
                    {'name': 'dgtx_std',   'label': 'ĐGTX Std',   'desc': 'Độ lệch chuẩn ĐGTX'},
                    {'name': 'dgtx_min',   'label': 'ĐGTX Min',   'desc': 'Điểm ĐGTX thấp nhất'},
                    {'name': 'dgtx_max',   'label': 'ĐGTX Max',   'desc': 'Điểm ĐGTX cao nhất'},
                    {'name': 'dgtx_range', 'label': 'ĐGTX Range', 'desc': 'Khoảng điểm ĐGTX (max-min)'},
                    {'name': 'dgtx_trend', 'label': 'ĐGTX Trend', 'desc': 'Xu hướng tiến bộ (ĐGTX3-ĐGTX1)'},
                ]
            },
            {
                'group': 'Điểm Danh',
                'color': '#dc2626',
                'count': 6,
                'features': [
                    {'name': 'tong_vang',         'label': 'Tổng Vắng',      'desc': 'Tổng số buổi nghỉ'},
                    {'name': 'ty_le_vang',         'label': 'Tỷ Lệ Vắng',    'desc': 'Tỷ lệ vắng = vắng/tổng buổi'},
                    {'name': 'vang_nua_dau',       'label': 'Vắng Nửa Đầu',  'desc': 'Số buổi vắng nửa đầu HK'},
                    {'name': 'vang_nua_sau',       'label': 'Vắng Nửa Sau',  'desc': 'Số buổi vắng nửa sau HK'},
                    {'name': 'xu_huong_vang',      'label': 'Xu Hướng Vắng', 'desc': 'Xu hướng vắng (sau-đầu)'},
                    {'name': 'vang_lien_tiep_max', 'label': 'Vắng Liên Tiếp','desc': 'Số buổi vắng liên tiếp dài nhất'},
                ]
            },
            {
                'group': 'Tương Tác Điểm-Vắng',
                'color': '#7c3aed',
                'count': 2,
                'features': [
                    {'name': 'dggk_x_absence',     'label': 'ĐGGK × Vắng',     'desc': 'ĐGGK × tỷ lệ vắng'},
                    {'name': 'dgtx_avg_x_absence', 'label': 'ĐGTX Avg × Vắng', 'desc': 'ĐGTX avg × tỷ lệ vắng'},
                ]
            },
            {
                'group': 'Polynomial & Tương Tác Điểm [V4]',
                'color': '#059669',
                'count': 5,
                'features': [
                    {'name': 'dggk_sq',         'label': 'ĐGGK²',          'desc': 'Bình phương ĐGGK'},
                    {'name': 'dgtx_avg_sq',     'label': 'ĐGTX Avg²',      'desc': 'Bình phương ĐGTX avg'},
                    {'name': 'dggk_x_dgtx_avg', 'label': 'ĐGGK × ĐGTX Avg','desc': 'Tương tác GK và ĐGTX trung bình'},
                    {'name': 'dggk_x_dgtx_max', 'label': 'ĐGGK × ĐGTX Max','desc': 'Tương tác GK và ĐGTX cao nhất'},
                    {'name': 'progression',     'label': 'Progression',    'desc': 'Tiến bộ: ĐGGK - ĐGTX avg'},
                ]
            },
            {
                'group': 'Điểm Tổng Hợp [V4]',
                'color': '#d97706',
                'count': 1,
                'features': [
                    {'name': 'weighted_score', 'label': 'Weighted Score',
                     'desc': '0.4×ĐGGK + 0.3×ĐGTX3 + 0.2×ĐGTX2 + 0.1×ĐGTX1'},
                ]
            },
            {
                'group': 'Thứ Hạng & Z-score Trong Lớp [V4]',
                'color': '#be185d',
                'count': 4,
                'features': [
                    {'name': 'rank_dggk_in_class',   'label': 'Rank ĐGGK',   'desc': 'Thứ hạng percentile ĐGGK trong lớp (0-1)'},
                    {'name': 'rank_dgtx_avg_in_class','label': 'Rank ĐGTX',   'desc': 'Thứ hạng percentile ĐGTX avg trong lớp (0-1)'},
                    {'name': 'zscore_dggk',           'label': 'Z-score ĐGGK','desc': 'Z-score ĐGGK so với trung bình lớp'},
                    {'name': 'zscore_dgtx_avg',       'label': 'Z-score ĐGTX','desc': 'Z-score ĐGTX avg so với trung bình lớp'},
                ]
            },
            {
                'group': 'Khảo Sát Học Sinh (Likert 1-5)',
                'color': '#0369a1',
                'count': 10,
                'features': [
                    {'name': 'sv_yeu_thich',         'label': 'Yêu Thích',       'desc': 'Mức độ yêu thích môn học'},
                    {'name': 'sv_co_gang',            'label': 'Cố Gắng',         'desc': 'Mức độ cố gắng (đảo chiều)'},
                    {'name': 'sv_thoi_gian_tu_hoc',  'label': 'Thời Gian Tự Học','desc': 'Giờ tự học/tuần'},
                    {'name': 'sv_lam_bai_tap',        'label': 'Làm BT',          'desc': 'Tần suất làm bài tập'},
                    {'name': 'sv_tap_trung',          'label': 'Tập Trung',       'desc': 'Mức độ tập trung trên lớp'},
                    {'name': 'sv_hieu_bai',           'label': 'Hiểu Bài',        'desc': 'Mức độ hiểu bài'},
                    {'name': 'sv_on_bai',             'label': 'Ôn Bài',          'desc': 'Thói quen ôn bài'},
                    {'name': 'sv_dien_thoai',         'label': 'Điện Thoại',      'desc': 'Sử dụng điện thoại khi học (đảo chiều)'},
                    {'name': 'sv_muc_tieu',           'label': 'Mục Tiêu',        'desc': 'Mục tiêu điểm HK2'},
                    {'name': 'sv_thuc_hanh',          'label': 'Thực Hành',       'desc': 'Khả năng tự thực hành'},
                ]
            },
            {
                'group': 'Tổng Hợp Khảo Sát',
                'color': '#4338ca',
                'count': 3,
                'features': [
                    {'name': 'sv_dong_luc', 'label': 'Động Lực', 'desc': 'mean(yeu_thich, co_gang, muc_tieu)'},
                    {'name': 'sv_ky_luat',  'label': 'Kỷ Luật',  'desc': 'mean(tap_trung, on_bai, dien_thoai)'},
                    {'name': 'sv_nang_luc', 'label': 'Năng Lực', 'desc': 'mean(hieu_bai, thuc_hanh, lam_bai_tap)'},
                ]
            },
            {
                'group': 'Survey × Mask [V4]',
                'color': '#65a30d',
                'count': 4,
                'features': [
                    {'name': 'sv_dong_luc_real', 'label': 'Động Lực Real',  'desc': 'sv_dong_luc × has_survey (0 nếu imputed)'},
                    {'name': 'sv_ky_luat_real',  'label': 'Kỷ Luật Real',   'desc': 'sv_ky_luat × has_survey (0 nếu imputed)'},
                    {'name': 'sv_nang_luc_real', 'label': 'Năng Lực Real',  'desc': 'sv_nang_luc × has_survey (0 nếu imputed)'},
                    {'name': 'has_survey',        'label': 'Has Survey',     'desc': 'Cờ: 1 nếu học sinh điền khảo sát, 0 nếu không'},
                ]
            },
            {
                'group': 'Tương Tác Khảo Sát',
                'color': '#9f1239',
                'count': 2,
                'features': [
                    {'name': 'dong_luc_x_dgtx', 'label': 'Động Lực × ĐGTX', 'desc': 'sv_dong_luc × dgtx_avg'},
                    {'name': 'ky_luat_x_vang',  'label': 'Kỷ Luật × Vắng', 'desc': 'sv_ky_luat × ty_le_vang'},
                ]
            },
        ]

        # All data grouped by class, sorted by name
        sample_cols = ['ho_ten', 'lop', 'dgtx_1', 'dgtx_2', 'dgtx_3', 'dggk', 'dgck',
                       'tong_vang', 'has_survey', 'weighted_score', 'dgtx_avg']
        df_sorted = df[sample_cols].sort_values(['lop', 'ho_ten']).round(3)
        class_data = {}
        for lop_num, group in df_sorted.groupby('lop'):
            class_data[f'10A{int(lop_num)}'] = group.drop('lop', axis=1).to_dict('records')

        return jsonify({
            'overview': overview,
            'grade_distribution': grade_distribution,
            'class_distribution': class_distribution,
            'feature_groups': feature_groups,
            'class_data': class_data,
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=3000)
