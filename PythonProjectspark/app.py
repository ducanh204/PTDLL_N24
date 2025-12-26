from flask import Flask, render_template, request, jsonify, send_file
import os
import csv
import numpy as np
from datetime import datetime
import json

app = Flask(__name__)

# File lưu lịch sử
HISTORY_FILE = 'prediction_history.json'


# Load history từ file
def load_history():
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except:
            return []
    return []


# Save history vào file
def save_history(history):
    with open(HISTORY_FILE, 'w', encoding='utf-8') as f:
        json.dump(history, f, ensure_ascii=False, indent=2)


# Tải mapping Fuel Type
fuel_type_mapping = {}
if os.path.exists("fuel_type_mapping.json"):
    with open("fuel_type_mapping.json", 'r', encoding='utf-8') as f:
        data = json.load(f)
        # Lấy mapping từ JSON
        for key, value in data.items():
            if isinstance(value, dict):
                fuel_type_mapping = value
                break

# Load thông tin model
current_model = None
current_model_name = "best_co2_model"


def load_model_from_pyspark():
    """
    Load model từ PySpark LinearRegressionModel
    Yêu cầu: pip install pyspark
    """
    try:
        from pyspark.sql import SparkSession
        from pyspark.ml.regression import LinearRegressionModel

        # Khởi tạo SparkSession
        spark = SparkSession.builder \
            .appName("CO2 Prediction Web") \
            .config("spark.driver.memory", "2g") \
            .getOrCreate()

        spark.sparkContext.setLogLevel("ERROR")

        # Load model
        model_path = "best_co2_model"
        if not os.path.exists(model_path):
            print(f"❌ Không tìm thấy model tại: {model_path}")
            return None

        lr_model = LinearRegressionModel.load(model_path)

        # Load features info
        features_info_path = "features_info.json"
        if not os.path.exists(features_info_path):
            print(f"❌ Không tìm thấy file: {features_info_path}")
            return None

        with open(features_info_path, 'r', encoding='utf-8') as f:
            features_info = json.load(f)

        # Load model info
        model_info = {}
        info_file = "best_model_info.txt"
        if os.path.exists(info_file):
            with open(info_file, 'r', encoding='utf-8') as f:
                content = f.read()
                for line in content.split('\n'):
                    if 'R² Score:' in line:
                        model_info['r2'] = line.split(':')[1].strip()
                    elif 'Normalization:' in line:
                        model_info['normalization'] = line.split(':')[1].strip()
                    elif 'Seed:' in line:
                        model_info['seed'] = line.split(':')[1].strip()

        model_data = {
            'spark': spark,
            'lr_model': lr_model,
            'feature_columns': features_info['feature_cols'],
            'coefficients': {col: float(coef) for col, coef in
                             zip(features_info['feature_cols'], lr_model.coefficients.toArray())},
            'coef_array': lr_model.coefficients.toArray(),
            'intercept': float(lr_model.intercept),
            'info': model_info,
            'norm_type': 'none'
        }

        print("✅ Đã load PySpark model thành công!")
        return model_data

    except Exception as e:
        print(f"❌ Lỗi khi load PySpark model: {e}")
        return None


def load_model_from_json():
    """
    Load model từ file JSON (coefficients đã được export)
    Không yêu cầu PySpark
    """
    try:
        # Load features info
        features_info_path = "features_info.json"
        if not os.path.exists(features_info_path):
            print(f"❌ Không tìm thấy file: {features_info_path}")
            return None

        with open(features_info_path, 'r', encoding='utf-8') as f:
            features_info = json.load(f)

        # Load model coefficients từ best_model_info.txt
        info_file = "best_model_info.txt"
        if not os.path.exists(info_file):
            print(f"❌ Không tìm thấy file: {info_file}")
            return None

        model_data = {
            'norm_type': 'none',
            'coefficients': {},
            'intercept': None,
            'info': {}
        }

        with open(info_file, 'r', encoding='utf-8') as f:
            content = f.read()
            lines = content.split('\n')

            reading_coefficients = False
            for line in lines:
                line = line.strip()

                if 'R² Score:' in line:
                    model_data['info']['r2'] = line.split(':')[1].strip()
                elif 'Normalization:' in line:
                    model_data['info']['normalization'] = line.split(':')[1].strip()
                elif 'Intercept:' in line and 'Average' not in line and 'Std' not in line:
                    model_data['intercept'] = float(line.split(':')[1].strip())
                elif 'Seed:' in line:
                    model_data['info']['seed'] = line.split(':')[1].strip()
                elif 'Coefficients:' in line:
                    reading_coefficients = True
                elif reading_coefficients and ':' in line and line.startswith(' '):
                    # Đọc coefficient
                    parts = line.split(':')
                    if len(parts) == 2:
                        key = parts[0].strip()
                        try:
                            value = float(parts[1].strip())
                            model_data['coefficients'][key] = value
                        except:
                            pass
                elif reading_coefficients and not line.startswith(' '):
                    reading_coefficients = False

        if model_data['coefficients'] and model_data['intercept'] is not None:
            model_data['feature_columns'] = features_info['feature_cols']

            # Tạo coef_array theo đúng thứ tự features
            model_data['coef_array'] = np.array([
                model_data['coefficients'][col]
                for col in model_data['feature_columns']
            ])

            print("✅ Đã load model từ JSON/TXT thành công!")
            return model_data

        return None

    except Exception as e:
        print(f"❌ Lỗi khi load model từ JSON: {e}")
        import traceback
        traceback.print_exc()
        return None


# Tải model
print("\n" + "=" * 80)
print("ĐANG TẢI MODEL...")
print("=" * 80)

# Thử load từ PySpark trước, nếu không được thì dùng JSON
try:
    current_model = load_model_from_pyspark()
    if current_model:
        print("✅ Đã sử dụng PySpark model")
except:
    print("⚠️ Không thể load PySpark model, chuyển sang JSON...")
    current_model = None

if not current_model:
    current_model = load_model_from_json()
    if current_model:
        print("✅ Đã sử dụng JSON/TXT model")

if current_model:
    print(f"✅ Đã tải model: {current_model_name}")
    print(f"  - Normalization: {current_model['info'].get('normalization', 'NONE')}")
    print(f"  - R² Score: {current_model['info'].get('r2', 'Unknown')}")
    print(f"  - Số features: {len(current_model['feature_columns'])}")
    print(f"  - Intercept: {current_model['intercept']:.4f}")
    print(f"\nFeatures:")
    for i, col in enumerate(current_model['feature_columns'], 1):
        print(f"  {i}. {col}")
else:
    print("❌ KHÔNG THỂ TẢI MODEL!")
    print("Vui lòng chạy script huấn luyện (create_model.py) trước.")

print("=" * 80)


@app.route('/')
def home():
    return render_template('index.html',
                           fuel_types=list(fuel_type_mapping.keys()),
                           model_name=current_model_name,
                           model_info=current_model.get('info', {}) if current_model else {})


@app.route('/predict', methods=['POST'])
def predict():
    global current_model, current_model_name

    try:
        if not current_model:
            return jsonify({
                'error': 'Model chưa được tải. Vui lòng huấn luyện model trước.'
            }), 500

        # Lấy dữ liệu từ form
        data = request.get_json()

        engine_size = float(data['engine_size'])
        cylinders = float(data['cylinders'])
        fc_city = float(data['fc_city'])
        fc_hwy = float(data['fc_hwy'])
        fc_comb_l = float(data['fc_comb_l'])
        fc_comb_mpg = float(data['fc_comb_mpg'])
        fuel_type = data['fuel_type']

        # Kiểm tra fuel type
        if fuel_type not in fuel_type_mapping:
            return jsonify({
                'error': f'Fuel Type không hợp lệ: {fuel_type}'
            }), 400

        fuel_type_index = fuel_type_mapping[fuel_type]

        # Tạo features dictionary
        features_dict = {
            "Engine Size(L)": engine_size,
            "Cylinders": cylinders,
            "Fuel Consumption City (L/100 km)": fc_city,
            "Fuel Consumption Hwy (L/100 km)": fc_hwy,
            "Fuel Consumption Comb (L/100 km)": fc_comb_l,
            "Fuel Consumption Comb (mpg)": fc_comb_mpg,
            "Fuel Type_indexed": fuel_type_index
        }

        # Tạo vector features theo đúng thứ tự từ model
        features = np.array([
            features_dict.get(col, 0.0)
            for col in current_model['feature_columns']
        ])

        # Dự đoán: y = intercept + sum(coef_i * x_i)
        predicted_co2 = current_model['intercept'] + np.dot(current_model['coef_array'], features)

        # Tính contribution của từng feature
        contributions = {}
        for i, col in enumerate(current_model['feature_columns']):
            contributions[col] = {
                'coefficient': float(current_model['coef_array'][i]),
                'value': float(features[i]),
                'contribution': float(current_model['coef_array'][i] * features[i])
            }

        # Lưu vào lịch sử
        history = load_history()
        history_entry = {
            'id': len(history) + 1,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'input': {
                'engine_size': engine_size,
                'cylinders': int(cylinders),
                'fc_city': fc_city,
                'fc_hwy': fc_hwy,
                'fc_comb_l': fc_comb_l,
                'fc_comb_mpg': fc_comb_mpg,
                'fuel_type': fuel_type
            },
            'prediction': round(float(predicted_co2), 2),
            'model_info': {
                'normalization': current_model['info'].get('normalization', 'NONE'),
                'r2': current_model['info'].get('r2', 'Unknown'),
                'model_name': current_model_name
            }
        }
        history.append(history_entry)
        save_history(history)

        return jsonify({
            'success': True,
            'prediction': round(float(predicted_co2), 2),
            'input_data': {
                'engine_size': engine_size,
                'cylinders': int(cylinders),
                'fc_city': fc_city,
                'fc_hwy': fc_hwy,
                'fc_comb_l': fc_comb_l,
                'fc_comb_mpg': fc_comb_mpg,
                'fuel_type': fuel_type
            },
            'contributions': contributions,
            'intercept': float(current_model['intercept']),
            'model_info': {
                **current_model['info'],
                'model_name': current_model_name
            }
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            'error': str(e)
        }), 500


@app.route('/model-info')
def get_model_info():
    return jsonify({
        'model_loaded': current_model is not None,
        'current_model': current_model_name,
        'model_info': current_model.get('info', {}) if current_model else {},
        'fuel_types': list(fuel_type_mapping.keys()),
        'features': current_model['feature_columns'] if current_model else [],
        'coefficients': current_model['coefficients'] if current_model else {},
        'intercept': float(current_model['intercept']) if current_model else None
    })


@app.route('/history')
def history_page():
    """Trang hiển thị lịch sử dự đoán"""
    history = load_history()
    # Đảo ngược để hiển thị mới nhất trước
    history.reverse()
    return render_template('history.html',
                           history=history,
                           model_info=current_model.get('info', {}) if current_model else {},
                           current_model_name=current_model_name)


@app.route('/api/history')
def get_history():
    """API lấy lịch sử dự đoán"""
    history = load_history()
    history.reverse()
    return jsonify({
        'success': True,
        'count': len(history),
        'history': history
    })


@app.route('/api/history/clear', methods=['POST'])
def clear_history():
    """Xóa toàn bộ lịch sử"""
    save_history([])
    return jsonify({
        'success': True,
        'message': 'Đã xóa toàn bộ lịch sử'
    })


@app.route('/api/history/delete/<int:history_id>', methods=['DELETE'])
def delete_history_item(history_id):
    """Xóa một item trong lịch sử"""
    history = load_history()
    history = [h for h in history if h['id'] != history_id]
    save_history(history)
    return jsonify({
        'success': True,
        'message': f'Đã xóa dự đoán #{history_id}'
    })


@app.route('/download/history/csv')
def download_history_csv():
    """Tải lịch sử dưới dạng CSV"""
    history = load_history()

    if not history:
        return jsonify({'error': 'Không có dữ liệu lịch sử'}), 404

    # Tạo file CSV
    csv_file = 'history_export.csv'
    with open(csv_file, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)

        # Header
        writer.writerow([
            'ID', 'Timestamp', 'Engine Size', 'Cylinders',
            'FC City', 'FC Hwy', 'FC Comb (L)', 'FC Comb (mpg)',
            'Fuel Type', 'Predicted CO2', 'Model', 'R² Score'
        ])

        # Data
        for entry in history:
            writer.writerow([
                entry['id'],
                entry['timestamp'],
                entry['input']['engine_size'],
                entry['input']['cylinders'],
                entry['input']['fc_city'],
                entry['input']['fc_hwy'],
                entry['input']['fc_comb_l'],
                entry['input']['fc_comb_mpg'],
                entry['input']['fuel_type'],
                entry['prediction'],
                entry['model_info'].get('normalization', 'NONE'),
                entry['model_info'].get('r2', 'Unknown')
            ])

    return send_file(
        csv_file,
        mimetype='text/csv',
        as_attachment=True,
        download_name=f'co2_predictions_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
    )


@app.route('/download/history/json')
def download_history_json():
    """Tải lịch sử dưới dạng JSON"""
    history = load_history()

    if not history:
        return jsonify({'error': 'Không có dữ liệu lịch sử'}), 404

    # Tạo file JSON
    json_file = 'history_export.json'
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump({
            'export_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'total_predictions': len(history),
            'predictions': history
        }, f, ensure_ascii=False, indent=2)

    return send_file(
        json_file,
        mimetype='application/json',
        as_attachment=True,
        download_name=f'co2_predictions_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
    )


if __name__ == '__main__':
    print("\n" + "=" * 80)
    print(" " * 25 + "CO2 PREDICTION WEB APPLICATION")
    print("=" * 80)
    print(f"\n✅ Server starting...")
    print(f"✅ Current model: {current_model_name if current_model else 'Not loaded'}")
    if current_model:
        print(f"  - Normalization: {current_model['info'].get('normalization', 'NONE')}")
        print(f"  - R² Score: {current_model['info'].get('r2', 'N/A')}")
        print(f"  - Features: {len(current_model['feature_columns'])}")
        print(f"  - Intercept: {current_model['intercept']:.4f}")
    print(f"✅ Available fuel types: {list(fuel_type_mapping.keys())}")
    print(f"\n🌐 Open browser: http://127.0.0.1:5000")
    print("=" * 80 + "\n")

    app.run(debug=True, host='0.0.0.0', port=5000)