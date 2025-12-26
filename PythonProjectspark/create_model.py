from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, count, when, isnan, stddev,
    min as spark_min,
    max as spark_max,
    mean as spark_mean
)
from pyspark.sql.types import NumericType, StringType
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator
import csv
import random
import os
import shutil
import json
import numpy as np

# ============================================================================
# KHỞI TẠO SPARK SESSION
# ============================================================================
spark = SparkSession.builder \
    .appName("CO2 Prediction - No Normalization") \
    .config("spark.sql.execution.arrow.pyspark.enabled", "false") \
    .config("spark.driver.memory", "4g") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

print("=" * 100)
print(" " * 30 + "CO2 EMISSION PREDICTION SYSTEM")
print("=" * 100)

# ============================================================================
# BƯỚC 1: ĐỌC DỮ LIỆU
# ============================================================================
print("\n" + "=" * 100)
print("BƯỚC 1: ĐỌC DỮ LIỆU BAN ĐẦU")
print("=" * 100)

df = spark.read.csv("Co2.csv", header=True, inferSchema=True)
initial_count = df.count()
initial_cols = len(df.columns)

print(f"✓ Số dòng ban đầu: {initial_count}")
print(f"✓ Số cột ban đầu: {initial_cols}")
print(f"\nSchema:")
df.printSchema()

# ============================================================================
# BƯỚC 2: PHÂN TÍCH DỮ LIỆU KHUYẾT
# ============================================================================
print("\n" + "=" * 100)
print("BƯỚC 2: PHÂN TÍCH DỮ LIỆU KHUYẾT")
print("=" * 100)

total = df.count()
missing_info = []

for field in df.schema.fields:
    c = field.name
    if isinstance(field.dataType, NumericType):
        missing = df.filter(col(c).isNull() | isnan(col(c))).count()
    else:
        missing = df.filter(col(c).isNull()).count()

    missing_pct = (missing / total * 100) if total > 0 else 0
    missing_info.append((c, missing, missing_pct))
    print(f"{c:40} | Missing: {missing:5d} ({missing_pct:5.2f}%)")

# ============================================================================
# BƯỚC 3: XÓA TRÙNG LẶP
# ============================================================================
print("\n" + "=" * 100)
print("BƯỚC 3: XỬ LÝ DỮ LIỆU TRÙNG LẶP")
print("=" * 100)

before_dedup = df.count()
df = df.dropDuplicates()
after_dedup = df.count()
duplicates = before_dedup - after_dedup

print(f"Số dòng trước khi xóa trùng: {before_dedup}")
print(f"Số dòng trùng lặp: {duplicates}")
print(f"Số dòng sau khi xóa trùng: {after_dedup}")

if duplicates > 0:
    print(f"⚠️ ĐÃ XÓA {duplicates} DÒNG TRÙNG!")
else:
    print(f"✓ Không có dòng trùng lặp")

# ============================================================================
# BƯỚC 4: PHÂN LOẠI CỘT
# ============================================================================
print("\n" + "=" * 100)
print("BƯỚC 4: PHÂN LOẠI CÁC CỘT")
print("=" * 100)

numeric_cols = []
categorical_cols = []

for field in df.schema.fields:
    if isinstance(field.dataType, NumericType):
        numeric_cols.append(field.name)
    elif isinstance(field.dataType, StringType):
        categorical_cols.append(field.name)

print(f"\n📊 Tổng số cột: {len(df.columns)}")
print(f"📈 Cột số (Numeric): {len(numeric_cols)}")
print(f"   → {', '.join(numeric_cols)}")
print(f"📝 Cột phân loại (Categorical): {len(categorical_cols)}")
print(f"   → {', '.join(categorical_cols)}")

# ============================================================================
# BƯỚC 5: XÓA DÒNG CÓ GIÁ TRỊ NULL
# ============================================================================
print("\n" + "=" * 100)
print("BƯỚC 5: XỬ LÝ GIÁ TRỊ NULL")
print("=" * 100)

before_null = df.count()
df_clean = df.dropna()
after_null = df_clean.count()
null_removed = before_null - after_null

print(f"Số dòng trước khi xóa NULL: {before_null}")
print(f"Số dòng có NULL: {null_removed} ({null_removed / before_null * 100:.1f}%)")
print(f"Số dòng sau khi xóa NULL: {after_null}")

if null_removed > 0:
    print(f"⚠️ ĐÃ XÓA {null_removed} DÒNG")
else:
    print(f"✓ Không có dòng NULL")

# ============================================================================
# BƯỚC 6: XỬ LÝ CATEGORICAL COLUMNS (CHỈ FUEL TYPE)
# ============================================================================
print("\n" + "=" * 100)
print("BƯỚC 6: XỬ LÝ CÁC CỘT CATEGORICAL")
print("=" * 100)

indexed_cols = []
categorical_mappings = {}

# Tìm cột Fuel Type
fuel_type_col = None
for cat_col in categorical_cols:
    if "Fuel Type" in cat_col or "Fuel" in cat_col:
        fuel_type_col = cat_col
        break

if fuel_type_col:
    print(f"\n🔄 Chỉ xử lý cột: {fuel_type_col}")

    unique_count = df_clean.select(fuel_type_col).distinct().count()
    print(f"   - {fuel_type_col}: {unique_count} giá trị unique")

    indexer = StringIndexer(
        inputCol=fuel_type_col,
        outputCol=f"{fuel_type_col}_indexed",
        handleInvalid="keep"
    )
    indexer_model = indexer.fit(df_clean)
    df_clean = indexer_model.transform(df_clean)

    indexed_cols.append(f"{fuel_type_col}_indexed")

    # Lưu mapping
    mapping_df = df_clean.select(fuel_type_col, f"{fuel_type_col}_indexed").distinct().orderBy(
        f"{fuel_type_col}_indexed")
    categorical_mappings[fuel_type_col] = {
        row[fuel_type_col]: float(row[f"{fuel_type_col}_indexed"])
        for row in mapping_df.collect()
    }

    print(f"\n✓ Đã chuyển đổi {fuel_type_col} sang dạng số")
    print(f"\nMapping {fuel_type_col}:")
    for key, val in sorted(categorical_mappings[fuel_type_col].items(), key=lambda x: x[1]):
        print(f"   {key} → {val}")

    # Lưu mapping vào file JSON
    with open("fuel_type_mapping.json", 'w', encoding='utf-8') as f:
        json.dump(categorical_mappings, f, indent=2, ensure_ascii=False)
    print(f"\n✓ Đã lưu mapping vào: fuel_type_mapping.json")
else:
    print("\n⚠️ Không tìm thấy cột Fuel Type!")

# XÓA CÁC CỘT CATEGORICAL KHÁC
cols_to_drop = [col for col in categorical_cols if col != fuel_type_col]
if cols_to_drop:
    print(f"\n🗑️ Loại bỏ các cột categorical khác: {', '.join(cols_to_drop)}")
    df_clean = df_clean.drop(*cols_to_drop)

# ============================================================================
# BƯỚC 7: CHUẨN BỊ FEATURES CHO MÔ HÌNH
# ============================================================================
print("\n" + "=" * 100)
print("BƯỚC 7: CHUẨN BỊ FEATURES CHO MÔ HÌNH")
print("=" * 100)

# Tự động tìm cột target
target_col = None
for col_name in df_clean.columns:
    if "CO2" in col_name and "Emission" in col_name:
        target_col = col_name
        break

if target_col is None:
    print("⚠️ KHÔNG TÌM THẤY CỘT TARGET!")
    print("Các cột có sẵn:", df_clean.columns)
    spark.stop()
    exit(1)

print(f"\n✓ Đã phát hiện cột target: {target_col}")

# Định nghĩa features
feature_cols = numeric_cols.copy()
if indexed_cols:
    feature_cols.extend(indexed_cols)

# Loại bỏ target
if target_col in feature_cols:
    feature_cols.remove(target_col)

print(f"\nFeatures được sử dụng ({len(feature_cols)} cột):")
for i, col_name in enumerate(feature_cols, 1):
    print(f"  {i}. {col_name}")
print(f"\nTarget: {target_col}")

# Tạo features vector (KHÔNG CHUẨN HÓA)
assembler = VectorAssembler(inputCols=feature_cols, outputCol="features", handleInvalid="skip")
df_final = assembler.transform(df_clean)

print(f"\n✓ Đã tạo features vector (KHÔNG chuẩn hóa)")

# Lưu thông tin features
features_info = {
    'feature_cols': feature_cols,
    'categorical_mappings': categorical_mappings
}

with open('features_info.json', 'w', encoding='utf-8') as f:
    json.dump(features_info, f, indent=2, ensure_ascii=False)

print(f"✓ Đã lưu thông tin features: features_info.json")

# Cache để tăng tốc
df_final = df_final.cache()
final_count = df_final.count()

print(f"\n✓ Dữ liệu cuối cùng: {final_count} dòng")

# Kiểm tra NULL
nan_check = df_final.filter(col("features").isNull()).count()

if nan_check > 0:
    print(f"\n⚠️ CẢNH BÁO: {nan_check} dòng có giá trị NULL sau xử lý!")
    print(f"   Đang xóa các dòng này...")
    df_final = df_final.filter(col("features").isNotNull())
    final_count = df_final.count()
    print(f"   Dữ liệu còn lại: {final_count} dòng")
else:
    print(f"✓ Không có giá trị NULL")

# ============================================================================
# BƯỚC 8: LƯU DỮ LIỆU ĐÃ XỬ LÝ
# ============================================================================
print("\n" + "=" * 100)
print("BƯỚC 8: LƯU DỮ LIỆU ĐÃ XỬ LÝ")
print("=" * 100)

cols_to_save = [c for c in df_clean.columns]
df_save = df_final.select(cols_to_save)

output_dir = "temp_csv"
output_file = "CO2_cleaned.csv"

df_save.coalesce(1).write.mode("overwrite").option("header", True).csv(output_dir)

for file in os.listdir(output_dir):
    if file.endswith(".csv"):
        src = os.path.join(output_dir, file)
        if os.path.exists(output_file):
            os.remove(output_file)
        shutil.move(src, output_file)
        break

shutil.rmtree(output_dir)

print(f"✓ Đã lưu: {output_file}")
print(f"  Số dòng: {df_save.count()}, Số cột: {len(df_save.columns)}")

# ============================================================================
# BƯỚC 9: HUẤN LUYỆN MÔ HÌNH 10 LẦN
# ============================================================================
print("\n" + "=" * 100)
print("BƯỚC 9: HUẤN LUYỆN MÔ HÌNH LINEAR REGRESSION")
print("=" * 100)

results = []
best_model = None
best_r2 = -float('inf')
best_seed = None

print(f"\n🚀 Bắt đầu huấn luyện 10 lần (KHÔNG chuẩn hóa)...\n")

for i in range(10):
    seed = random.randint(1, 10000)
    train_data, test_data = df_final.randomSplit([0.8, 0.2], seed=seed)

    train_count = train_data.count()
    test_count = test_data.count()

    print(f"--- Lần {i + 1}/10 (Seed: {seed}) ---")
    print(f"Train: {train_count} dòng | Test: {test_count} dòng")

    lr = LinearRegression(
        featuresCol="features",
        labelCol=target_col,
        maxIter=100,
        regParam=0.1,
        elasticNetParam=0.5
    )

    model = lr.fit(train_data)
    predictions = model.transform(test_data)

    evaluator_rmse = RegressionEvaluator(labelCol=target_col, predictionCol="prediction", metricName="rmse")
    evaluator_r2 = RegressionEvaluator(labelCol=target_col, predictionCol="prediction", metricName="r2")
    evaluator_mae = RegressionEvaluator(labelCol=target_col, predictionCol="prediction", metricName="mae")

    rmse = evaluator_rmse.evaluate(predictions)
    r2 = evaluator_r2.evaluate(predictions)
    mae = evaluator_mae.evaluate(predictions)

    print(f"RMSE: {rmse:.4f} | R²: {r2:.4f} | MAE: {mae:.4f}")

    if r2 > best_r2:
        best_r2 = r2
        best_model = model
        best_seed = seed
        print(f"⭐ MÔ HÌNH TỐT NHẤT HIỆN TẠI! (R² = {r2:.4f})")

    print()

    results.append({
        'run': i + 1,
        'seed': seed,
        'train_size': train_count,
        'test_size': test_count,
        'rmse': rmse,
        'r2': r2,
        'mae': mae,
        'intercept': model.intercept,
        'coefficients': model.coefficients.toArray().tolist()
    })

# ============================================================================
# BƯỚC 10: LƯU KẾT QUẢ HUẤN LUYỆN (CẢI TIẾN)
# ============================================================================
print("=" * 100)
print("BƯỚC 10: LƯU KẾT QUẢ HUẤN LUYỆN")
print("=" * 100)

results_file = "CO2_regression_results.csv"

# Tính toán thống kê
rmse_values = [r['rmse'] for r in results]
r2_values = [r['r2'] for r in results]
mae_values = [r['mae'] for r in results]
intercept_values = [r['intercept'] for r in results]

avg_rmse = np.mean(rmse_values)
std_rmse = np.std(rmse_values, ddof=1)
avg_r2 = np.mean(r2_values)
std_r2 = np.std(r2_values, ddof=1)
avg_mae = np.mean(mae_values)
std_mae = np.std(mae_values, ddof=1)
avg_intercept = np.mean(intercept_values)
std_intercept = np.std(intercept_values, ddof=1)

# Tính trung bình và std cho từng coefficient
coef_arrays = [np.array(r['coefficients']) for r in results]
avg_coefs = np.mean(coef_arrays, axis=0)
std_coefs = np.std(coef_arrays, axis=0, ddof=1)

with open(results_file, 'w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)

    # Header
    header = ['Run', 'Seed', 'Train_Size', 'Test_Size', 'RMSE', 'R2', 'MAE', 'Intercept']
    header += [f'Coef_{col}' for col in feature_cols]
    writer.writerow(header)

    # Data rows (làm tròn 4 chữ số)
    for result in results:
        row = [
            result['run'],
            result['seed'],
            result['train_size'],
            result['test_size'],
            f"{result['rmse']:.4f}",
            f"{result['r2']:.4f}",
            f"{result['mae']:.4f}",
            f"{result['intercept']:.4f}"
        ]
        row += [f"{coef:.4f}" for coef in result['coefficients']]
        writer.writerow(row)

    # Dòng trống
    writer.writerow([])

    # Dòng Average
    avg_row = ['Average', '', '', '',
               f"{avg_rmse:.4f}",
               f"{avg_r2:.4f}",
               f"{avg_mae:.4f}",
               f"{avg_intercept:.4f}"]
    avg_row += [f"{coef:.4f}" for coef in avg_coefs]
    writer.writerow(avg_row)

    # Dòng Std Dev
    std_row = ['Std Dev', '', '', '',
               f"{std_rmse:.4f}",
               f"{std_r2:.4f}",
               f"{std_mae:.4f}",
               f"{std_intercept:.4f}"]
    std_row += [f"{coef:.4f}" for coef in std_coefs]
    writer.writerow(std_row)

    # Dòng trống
    writer.writerow([])

    # Dòng Avg ± Std
    avgstd_row = ['Avg ± Std', '', '', '',
                  f"{avg_rmse:.4f} ± {std_rmse:.4f}",
                  f"{avg_r2:.4f} ± {std_r2:.4f}",
                  f"{avg_mae:.4f} ± {std_mae:.4f}",
                  f"{avg_intercept:.4f} ± {std_intercept:.4f}"]
    avgstd_row += [f"{avg:.4f} ± {std:.4f}" for avg, std in zip(avg_coefs, std_coefs)]
    writer.writerow(avgstd_row)

print(f"✓ Đã lưu kết quả 10 lần huấn luyện: {results_file}")

print(f"\n📊 THỐNG KÊ TRUNG BÌNH ± ĐỘ LỆCH CHUẨN:")
print(f"   RMSE: {avg_rmse:.4f} ± {std_rmse:.4f}")
print(f"   R²: {avg_r2:.4f} ± {std_r2:.4f}")
print(f"   MAE: {avg_mae:.4f} ± {std_mae:.4f}")
print(f"   Intercept: {avg_intercept:.4f} ± {std_intercept:.4f}")

# ============================================================================
# BƯỚC 11: LƯU MÔ HÌNH TỐT NHẤT
# ============================================================================
print("\n" + "=" * 100)
print("BƯỚC 11: LƯU MÔ HÌNH TỐT NHẤT")
print("=" * 100)

model_path = "best_co2_model"
if os.path.exists(model_path):
    shutil.rmtree(model_path)

best_model.write().overwrite().save(model_path)

print(f"✓ Đã lưu mô hình tốt nhất: {model_path}")
print(f"   Seed: {best_seed}")
print(f"   R² Score: {best_r2:.4f}")
print(f"   Intercept: {best_model.intercept:.4f}")

# Lưu thông tin chi tiết
info_file = "best_model_info.txt"
with open(info_file, 'w', encoding='utf-8') as f:
    f.write("THÔNG TIN MÔ HÌNH TỐT NHẤT\n")
    f.write("=" * 80 + "\n")
    f.write(f"Normalization: NONE (Không chuẩn hóa)\n")
    f.write(f"Seed: {best_seed}\n")
    f.write(f"R² Score: {best_r2:.4f}\n")
    f.write(f"Intercept: {best_model.intercept:.4f}\n")
    f.write(f"\nCoefficients:\n")
    for i, col_name in enumerate(feature_cols):
        f.write(f"  {col_name}: {best_model.coefficients[i]:.6f}\n")

    f.write(f"\nAverage Metrics ± Std Dev (10 runs):\n")
    f.write(f"  RMSE: {avg_rmse:.4f} ± {std_rmse:.4f}\n")
    f.write(f"  R²: {avg_r2:.4f} ± {std_r2:.4f}\n")
    f.write(f"  MAE: {avg_mae:.4f} ± {std_mae:.4f}\n")

print(f"✓ Đã lưu thông tin mô hình: {info_file}")

# ============================================================================
# BƯỚC 12: DỰ ĐOÁN
# ============================================================================
print("\n" + "=" * 100)
print("BƯỚC 12: DỰ ĐOÁN CO2 EMISSIONS")
print("=" * 100)

print("\n🎯 Nhập thông tin xe để dự đoán lượng CO2 phát thải:")

# Hiển thị thông tin categorical
if categorical_mappings:
    print("\n📋 Thông tin Fuel Type:")
    for cat_col, mapping in categorical_mappings.items():
        print(f"\n{cat_col} - Các giá trị có sẵn:")
        for key in sorted(mapping.keys()):
            print(f"   - {key}")

try:
    # Thu thập input
    input_values = {}
    raw_inputs = {}

    print("\n" + "=" * 50)
    for col_name in feature_cols:
        if col_name.endswith('_indexed'):
            original_col = col_name.replace('_indexed', '')
            mapping = categorical_mappings.get(original_col, {})

            if mapping:
                value = input(f"{original_col}: ").strip()

                # Tìm giá trị matching (case-insensitive)
                matched = None
                for v in mapping.keys():
                    if v.upper() == value.upper():
                        matched = v
                        break

                if matched and matched in mapping:
                    input_values[col_name] = mapping[matched]
                    raw_inputs[col_name] = matched
                else:
                    print(f"⚠️ Giá trị không hợp lệ cho {original_col}!")
                    raise ValueError(f"Invalid {original_col}")
        else:
            value = float(input(f"{col_name}: "))
            input_values[col_name] = value
            raw_inputs[col_name] = value

    # Tạo features vector
    features_values = [input_values[col_name] for col_name in feature_cols]

    print("\n" + "=" * 100)
    print("THÔNG TIN INPUT")
    print("=" * 100)
    print("\n📊 Giá trị đã nhập:")
    for i, col_name in enumerate(feature_cols):
        print(f"   {col_name}: {raw_inputs[col_name]}")

    # DỰ ĐOÁN (KHÔNG CHUẨN HÓA)
    coefficients = best_model.coefficients.toArray()
    intercept = best_model.intercept

    print("\n" + "=" * 100)
    print("CHI TIẾT TÍNH TOÁN DỰ ĐOÁN")
    print("=" * 100)
    print(f"\nIntercept: {intercept:.6f}")

    predicted_co2 = intercept
    print("\nĐóng góp của từng feature:")
    for i, (col_name, value) in enumerate(zip(feature_cols, features_values)):
        contribution = coefficients[i] * value
        predicted_co2 += contribution
        print(f"   {col_name}: {coefficients[i]:.6f} × {value:.6f} = {contribution:.6f}")

    print("\n" + "=" * 100)
    print("KẾT QUẢ DỰ ĐOÁN")
    print("=" * 100)
    print(f"\n🎯 Dự đoán CO2 Emissions: {predicted_co2:.2f} g/km")

    # Kiểm tra tính hợp lý
    if predicted_co2 < 0:
        print("\n⚠️ CẢNH BÁO: Kết quả âm!")
        print("   Nguyên nhân có thể:")
        print("   - Input nằm ngoài phạm vi training data")
        print("   - Mô hình chưa tốt với dữ liệu này")
    elif predicted_co2 > 500:
        print("\n⚠️ CẢNH BÁO: Kết quả cao bất thường (>500 g/km)")
    else:
        print("\n✓ Kết quả nằm trong phạm vi hợp lý (0-500 g/km)")

    # So sánh với phạm vi trong training data
    target_stats = df_final.agg(
        spark_min(col(target_col)).alias("min_target"),
        spark_max(col(target_col)).alias("max_target"),
        spark_mean(col(target_col)).alias("mean_target")
    ).first()

    print(f"\n📊 Tham khảo từ training data:")
    print(f"   Min CO2: {target_stats['min_target']:.2f} g/km")
    print(f"   Max CO2: {target_stats['max_target']:.2f} g/km")
    print(f"   Mean CO2: {target_stats['mean_target']:.2f} g/km")

    # Lưu kết quả (làm tròn 4 chữ số)
    result_file = "prediction_result.csv"
    with open(result_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)

        writer.writerow(['Feature', 'Value', 'Coefficient', 'Contribution'])

        for i, col_name in enumerate(feature_cols):
            writer.writerow([
                col_name,
                f"{features_values[i]:.4f}" if isinstance(features_values[i], float) else raw_inputs[col_name],
                f"{coefficients[i]:.4f}",
                f"{coefficients[i] * features_values[i]:.4f}"
            ])

        writer.writerow([])
        writer.writerow(['Intercept', '', f"{intercept:.4f}", ''])
        writer.writerow(['Predicted CO2 (g/km)', '', f"{predicted_co2:.4f}", ''])

    print(f"\n✓ Đã lưu kết quả chi tiết: {result_file}")

except Exception as e:
    print(f"\n⚠️ LỖI: {e}")
    import traceback
    traceback.print_exc()

# ============================================================================
# TÓM TẮT CUỐI CÙNG
# ============================================================================
print("\n" + "=" * 100)
print("TÓM TẮT TOÀN BỘ QUÁ TRÌNH")
print("=" * 100)

print(f"\n📊 XỬ LÝ DỮ LIỆU:")
print(f"   Dữ liệu ban đầu: {initial_count} dòng, {initial_cols} cột")
print(f"   Sau xóa duplicate: {after_dedup} dòng (mất {duplicates})")
print(f"   Sau xóa NULL: {after_null} dòng (mất {null_removed})")
print(f"   Dữ liệu cuối cùng: {final_count} dòng")
print(f"   Tổng mất: {initial_count - final_count} dòng ({(initial_count - final_count) / initial_count * 100:.1f}%)")

print(f"\n🔧 CHUẨN HÓA:")
print(f"   Phương pháp: KHÔNG chuẩn hóa (giữ nguyên giá trị gốc)")

print(f"\n📈 MÔ HÌNH:")
print(f"   Loại: Linear Regression")
print(f"   Features: {len(feature_cols)} cột")
print(f"   Số lần huấn luyện: 10")
print(f"   R² tốt nhất: {best_r2:.4f}")
print(f"   R² trung bình: {avg_r2:.4f} ± {std_r2:.4f}")

print(f"\n📁 FILES ĐÃ LƯU:")
print(f"   ✓ {output_file} - Dữ liệu đã xử lý")
print(f"   ✓ features_info.json - Thông tin features")
print(f"   ✓ {results_file} - Kết quả 10 lần huấn luyện")
print(f"   ✓ {model_path}/ - Mô hình tốt nhất")
print(f"   ✓ {info_file} - Thông tin mô hình")
if categorical_mappings:
    print(f"   ✓ fuel_type_mapping.json - Mapping Fuel Type values")

print("\n💡 HƯỚNG DẪN SỬ DỤNG:")
print(f"   1. Mô hình KHÔNG sử dụng chuẩn hóa")
print(f"   2. Khi dự đoán, nhập trực tiếp giá trị gốc")
print(f"   3. Kết quả dự đoán được lưu chi tiết trong prediction_result.csv")
print(f"   4. File CSV có dòng Average và Std Dev để đánh giá độ ổn định")

print("\n" + "=" * 100)
print("✅ HOÀN THÀNH TẤT CẢ!")
print("=" * 100)

# Giải phóng bộ nhớ
df_final.unpersist()
spark.stop()