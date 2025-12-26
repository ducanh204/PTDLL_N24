# from pyspark.sql import SparkSession
# from pyspark.sql.functions import col
# from pyspark.ml.feature import StringIndexer, VectorAssembler
# from pyspark.ml.regression import LinearRegression, LinearRegressionModel
# from pyspark.ml.evaluation import RegressionEvaluator
# from pyspark.ml import Pipeline, PipelineModel
# import csv
# import random
# import os
#
# # Khởi tạo Spark Session
# spark = SparkSession.builder \
#     .appName("CO2 Linear Regression with Fuel Type") \
#     .config("spark.driver.memory", "4g") \
#     .config("spark.sql.execution.arrow.pyspark.enabled", "false") \
#     .getOrCreate()
#
# spark.sparkContext.setLogLevel("ERROR")
#
# # Đọc dữ liệu đã cleaned
# print("=" * 80)
# print("ĐỌC DỮ LIỆU ĐÃ XỬ LÝ")
# print("=" * 80)
#
# df = spark.read.csv("CO2_cleaned.csv", header=True, inferSchema=True)
# print(f"Số dòng: {df.count()}")
# print(f"Số cột: {len(df.columns)}")
# df.show(5)
#
# # Kiểm tra cột Fuel Type
# print("\n" + "=" * 80)
# print("PHÂN TÍCH CỘT FUEL TYPE")
# print("=" * 80)
# fuel_types = df.select("Fuel Type").distinct().collect()
# print(f"Các loại nhiên liệu: {[row['Fuel Type'] for row in fuel_types]}")
#
# # Chuyển Fuel Type thành số
# print("\nChuyển đổi Fuel Type sang dạng số...")
# indexer = StringIndexer(inputCol="Fuel Type", outputCol="Fuel_Type_Index", handleInvalid="keep")
# indexer_model = indexer.fit(df)
# df = indexer_model.transform(df)
#
# # Hiển thị mapping
# print("\nMapping Fuel Type -> Index:")
# mapping_df = df.select("Fuel Type", "Fuel_Type_Index").distinct().orderBy("Fuel_Type_Index")
# mapping_df.show()
#
# # Lưu mapping để sử dụng khi dự đoán
# fuel_type_mapping = {row['Fuel Type']: row['Fuel_Type_Index'] for row in mapping_df.collect()}
# print(f"\nMapping dictionary: {fuel_type_mapping}")
#
# # Lưu mapping vào file
# with open("fuel_type_mapping.csv", 'w', newline='', encoding='utf-8') as f:
#     writer = csv.writer(f)
#     writer.writerow(['Fuel_Type', 'Index'])
#     for fuel_type, index in sorted(fuel_type_mapping.items(), key=lambda x: x[1]):
#         writer.writerow([fuel_type, index])
# print("✅ Đã lưu mapping vào: fuel_type_mapping.csv")
#
# # Chọn features cho mô hình
# feature_cols = ["Engine_Size", "Cylinders", "FC_City", "FC_Hwy",
#                 "FC_Comb_L", "FC_Comb_mpg", "Fuel_Type_Index"]
# target_col = "CO2"
#
# print("\n" + "=" * 80)
# print("CHUẨN BỊ DỮ LIỆU CHO MÔ HÌNH")
# print("=" * 80)
# print(f"Features: {feature_cols}")
# print(f"Target: {target_col}")
#
# # Tạo features vector
# assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
# df_model = assembler.transform(df)
#
# # Cache để tăng tốc
# df_model = df_model.cache()
#
# # Kết quả huấn luyện 10 lần
# results = []
# best_model = None
# best_r2 = -float('inf')
# best_seed = None
#
# print("\n" + "=" * 80)
# print("HUẤN LUYỆN MÔ HÌNH 10 LẦN")
# print("=" * 80)
#
# for i in range(10):
#     # Mỗi lần chia dữ liệu ở vị trí khác nhau (seed khác nhau)
#     seed = random.randint(1, 10000)
#     train_data, test_data = df_model.randomSplit([0.8, 0.2], seed=seed)
#
#     train_count = train_data.count()
#     test_count = test_data.count()
#
#     print(f"\n--- Lần {i + 1} (Seed: {seed}) ---")
#     print(f"Dữ liệu train: {train_count} dòng")
#     print(f"Dữ liệu test: {test_count} dòng")
#
#     # Huấn luyện mô hình
#     lr = LinearRegression(featuresCol="features", labelCol=target_col,
#                           maxIter=10, regParam=0.3, elasticNetParam=0.8)
#
#     model = lr.fit(train_data)
#
#     # Dự đoán
#     predictions = model.transform(test_data)
#
#     # Đánh giá
#     evaluator_rmse = RegressionEvaluator(labelCol=target_col, predictionCol="prediction", metricName="rmse")
#     evaluator_r2 = RegressionEvaluator(labelCol=target_col, predictionCol="prediction", metricName="r2")
#     evaluator_mae = RegressionEvaluator(labelCol=target_col, predictionCol="prediction", metricName="mae")
#
#     rmse = evaluator_rmse.evaluate(predictions)
#     r2 = evaluator_r2.evaluate(predictions)
#     mae = evaluator_mae.evaluate(predictions)
#
#     print(f"RMSE: {rmse:.4f}")
#     print(f"R²: {r2:.4f}")
#     print(f"MAE: {mae:.4f}")
#
#     # Lưu mô hình tốt nhất (R² cao nhất)
#     if r2 > best_r2:
#         best_r2 = r2
#         best_model = model
#         best_seed = seed
#         print(f"⭐ Đây là mô hình tốt nhất hiện tại! (R² = {r2:.4f})")
#
#     # Lưu kết quả
#     results.append({
#         'run': i + 1,
#         'seed': seed,
#         'train_size': train_count,
#         'test_size': test_count,
#         'rmse': rmse,
#         'r2': r2,
#         'mae': mae,
#         'intercept': model.intercept,
#         'coefficients': model.coefficients.toArray().tolist()
#     })
#
# # Lưu kết quả vào CSV
# print("\n" + "=" * 80)
# print("LƯU KẾT QUẢ")
# print("=" * 80)
#
# output_file = "CO2_regression_results.csv"
# with open(output_file, 'w', newline='', encoding='utf-8') as f:
#     writer = csv.writer(f)
#
#     # Header
#     header = ['Run', 'Seed', 'Train_Size', 'Test_Size', 'RMSE', 'R2', 'MAE', 'Intercept']
#     header += [f'Coef_{col}' for col in feature_cols]
#     writer.writerow(header)
#
#     # Data
#     for result in results:
#         row = [
#             result['run'],
#             result['seed'],
#             result['train_size'],
#             result['test_size'],
#             result['rmse'],
#             result['r2'],
#             result['mae'],
#             result['intercept']
#         ]
#         row += result['coefficients']
#         writer.writerow(row)
#
# print(f"✅ Đã lưu kết quả vào: {output_file}")
#
# # Tính trung bình các metrics
# avg_rmse = sum(r['rmse'] for r in results) / len(results)
# avg_r2 = sum(r['r2'] for r in results) / len(results)
# avg_mae = sum(r['mae'] for r in results) / len(results)
#
# print("\n" + "=" * 80)
# print("THỐNG KÊ TRUNG BÌNH")
# print("=" * 80)
# print(f"RMSE trung bình: {avg_rmse:.4f}")
# print(f"R² trung bình: {avg_r2:.4f}")
# print(f"MAE trung bình: {avg_mae:.4f}")
#
# # Lưu mô hình tốt nhất
# print("\n" + "=" * 80)
# print("LƯU MÔ HÌNH TỐT NHẤT")
# print("=" * 80)
#
# model_path = "best_co2_model"
# if os.path.exists(model_path):
#     import shutil
#
#     shutil.rmtree(model_path)
#
# best_model.write().overwrite().save(model_path)
# print(f"✅ Đã lưu mô hình tốt nhất vào: {model_path}")
# print(f"   - Seed: {best_seed}")
# print(f"   - R² Score: {best_r2:.4f}")
# print(f"   - Intercept: {best_model.intercept:.4f}")
# print(f"   - Coefficients: {best_model.coefficients.toArray()}")
#
# # Lưu thông tin mô hình tốt nhất
# with open("best_model_info.txt", 'w', encoding='utf-8') as f:
#     f.write("THÔNG TIN MÔ HÌNH TỐT NHẤT\n")
#     f.write("=" * 80 + "\n")
#     f.write(f"Seed: {best_seed}\n")
#     f.write(f"R² Score: {best_r2:.4f}\n")
#     f.write(f"Intercept: {best_model.intercept:.4f}\n")
#     f.write(f"\nCoefficients:\n")
#     for i, col in enumerate(feature_cols):
#         f.write(f"  {col}: {best_model.coefficients[i]:.6f}\n")
#
# print("✅ Đã lưu thông tin mô hình: best_model_info.txt")
#
# # Lưu pipeline hoàn chỉnh (bao gồm indexer và assembler)
# print("\n" + "=" * 80)
# print("LƯU PIPELINE HOÀN CHỈNH")
# print("=" * 80)
#
# # Tạo pipeline với indexer, assembler và model tốt nhất
# pipeline = Pipeline(stages=[indexer_model, assembler, best_model])
# pipeline_model = PipelineModel(stages=[indexer_model, assembler, best_model])
#
# pipeline_path = "best_co2_pipeline"
# if os.path.exists(pipeline_path):
#     import shutil
#
#     shutil.rmtree(pipeline_path)
#
# pipeline_model.write().overwrite().save(pipeline_path)
# print(f"✅ Đã lưu pipeline hoàn chỉnh vào: {pipeline_path}")
#
# # Chức năng dự đoán từ bàn phím (không dùng Spark để tránh lỗi)
# print("\n" + "=" * 80)
# print("DỰ ĐOÁN CO2 EMISSIONS (SỬ DỤNG MÔ HÌNH TỐT NHẤT)")
# # print("=" * 80)
# print("\nNhập thông tin xe để dự đoán lượng CO2 phát thải:")
# print(f"Các loại nhiên liệu có sẵn: {list(fuel_type_mapping.keys())}")
#
# try:
#     engine_size = float(input("\nEngine Size (L): "))
#     cylinders = int(input("Cylinders: "))
#     fc_city = float(input("Fuel Consumption City (L/100 km): "))
#     fc_hwy = float(input("Fuel Consumption Hwy (L/100 km): "))
#     fc_comb_l = float(input("Fuel Consumption Comb (L/100 km): "))
#     fc_comb_mpg = float(input("Fuel Consumption Comb (mpg): "))
#     fuel_type = input("Fuel Type (X, Z, D, E, N): ").strip().upper()
#
#     # Kiểm tra fuel type hợp lệ
#     if fuel_type not in fuel_type_mapping:
#         print(f"⚠️ Fuel Type không hợp lệ! Vui lòng chọn từ: {list(fuel_type_mapping.keys())}")
#     else:
#         fuel_type_index = fuel_type_mapping[fuel_type]
#
#         # Dự đoán bằng công thức (không dùng Spark)
#         # y = intercept + coef1*x1 + coef2*x2 + ...
#         coefficients = best_model.coefficients.toArray()
#         intercept = best_model.intercept
#
#         features_values = [engine_size, cylinders, fc_city, fc_hwy, fc_comb_l, fc_comb_mpg, fuel_type_index]
#
#         predicted_co2 = intercept
#         for i, value in enumerate(features_values):
#             predicted_co2 += coefficients[i] * value
#
#         print("\n" + "=" * 80)
#         print("KẾT QUẢ DỰ ĐOÁN")
#         print("=" * 80)
#         print(f"Thông tin xe:")
#         print(f"  - Engine Size: {engine_size} L")
#         print(f"  - Cylinders: {cylinders}")
#         print(f"  - FC City: {fc_city} L/100km")
#         print(f"  - FC Hwy: {fc_hwy} L/100km")
#         print(f"  - FC Comb: {fc_comb_l} L/100km")
#         print(f"  - FC Comb: {fc_comb_mpg} mpg")
#         print(f"  - Fuel Type: {fuel_type} (Index: {fuel_type_index})")
#         print(f"\n🎯 Dự đoán CO2 Emissions: {predicted_co2:.2f} g/km")
#
#         # Lưu kết quả dự đoán
#         with open("prediction_result.csv", 'w', newline='', encoding='utf-8') as f:
#             writer = csv.writer(f)
#             writer.writerow(['Engine_Size', 'Cylinders', 'FC_City', 'FC_Hwy',
#                              'FC_Comb_L', 'FC_Comb_mpg', 'Fuel_Type', 'Predicted_CO2'])
#             writer.writerow([engine_size, cylinders, fc_city, fc_hwy,
#                              fc_comb_l, fc_comb_mpg, fuel_type, predicted_co2])
#         print("\n✅ Đã lưu kết quả dự đoán vào: prediction_result.csv")
#
# except ValueError as e:
#     print(f"⚠️ Lỗi nhập liệu: {e}")
# except Exception as e:
#     print(f"⚠️ Lỗi: {e}")
#
# print("\n" + "=" * 80)
# print("✅ HOÀN THÀNH!")
# print("=" * 80)
# print(f"📁 Kết quả huấn luyện: {output_file}")
# print(f"📁 Mô hình tốt nhất: {model_path}")
# print(f"📁 Pipeline hoàn chỉnh: {pipeline_path}")
# print(f"📁 Mapping Fuel Type: fuel_type_mapping.csv")
# print(f"📁 Thông tin mô hình: best_model_info.txt")
# print("=" * 80)
#
# # Giải phóng cache
# df_model.unpersist()
# spark.stop()