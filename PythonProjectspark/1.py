# from pyspark.sql import SparkSession
# from pyspark.sql.functions import col, count, when, isnan
# from pyspark.sql.types import NumericType, DoubleType, StringType
# from pyspark.sql.functions import col, min, max, variance, stddev, desc, mean
# from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
# from pyspark.ml import Pipeline
# import os
# import shutil
# import csv
#
# spark = SparkSession.builder \
#     .appName("Data Preprocessing - Optimized") \
#     .config("spark.sql.execution.arrow.pyspark.enabled", "false") \
#     .config("spark.driver.memory", "4g") \
#     .getOrCreate()
#
# spark.sparkContext.setLogLevel("ERROR")
#
# df = spark.read.csv(
#     "Co2.csv",
#     header=True,
#     inferSchema=True
# )
#
# # Đổi tên cột cho ngắn gọn
#
# print("=" * 80)
# print("BƯỚC 1: ĐỌC DỮ LIỆU BAN ĐẦU")
# print("=" * 80)
# initial_count = df.count()
# print(f"Số dòng ban đầu: {initial_count}")
# print(f"Số cột ban đầu: {len(df.columns)}")
# # df.show(15, truncate=False)
# df.printSchema()
#
#
# def show_missing_summary_safe(df):
#     print("\n" + "=" * 80)
#     print("THỐNG KÊ GIÁ TRỊ KHUYẾT")
#     print("=" * 80)
#     total = df.count()
#
#     for field in df.schema.fields:
#         c = field.name
#
#         if isinstance(field.dataType, NumericType):
#             missing = df.filter(
#                 col(c).isNull() | isnan(col(c))
#             ).count()
#         else:
#             missing = df.filter(
#                 col(c).isNull()
#             ).count()
#
#         print(f"{c:40} | Missing: {missing:5d} | {missing / total * 100:.2f}%")
#
#
# show_missing_summary_safe(df)
#
#
# def remove_duplicates_and_report(df):
#     print("\n" + "=" * 80)
#     print("BƯỚC 2: XỬ LÝ DỮ LIỆU TRÙNG")
#     print("=" * 80)
#
#     total_before = df.count()
#     df_no_dup = df.dropDuplicates()
#     total_after = df_no_dup.count()
#
#     duplicated = total_before - total_after
#
#     print(f"Số dòng ban đầu       : {total_before}")
#     print(f"Số dòng bị trùng      : {duplicated}")
#     print(f"Số dòng sau xóa trùng : {total_after}")
#
#     if duplicated > 0:
#         print(f"⚠️  ĐÃ XÓA {duplicated} DÒNG TRÙNG!")
#
#     return df_no_dup
#
#
# df = remove_duplicates_and_report(df)
#
# # ============ BƯỚC 3: PHÂN LOẠI CÁC CỘT ============
# print("\n" + "=" * 80)
# print("BƯỚC 3: PHÂN LOẠI CÁC CỘT")
# print("=" * 80)
#
# numeric_cols = []
# categorical_cols = []
#
# for field in df.schema.fields:
#     if isinstance(field.dataType, NumericType):
#         numeric_cols.append(field.name)
#     elif isinstance(field.dataType, StringType):
#         categorical_cols.append(field.name)
#
# print(f"\n📊 Tổng số cột: {len(df.columns)}")
# print(f"📈 Cột số (Numeric): {len(numeric_cols)}")
# print(f"   → {', '.join(numeric_cols)}")
# print(f"📝 Cột phân loại (Categorical): {len(categorical_cols)}")
# print(f"   → {', '.join(categorical_cols)}")
#
# count_before = df.count()
#
# # Đếm dòng có ít nhất 1 NULL - cách đơn giản
# count_without_null = df.dropna().count()
# rows_with_null = count_before - count_without_null
#
# print(f"Số dòng có ít nhất 1 NULL: {rows_with_null} ({rows_with_null / count_before * 100:.1f}%)")
#
# # Xóa dòng có NULL
# df_clean = df.dropna()
# count_after = df_clean.count()
#
# print(f"Số dòng sau xóa NULL: {count_after}")
# if count_before - count_after > 0:
#     print(f"⚠️  ĐÃ XÓA {count_before - count_after} DÒNG")
# else:
#     print(f"✅ Không có dòng nào bị NULL")
#
# # ============ BƯỚC 5: ONE-HOT ENCODING (TỐI ƯU) ============
# print("\n" + "=" * 80)
# print("BƯỚC 5: ONE-HOT ENCODING - PHIÊN BẢN TỐI ƯU")
# print("=" * 80)
#
# if len(categorical_cols) > 0:
#     print(f"\n🔄 Đang áp dụng One-Hot Encoding cho {len(categorical_cols)} cột...")
#
#     # Kiểm tra số lượng unique values
#     for cat_col in categorical_cols:
#         unique_count = df_clean.select(cat_col).distinct().count()
#         print(f"   - {cat_col}: {unique_count} giá trị unique")
#
#     # Tạo StringIndexer và OneHotEncoder
#     indexers = []
#     encoders = []
#     indexed_cols = []
#     encoded_cols = []
#
#     for cat_col in categorical_cols:
#         # StringIndexer
#         indexer = StringIndexer(
#             inputCol=cat_col,
#             outputCol=f"{cat_col}_indexed",
#             handleInvalid="keep"
#         )
#         indexers.append(indexer)
#         indexed_cols.append(f"{cat_col}_indexed")
#
#         # OneHotEncoder
#         encoder = OneHotEncoder(
#             inputCols=[f"{cat_col}_indexed"],
#             outputCols=[f"{cat_col}_vec"],
#             dropLast=False
#         )
#         encoders.append(encoder)
#         encoded_cols.append(f"{cat_col}_vec")
#
#     # VectorAssembler để gộp tất cả
#     assembler = VectorAssembler(
#         inputCols=numeric_cols + encoded_cols,
#         outputCol="features"
#     )
#
#     # Pipeline
#     pipeline = Pipeline(stages=indexers + encoders + [assembler])
#
#     print("\n⏳ Đang fit pipeline...")
#     model = pipeline.fit(df_clean)
#
#     print("⏳ Đang transform dữ liệu...")
#     df_final = model.transform(df_clean)
#
#     # Chọn các cột cần thiết (giữ cột gốc + features vector)
#     df_final = df_final.select(df_clean.columns + ["features"])
#
#     print(f"\n✅ Đã hoàn thành One-Hot Encoding!")
#     print(f"✅ Dữ liệu được lưu trong cột 'features' (vector)")
#
# else:
#     print("ℹ️  Không có cột categorical")
#
#     # Vẫn tạo features vector từ numeric columns
#     assembler = VectorAssembler(
#         inputCols=numeric_cols,
#         outputCol="features"
#     )
#     df_final = assembler.transform(df_clean)
#
# df_final = df_final.cache()
# final_count = df_final.count()
#
# # ============ TÓM TẮT ============
# print("\n" + "=" * 80)
# print("📊 TÓM TẮT BIẾN ĐỔI DỮ LIỆU")
# print("=" * 80)
# print(f"Dữ liệu ban đầu           : {initial_count} dòng, {len(df.columns)} cột")
# print(f"Sau xóa duplicate         : {count_before} dòng (mất {initial_count - count_before})")
# print(f"Sau xóa NULL              : {count_after} dòng (mất {count_before - count_after})")
# print(f"Sau One-Hot Encoding      : {final_count} dòng")
# print(f"\n🎯 DỮ LIỆU CUỐI           : {final_count} dòng")
# print(
#     f"📉 Tổng mất dòng          : {initial_count - final_count} ({(initial_count - final_count) / initial_count * 100:.1f}%)")
# print(f"✅ Features được lưu trong cột 'features' (vector format)")
# print("=" * 80)
#
#
# # ============ LƯU FILE ============
# def save_single_csv(df, output_dir, output_file, include_vector=False):
#     print("\n" + "=" * 80)
#     print("LƯU FILE")
#     print("=" * 80)
#
#     if not include_vector:
#         # Không lưu cột vector (quá lớn)
#         cols_to_save = [c for c in df.columns if not c.endswith('_vec')
#                         and not c.endswith('_indexed')
#                         and c != 'features']
#         df_save = df.select(cols_to_save)
#     else:
#         df_save = df
#
#     df_save.coalesce(1).write \
#         .mode("overwrite") \
#         .option("header", True) \
#         .csv(output_dir)
#
#     for file in os.listdir(output_dir):
#         if file.endswith(".csv"):
#             src = os.path.join(output_dir, file)
#             dst = output_file
#
#             if os.path.exists(dst):
#                 os.remove(dst)
#
#             shutil.move(src, dst)
#             break
#
#     shutil.rmtree(output_dir)
#
#     print(f"✅ Đã lưu: {output_file}")
#     print(f"   Số dòng: {df_save.count()}, Số cột: {len(df_save.columns)}")
#
#
# # Lưu dữ liệu đã cleaned (không bao gồm vector)
# save_single_csv(
#     df_final,
#     output_dir="temp_csv",
#     output_file="CO2_cleaned.csv",
#     include_vector=False
# )
#
# # ============ TÍNH TOÁN THỐNG KÊ CHỈ CHO CÁC CỘT GỐC ============
# print("\n" + "=" * 80)
# print("TÍNH TOÁN THỐNG KÊ")
# print("=" * 80)
#
# # Chỉ tính thống kê cho cột numeric gốc
# print(f"Đang tính thống kê cho {len(numeric_cols)} cột số...")
#
# agg_exprs = []
# for c in numeric_cols:
#     agg_exprs += [
#         min(c).alias(f"{c}_min"),
#         max(c).alias(f"{c}_max"),
#         mean(c).alias(f"{c}_mean"),
#         variance(c).alias(f"{c}_var"),
#         stddev(c).alias(f"{c}_std")
#     ]
#
# print("⏳ Đang tính min/max/mean/var/std...")
# agg_vals = df_final.agg(*agg_exprs).collect()[0].asDict()
#
# stats = {}
#
# for c in numeric_cols:
#     print(f"  Xử lý cột: {c}")
#
#     # Quartiles
#     q1, q2, q3 = df_final.approxQuantile(c, [0.25, 0.5, 0.75], 0.05)
#
#     # Mode
#     mode_result = (
#         df_final.groupBy(c)
#         .count()
#         .orderBy(desc("count"))
#         .first()
#     )
#     mode = mode_result[0] if mode_result else None
#
#     stats[c] = {
#         "count": float(final_count),
#         "mean": float(agg_vals[f"{c}_mean"]) if agg_vals[f"{c}_mean"] is not None else None,
#         "min": float(agg_vals[f"{c}_min"]) if agg_vals[f"{c}_min"] is not None else None,
#         "max": float(agg_vals[f"{c}_max"]) if agg_vals[f"{c}_max"] is not None else None,
#         "median": float(q2) if q2 is not None else None,
#         "mode": float(mode) if mode is not None else None,
#         "Q1": float(q1) if q1 is not None else None,
#         "Q2": float(q2) if q2 is not None else None,
#         "Q3": float(q3) if q3 is not None else None,
#         "IQR": float(q3 - q1) if (q3 is not None and q1 is not None) else None,
#         "variance": float(agg_vals[f"{c}_var"]) if agg_vals[f"{c}_var"] is not None else None,
#         "stdev": float(agg_vals[f"{c}_std"]) if agg_vals[f"{c}_std"] is not None else None
#     }
#
# # ============ IN BẢNG THỐNG KÊ ============
# print("\n" + "=" * 100)
# print("BẢNG THỐNG KÊ MÔ TẢ")
# print("=" * 100)
#
# stat_names = ["count", "mean", "min", "max", "median", "mode", "Q1", "Q2", "Q3", "IQR", "variance", "stdev"]
#
# header = f"{'Statistic':<15}"
# for c in numeric_cols:
#     header += f"{c[:18]:<20}"
# print(header)
# header_len = len(header) if len(header) < 200 else 200
# print("-" * header_len)
#
# for stat in stat_names:
#     row = f"{stat:<15}"
#     for c in numeric_cols:
#         value = stats[c][stat]
#         if value is None:
#             row += f"{'None':<20}"
#         else:
#             row += f"{value:<20.4f}"
#     print(row)
#
# print("=" * 100)
#
# # ============ LƯU KẾT QUẢ THỐNG KÊ ============
# print("\n===== LƯU KẾT QUẢ THỐNG KÊ =====")
#
# output_file = "CO2_statistics.csv"
#
# with open(output_file, 'w', newline='', encoding='utf-8') as f:
#     writer = csv.writer(f)
#     writer.writerow(['Statistic'] + numeric_cols)
#
#     for stat in stat_names:
#         row = [stat]
#         for c in numeric_cols:
#             value = stats[c][stat]
#             row.append(value if value is not None else '')
#         writer.writerow(row)
#
# print(f"✅ Đã lưu bảng thống kê vào: {output_file}")
# print(f"📊 Số cột được phân tích: {len(numeric_cols)}")
# print(f"📈 Số chỉ số thống kê: {len(stat_names)}")
#
# # ============ THỐNG KÊ CATEGORICAL ============
# if len(categorical_cols) > 0:
#     print("\n" + "=" * 80)
#     print("THỐNG KÊ CÁC CỘT CATEGORICAL")
#     print("=" * 80)
#
#     cat_stats = {}
#
#     for cat_col in categorical_cols:
#         print(f"\nCột: {cat_col}")
#
#         freq_df = df_final.groupBy(cat_col).count().orderBy(desc("count"))
#
#         total = freq_df.agg({"count": "sum"}).collect()[0][0]
#         top_values = freq_df.limit(5).collect()
#
#         print(f"  Top 5 giá trị phổ biến:")
#         for row in top_values:
#             value = row[cat_col]
#             count = row['count']
#             pct = count / total * 100
#             print(f"    - {value}: {count} ({pct:.1f}%)")
#
#         cat_stats[cat_col] = {
#             'unique_count': freq_df.count(),
#             'top_value': top_values[0][cat_col] if top_values else None,
#             'top_count': top_values[0]['count'] if top_values else None
#         }
#
#     # Lưu categorical stats
#     with open("CO2_categorical_stats.csv", 'w', newline='', encoding='utf-8') as f:
#         writer = csv.writer(f)
#         writer.writerow(['Column', 'Unique_Values', 'Most_Common', 'Most_Common_Count'])
#
#         for cat_col, stats_dict in cat_stats.items():
#             writer.writerow([
#                 cat_col,
#                 stats_dict['unique_count'],
#                 stats_dict['top_value'],
#                 stats_dict['top_count']
#             ])
#     print(f"\n✅ Đã lưu thống kê categorical: CO2_categorical_stats.csv")
#
# print("\n" + "=" * 80)
# print("✅ HOÀN THÀNH TẤT CẢ XỬ LÝ!")
# print("=" * 80)
# print(f"📁 File dữ liệu đã xử lý: CO2_cleaned.csv")
# print(f"📁 File thống kê số: CO2_statistics.csv")
# if len(categorical_cols) > 0:
#     print(f"📁 File thống kê categorical: CO2_categorical_stats.csv")
# print(f"💡 Features vector có trong DataFrame (cột 'features')")
#
#
# spark.stop()