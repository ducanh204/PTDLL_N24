import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import warnings

warnings.filterwarnings('ignore')

# =========================
# 1. Đọc dữ liệu
# =========================
print("=" * 80)
print("Dang doc du lieu...")
print("=" * 80)
df = pd.read_csv("CO2_cleaned.csv")

# Lấy các cột số
num_cols = df.select_dtypes(include="number").columns.tolist()

# Cột CO2 (target)
target = "CO2 Emissions(g/km)"

print(f"So cot so: {len(num_cols)}")
print(f"Cac cot: {num_cols}")
print()

# =========================
# 2. Thiết lập trang trí chung
# =========================
sns.set_theme(
    style="whitegrid",
    palette="husl",
    rc={
        "figure.figsize": (10, 6),
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "font.family": "sans-serif"
    }
)

# Màu sắc đẹp
colors_palette = plt.cm.tab10(np.linspace(0, 1, 10))

# =========================
# 3. HISTOGRAM - Từng cột riêng biệt
# =========================
print("=" * 80)
print("DANG TAO HISTOGRAM CHO TUNG COT...")
print("=" * 80)

for idx, col in enumerate(num_cols):
    fig, ax = plt.subplots(figsize=(10, 6))

    # Vẽ histogram
    data_col = df[col].dropna()
    n, bins, patches = ax.hist(
        data_col,
        bins=25,
        alpha=0.7,
        edgecolor='black',
        linewidth=1.5
    )

    # Thêm gradient màu cho histogram
    for i, patch in enumerate(patches):
        patch.set_facecolor(plt.cm.viridis(i / len(patches)))

    # Thêm đường trung bình
    mean_val = data_col.mean()
    ax.axvline(mean_val, color='orange', linestyle='--', linewidth=2.5,
               label=f'Mean: {mean_val:.2f}')

    # Thêm đường median
    median_val = data_col.median()
    ax.axvline(median_val, color='green', linestyle='-.', linewidth=2.5,
               label=f'Median: {median_val:.2f}')

    # Trang trí
    ax.set_title(f"Histogram: {col}", fontweight='bold', fontsize=16, pad=15)
    ax.set_xlabel(col, fontweight='bold', fontsize=12)
    ax.set_ylabel('Tan suat', fontweight='bold', fontsize=12)
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)

    # Thêm thống kê text box
    stats_text = f'n={len(data_col)}\nStd={data_col.std():.2f}\nMin={data_col.min():.2f}\nMax={data_col.max():.2f}'
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
            verticalalignment='top', horizontalalignment='left',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7),
            fontsize=10, fontweight='bold')

    plt.tight_layout()
    filename = f'histogram_{col.replace("/", "_").replace(" ", "_").replace("(", "").replace(")", "")}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Luu: {filename}")

print("Hoan thanh Histogram!\n")

# =========================
# 4. BOXPLOT - Từng cột riêng biệt
# =========================
print("=" * 80)
print("DANG TAO BOXPLOT CHO TUNG COT...")
print("=" * 80)

for idx, col in enumerate(num_cols):
    fig, ax = plt.subplots(figsize=(12, 6))

    data_col = df[col].dropna()

    # Vẽ boxplot ngang
    bp = ax.boxplot(
        [data_col],
        vert=False,
        patch_artist=True,
        notch=True,
        showmeans=True,
        meanprops=dict(marker='D', markerfacecolor='red', markersize=10,
                       markeredgecolor='black', linewidth=1.5),
        medianprops=dict(color='darkgreen', linewidth=2.5),
        boxprops=dict(facecolor=colors_palette[idx % 10], alpha=0.7, linewidth=2),
        whiskerprops=dict(linewidth=2),
        capprops=dict(linewidth=2),
        flierprops=dict(marker='o', markerfacecolor='red', markersize=8,
                        alpha=0.5, markeredgecolor='black')
    )

    # Thêm violin plot overlay
    parts = ax.violinplot(
        [data_col],
        vert=False,
        widths=0.7,
        showmeans=False,
        showmedians=False
    )
    for pc in parts['bodies']:
        pc.set_facecolor(colors_palette[idx % 10])
        pc.set_alpha(0.3)
        pc.set_edgecolor('black')
        pc.set_linewidth(1.5)

    # Trang trí
    ax.set_title(f"Boxplot: {col}", fontweight='bold', fontsize=16, pad=15)
    ax.set_xlabel(col, fontweight='bold', fontsize=12)
    ax.set_yticks([])
    ax.grid(True, alpha=0.3, axis='x')

    # Thêm thống kê
    q1 = data_col.quantile(0.25)
    q3 = data_col.quantile(0.75)
    iqr = q3 - q1
    outliers = len(data_col[(data_col < q1 - 1.5 * iqr) | (data_col > q3 + 1.5 * iqr)])
    stats_text = f'Q1 = {q1:.2f}\nMedian = {data_col.median():.2f}\nQ3 = {q3:.2f}\nIQR = {iqr:.2f}\nOutliers = {outliers}'
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
            verticalalignment='top', horizontalalignment='left',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7),
            fontsize=10, fontweight='bold')

    plt.tight_layout()
    filename = f'boxplot_{col.replace("/", "_").replace(" ", "_").replace("(", "").replace(")", "")}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Luu: {filename}")

print("Hoan thanh Boxplot!\n")

# =========================
# 5. SCATTER PLOT - Từng cột vs CO2
# =========================
print("=" * 80)
print("DANG TAO SCATTER PLOT: Moi cot vs CO2 Emissions...")
print("=" * 80)

# Loại bỏ cột target khỏi danh sách
scatter_cols = [col for col in num_cols if col != target]

for idx, col in enumerate(scatter_cols):
    fig, ax = plt.subplots(figsize=(10, 7))

    x = df[col].dropna()
    y = df[target][df[col].notna()]

    # Tính correlation
    corr = df[col].corr(df[target])

    # Vẽ scatter plot
    scatter = ax.scatter(
        x,
        y,
        c=y,
        s=100,
        alpha=0.6,
        cmap='RdYlGn_r',
        edgecolors='black',
        linewidth=1
    )

    # Thêm regression line
    if len(x) > 1:
        z = np.polyfit(x, y, 1)
        p = np.poly1d(z)
        x_line = np.linspace(x.min(), x.max(), 100)
        ax.plot(x_line, p(x_line), "r--", linewidth=3,
                label=f'y={z[0]:.2f}x+{z[1]:.2f}')

        # Tính R-squared
        y_pred = p(x)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0

    # Trang trí
    ax.set_title(f"Scatter: {col} vs {target}", fontweight='bold', fontsize=16, pad=15)
    ax.set_xlabel(col, fontweight='bold', fontsize=12)
    ax.set_ylabel(target, fontweight='bold', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)

    # Thêm colorbar
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('CO2 Level', fontweight='bold')

    # Thêm correlation text
    if abs(corr) > 0.7:
        corr_color = 'green'
        strength = 'Manh'
    elif abs(corr) > 0.4:
        corr_color = 'orange'
        strength = 'Trung binh'
    else:
        corr_color = 'red'
        strength = 'Yeu'

    if len(x) > 1:
        corr_text = f'Correlation: {corr:.3f}\nR-squared: {r_squared:.3f}\nMuc do: {strength}'
    else:
        corr_text = f'Correlation: {corr:.3f}\nMuc do: {strength}'

    ax.text(0.05, 0.95, corr_text, transform=ax.transAxes,
            verticalalignment='top', horizontalalignment='left',
            bbox=dict(boxstyle='round', facecolor=corr_color, alpha=0.3),
            fontsize=11, fontweight='bold')

    plt.tight_layout()
    filename = f'scatter_{col.replace("/", "_").replace(" ", "_").replace("(", "").replace(")", "")}_vs_CO2.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  {col}: correlation = {corr:.4f} ({strength}) -> Luu: {filename}")

print("Hoan thanh Scatter Plot!\n")

# =========================
# 6. HEATMAP TƯƠNG QUAN
# =========================
print("=" * 80)
print("DANG TAO HEATMAP TUONG QUAN...")
print("=" * 80)

# Tính ma trận tương quan
corr_matrix = df[num_cols].corr()

# Vẽ heatmap FULL (không mask)
fig, ax = plt.subplots(figsize=(14, 12))

sns.heatmap(
    corr_matrix,
    annot=True,
    fmt=".3f",
    cmap='RdYlGn',
    center=0,
    square=True,
    linewidths=2,
    cbar_kws={
        "shrink": 0.8,
        "label": "Correlation Coefficient"
    },
    vmin=-1,
    vmax=1,
    annot_kws={"fontsize": 10, "fontweight": "bold"},
    ax=ax
)

# Trang trí
ax.set_title('HEATMAP: MA TRAN TUONG QUAN GIUA CAC BIEN',
             fontsize=18, fontweight='bold', pad=20)
ax.tick_params(axis='x', rotation=45, labelsize=11)
ax.tick_params(axis='y', rotation=0, labelsize=11)

# Highlight cột CO2
if target in num_cols:
    target_idx = num_cols.index(target)
    ax.add_patch(plt.Rectangle((target_idx, 0), 1, len(num_cols),
                               fill=False, edgecolor='red', linewidth=4))
    ax.add_patch(plt.Rectangle((0, target_idx), len(num_cols), 1,
                               fill=False, edgecolor='red', linewidth=4))

plt.tight_layout()
plt.savefig('heatmap_correlation.png', dpi=300, bbox_inches='tight')
plt.close()
print("  Luu: heatmap_correlation.png")
print("Hoan thanh Heatmap!\n")

# =========================
# 7. CORRELATION RANKING
# =========================
print("=" * 80)
print("DANG TAO BIEU DO XEP HANG TUONG QUAN...")
print("=" * 80)

fig, ax = plt.subplots(figsize=(12, 8))

# Lấy correlation với CO2 (trừ chính nó)
corr_with_target = df[num_cols].corrwith(df[target]).sort_values()
corr_ranking = corr_with_target[corr_with_target.index != target]

# Màu sắc dựa trên độ mạnh
colors_ranking = []
for x in corr_ranking.values:
    if abs(x) >= 0.9:
        colors_ranking.append('#27ae60')  # Xanh lá - Rất mạnh
    elif abs(x) >= 0.7:
        colors_ranking.append('#f39c12')  # Cam - Mạnh
    elif abs(x) >= 0.5:
        colors_ranking.append('#3498db')  # Xanh dương - Trung bình
    else:
        colors_ranking.append('#95a5a6')  # Xám - Yếu

# Vẽ bar chart
bars = ax.barh(range(len(corr_ranking)), corr_ranking.values,
               color=colors_ranking, edgecolor='black', linewidth=2)

# Trang trí
ax.set_yticks(range(len(corr_ranking)))
ax.set_yticklabels(corr_ranking.index, fontsize=11, fontweight='bold')
ax.set_xlabel('He so tuong quan voi CO2 Emissions', fontweight='bold', fontsize=13)
ax.set_title('XEP HANG: MUC DO ANH HUONG DEN CO2 EMISSIONS',
             fontweight='bold', fontsize=16, pad=20)
ax.axvline(x=0, color='black', linewidth=2)
ax.axvline(x=0.9, color='green', linestyle='--', linewidth=2, alpha=0.5, label='Rat manh (>=0.9)')
ax.axvline(x=0.7, color='orange', linestyle='--', linewidth=2, alpha=0.5, label='Manh (>=0.7)')
ax.axvline(x=0.5, color='blue', linestyle='--', linewidth=2, alpha=0.5, label='Trung binh (>=0.5)')
ax.axvline(x=-0.9, color='green', linestyle='--', linewidth=2, alpha=0.5)
ax.axvline(x=-0.7, color='orange', linestyle='--', linewidth=2, alpha=0.5)
ax.axvline(x=-0.5, color='blue', linestyle='--', linewidth=2, alpha=0.5)
ax.legend(loc='best', fontsize=10)
ax.grid(True, alpha=0.3, axis='x')

# Thêm giá trị lên bar
for i, (bar, val) in enumerate(zip(bars, corr_ranking.values)):
    x_pos = val + (0.05 if val > 0 else -0.05)
    ha = 'left' if val > 0 else 'right'
    ax.text(x_pos, bar.get_y() + bar.get_height() / 2, f'{val:.3f}',
            ha=ha, va='center', fontweight='bold', fontsize=10)

plt.tight_layout()
plt.savefig('correlation_ranking.png', dpi=300, bbox_inches='tight')
plt.close()
print("  Luu: correlation_ranking.png")
print("Hoan thanh Ranking!\n")

# =========================
# 8. BÁO CÁO TỔNG KẾT
# =========================
print("=" * 80)
print("BAO CAO TONG KET")
print("=" * 80)
print()

print("THONG KE MO TA CO BAN:")
print("-" * 80)
print(df[num_cols].describe())
print()

print("TUONG QUAN VOI CO2 EMISSIONS (Xep hang):")
print("-" * 80)
corr_with_target_sorted = df[num_cols].corrwith(df[target]).sort_values(ascending=False)
for i, (col, corr_val) in enumerate(corr_with_target_sorted.items(), 1):
    if col != target:
        if abs(corr_val) >= 0.9:
            strength = "RAT MANH"
        elif abs(corr_val) >= 0.7:
            strength = "MANH"
        elif abs(corr_val) >= 0.5:
            strength = "TRUNG BINH"
        else:
            strength = "YEU"
        print(f"{i:2d}. {col:45s}: {corr_val:7.4f}  ({strength})")
print()

print("CAC FILE DA LUU:")
print("-" * 80)
print(f"  - {len(num_cols)} file histogram")
print(f"  - {len(num_cols)} file boxplot")
print(f"  - {len(scatter_cols)} file scatter plot")
print("  - 1 file heatmap_correlation.png")
print("  - 1 file correlation_ranking.png")
print(f"\nTONG CONG: {len(num_cols) * 2 + len(scatter_cols) + 2} file PNG")
print()

print("=" * 80)
print("HOAN THANH TAT CA PHAN TICH!")
print("=" * 80)