import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns

# 设置图表样式
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


# 1. 读取数据
print("="*80)
print("使用第4列和第6列作为特征X")
print("="*80)

data = pd.read_excel("data/Data_problem2.xlsx")

# 2. 确认列名（根据之前的输出）
print("所有列名（索引从0开始）:")
for i, col in enumerate(data.columns):
    print(f"  索引{i}: {col}")

# 3. 提取特征和目标


X = data.iloc[:, :-1]  # 选择第4列和第6列
y = data.iloc[:, -1]

print(f"\n使用的特征X:")
print(f"  特征1: {X.columns[0]} (索引{0})")
print(f"  特征2: {X.columns[1]} (索引{1})")
print(f"  目标变量: {y.name}")

print(f"\n数据形状:")
print(f"  X: {X.shape}")
print(f"  y: {y.shape}")

# 4. 查看特征统计
print("\n" + "="*80)
print("特征统计信息")
print("="*80)

print(f"\n{X.columns[0]}统计:")
print(f"  均值: {X.iloc[:, 0].mean():.4f}")
print(f"  标准差: {X.iloc[:, 0].std():.4f}")
print(f"  零值比例: {(X.iloc[:, 0] == 0).mean() * 100:.2f}%")
print(f"  范围: [{X.iloc[:, 0].min():.4f}, {X.iloc[:, 0].max():.4f}]")

print(f"\n{X.columns[1]}统计:")
print(f"  均值: {X.iloc[:, 1].mean():.4f}")
print(f"  标准差: {X.iloc[:, 1].std():.4f}")
print(f"  零值比例: {(X.iloc[:, 1] == 0).mean() * 100:.2f}%")
print(f"  范围: [{X.iloc[:, 1].min():.4f}, {X.iloc[:, 1].max():.4f}]")

print(f"\n目标变量{y.name}统计:")
print(f"  均值: {y.mean():.4f}")
print(f"  标准差: {y.std():.4f}")
print(f"  范围: [{y.min():.4f}, {y.max():.4f}]")
print(f"  变异系数: {y.std()/y.mean()*100:.2f}%")

# 5. 数据分割和标准化
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw)
X_test = scaler.transform(X_test_raw)

print(f"\n数据集分割:")
print(f"  训练集: {X_train.shape[0]} 个样本")
print(f"  测试集: {X_test.shape[0]} 个样本")

# 6. 训练SVR模型
print("\n" + "="*80)
print("训练SVR模型")
print("="*80)

# 使用之前找到的最优参数
svr_model = SVR(C=1.0, epsilon=0.02, kernel='rbf', gamma='scale')

print("训练模型...")
svr_model.fit(X_train, y_train)

# 预测
y_train_pred = svr_model.predict(X_train)
y_test_pred = svr_model.predict(X_test)

# 7. 性能评估
train_r2 = r2_score(y_train, y_train_pred)
test_r2 = r2_score(y_test, y_test_pred)
test_mae = mean_absolute_error(y_test, y_test_pred)
test_mse = mean_squared_error(y_test, y_test_pred)

print("\n模型性能:")
print(f"  训练R²: {train_r2:.4f}")
print(f"  测试R²: {test_r2:.4f}")
print(f"  测试MAE: {test_mae:.6f}")
print(f"  测试MSE: {test_mse:.6f}")
print(f"  过拟合差距: {train_r2 - test_r2:.4f}")

# 8. 残差分析
residuals = y_test - y_test_pred
absolute_percentage_error = np.abs(residuals / y_test) * 100

print(f"\n误差分析:")
print(f"  MAPE: {absolute_percentage_error.mean():.4f}%")
print(f"  残差均值: {residuals.mean():.6f}")
print(f"  残差标准差: {residuals.std():.6f}")

# 9. 可视化
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# 9.1 特征分布
ax1 = axes[0, 0]
ax1.hist(X.iloc[:, 0], bins=50, alpha=0.7, label=X.columns[0])
ax1.hist(X.iloc[:, 1], bins=50, alpha=0.7, label=X.columns[1])
ax1.set_xlabel('特征值')
ax1.set_ylabel('频数')
ax1.set_title('特征分布')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 9.2 特征散点图
ax2 = axes[0, 1]
scatter = ax2.scatter(X.iloc[:, 0], X.iloc[:, 1], c=y,
                     alpha=0.5, s=10, cmap='viridis')
ax2.set_xlabel(X.columns[0])
ax2.set_ylabel(X.columns[1])
ax2.set_title('特征散点图（颜色表示含水量）')
plt.colorbar(scatter, ax=ax2, label='含水量')
ax2.grid(True, alpha=0.3)

# 9.3 预测 vs 真实
ax3 = axes[0, 2]
ax3.scatter(y_test, y_test_pred, alpha=0.4, s=15)
ax3.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()],
         'r--', lw=2, label='完美预测')
ax3.set_xlabel('真实含水量')
ax3.set_ylabel('预测含水量')
ax3.set_title(f'预测 vs 真实 (R²={test_r2:.3f})')
ax3.legend()
ax3.grid(True, alpha=0.3)

# 9.4 残差分布
ax4 = axes[1, 0]
ax4.hist(residuals, bins=50, edgecolor='black', alpha=0.7)
ax4.axvline(x=0, color='r', linestyle='--', linewidth=2)
ax4.set_xlabel('残差')
ax4.set_ylabel('频数')
ax4.set_title('残差分布')
ax4.grid(True, alpha=0.3)

# 9.5 特征重要性（对于2D特征可以可视化）
ax5 = axes[1, 1]

# 创建网格数据用于可视化决策边界
x1_min, x1_max = X.iloc[:, 0].min(), X.iloc[:, 0].max()
x2_min, x2_max = X.iloc[:, 1].min(), X.iloc[:, 1].max()
xx1, xx2 = np.meshgrid(
    np.linspace(x1_min, x1_max, 50),
    np.linspace(x2_min, x2_max, 50)
)

# 标准化网格数据
grid_points = np.c_[xx1.ravel(), xx2.ravel()]
grid_points_scaled = scaler.transform(grid_points)

# 预测网格
Z = svr_model.predict(grid_points_scaled)
Z = Z.reshape(xx1.shape)

# 绘制决策边界
contour = ax5.contourf(xx1, xx2, Z, alpha=0.8, cmap='viridis')
scatter_plot = ax5.scatter(X.iloc[:, 0], X.iloc[:, 1], c=y,
                          alpha=0.6, s=5, edgecolors='k', cmap='viridis')
ax5.set_xlabel(X.columns[0])
ax5.set_ylabel(X.columns[1])
ax5.set_title('SVR决策边界')
plt.colorbar(scatter_plot, ax=ax5, label='含水量')
ax5.grid(True, alpha=0.3)

# # 9.6 模型性能总结
# ax6 = axes[1, 2]
# ax6.axis('off')
#
# summary_text = (
#     f"📊 2-FEATURE SVR MODEL SUMMARY\n"
#     f"──────────────────────────────\n"
#     f"• Features:\n"
#     f"  1. {X.columns[0]}\n"
#     f"  2. {X.columns[1]}\n\n"
#     f"• Model Parameters:\n"
#     f"  C = 1.0, ε = 0.02\n"
#     f"  kernel = rbf\n\n"
#     f"• Performance:\n"
#     f"  Test R² = {test_r2:.3f}\n"
#     f"  Test MAE = {test_mae:.4f}\n"
#     f"  MAPE = {absolute_percentage_error.mean():.2f}%\n"
#     f"  Overfitting = {train_r2 - test_r2:.3f}\n\n"
#     f"• Interpretation:\n"
#     f"  Using only {X.columns[0]} and {X.columns[1]},\n"
#     f"  the model explains {test_r2*100:.1f}% of variance.\n"
#     f"  Compared to 10-feature model (R²=0.483),\n"
#     f"  this is {test_r2/0.483*100:.1f}% as effective."
# )
#
# ax6.text(0.05, 0.95, summary_text, transform=ax6.transAxes,
#          verticalalignment='top', horizontalalignment='left',
#          fontsize=10, fontfamily='monospace',
#          bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8, pad=10))
#
plt.suptitle(f'SVR Model with {X.columns[0]} and {X.columns[1]}',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

# 10. 详细结果输出
print("\n" + "="*80)
print("详细分析")
print("="*80)

print(f"\n与10特征模型的比较:")
print(f"  10特征模型测试R²: 0.483")
print(f"  2特征模型测试R²: {test_r2:.3f}")
print(f"  性能保留比例: {test_r2/0.483*100:.1f}%")

print(f"\n不同误差容忍度的准确率:")
for tolerance in [0.005, 0.01, 0.02, 0.03, 0.05]:
    accuracy = np.mean(np.abs(residuals) < tolerance) * 100
    print(f"  误差<{tolerance}: {accuracy:.2f}%")

print(f"\n模型解释:")
if test_r2 > 0.4:
    print(f"  ✅ {X.columns[0]}和{X.columns[1]}是含水量预测的关键特征")
    print(f"  ✅ 仅用这两个特征就能达到{test_r2*100:.1f}%的解释力")
else:
    print(f"  ⚠️ 仅用{X.columns[0]}和{X.columns[1]}信息不足")
    print(f"  ⚠️ 建议增加更多特征以提高预测精度")

print("\n" + "="*80)
print("分析完成")
print("="*80)