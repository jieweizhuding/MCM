import joblib
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt

# 设置图表样式
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

data = pd.read_excel("../数据处理/Data_problem2.xlsx")

#  提取特征和目标
X = data.iloc[:, :-1] 
y = data.iloc[:, -1]

print(f"\n使用的特征X:")
print(f"  特征1: {X.columns[0]} (索引{0})")
print(f"  特征2: {X.columns[1]} (索引{1})")
print(f"  目标变量: {y.name}")

print(f"\n数据形状:")
print(f"  X: {X.shape}")
print(f"  y: {y.shape}")

#  查看特征统计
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

#  数据分割和标准化
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw)
X_test = scaler.transform(X_test_raw)

print(f"\n数据集分割:")
print(f"  训练集: {X_train.shape[0]} 个样本")
print(f"  测试集: {X_test.shape[0]} 个样本")

#  训练线性模型
model = LinearRegression()
model.fit(X_train, y_train)

# 预测
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

#  性能评估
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

#  残差分析
residuals = y_test - y_test_pred
absolute_percentage_error = np.abs(residuals / y_test) * 100

print(f"\n误差分析:")
print(f"  MAPE: {absolute_percentage_error.mean():.4f}%")
print(f"  残差均值: {residuals.mean():.6f}")
print(f"  残差标准差: {residuals.std():.6f}")

#  可视化
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

#  特征分布
ax1 = axes[0, 0]
ax1.hist(X.iloc[:, 0], bins=50, alpha=0.7, label=X.columns[0])
ax1.hist(X.iloc[:, 1], bins=50, alpha=0.7, label=X.columns[1])
ax1.set_xlabel('特征值')
ax1.set_ylabel('频数')
ax1.set_title('特征分布')
ax1.legend()
ax1.grid(True, alpha=0.3)

#  特征散点图
ax2 = axes[0, 1]
scatter = ax2.scatter(X.iloc[:, 0], X.iloc[:, 1], c=y,
                     alpha=0.5, s=10, cmap='viridis')
ax2.set_xlabel(X.columns[0])
ax2.set_ylabel(X.columns[1])
ax2.set_title('特征散点图（颜色表示含水量）')
plt.colorbar(scatter, ax=ax2, label='含水量')
ax2.grid(True, alpha=0.3)

#  预测 vs 真实
ax3 = axes[0, 2]
ax3.scatter(y_test, y_test_pred, alpha=0.4, s=15)
ax3.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()],
         'r--', lw=2, label='完美预测')
ax3.set_xlabel('真实含水量')
ax3.set_ylabel('预测含水量')
ax3.set_title(f'预测 vs 真实 (R²={test_r2:.3f})')
ax3.legend()
ax3.grid(True, alpha=0.3)

#  残差分布
ax4 = axes[1, 0]
ax4.hist(residuals, bins=50, edgecolor='black', alpha=0.7)
ax4.axvline(x=0, color='r', linestyle='--', linewidth=2)
ax4.set_xlabel('残差')
ax4.set_ylabel('频数')
ax4.set_title('残差分布')
ax4.grid(True, alpha=0.3)

#  特征重要性（对于2D特征可以可视化）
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
Z = model.predict(grid_points_scaled)
Z = Z.reshape(xx1.shape)

# 绘制决策边界
contour = ax5.contourf(xx1, xx2, Z, alpha=0.8, cmap='viridis')
scatter_plot = ax5.scatter(X.iloc[:, 0], X.iloc[:, 1], c=y,
                          alpha=0.6, s=5, edgecolors='k', cmap='viridis')
ax5.set_xlabel(X.columns[0])
ax5.set_ylabel(X.columns[1])
ax5.set_title('线性决策边界')
plt.colorbar(scatter_plot, ax=ax5, label='含水量')
ax5.grid(True, alpha=0.3)


plt.suptitle(f'SVR Model with {X.columns[0]} and {X.columns[1]}',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

#  详细结果输出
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

#  保存模型
prediction_pipeline = {
    'model': model,           # 训练好的线性模型
    'scaler': scaler,            # 标准化器
    'feature_names': X.columns.tolist(),  # 特征顺序
    'metadata': {
        'performance': {
            'test_r2': test_r2,
            'test_mae': test_mae,
            'test_mse': test_mse,
        },
        'parameters': model.get_params(),
        'trained_date': pd.Timestamp.now().strftime('%Y-%m-%d'),
        'model_type': 'LinearRegression',
        'feature_count': len(X.columns),
        'formula': f"含水量 = {model.intercept_:.4f} + {model.coef_[0]:.4f}×{X.columns[0]} + {model.coef_[1]:.4f}×{X.columns[1]}"
    }
}

# 保存到文件
joblib.dump(prediction_pipeline, 'linear_predictor.pkl')
print("✅ 线性模型已固化保存到: linear_predictor.pkl")
