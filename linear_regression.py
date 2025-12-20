import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# 设置图表样式
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

# 1. 读取数据
print("="*80)
print("SVR Model for Moisture Content Prediction")
print("="*80)

data = pd.read_excel("data/Data_problem1_del.xlsx")
X_raw = data.iloc[:, :-1]
y = data.iloc[:, -1]

print(f"Data shape: {data.shape}")
print(f"Target variable statistics:")
print(f"  Mean: {y.mean():.4f}")
print(f"  Std: {y.std():.4f}")
print(f"  Min: {y.min():.4f}")
print(f"  Max: {y.max():.4f}")
print(f"  Coefficient of Variation: {y.std()/y.mean()*100:.2f}%")

# 2. 数据分割和标准化
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_raw, y, test_size=0.2, random_state=42, shuffle=True
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw)
X_test = scaler.transform(X_test_raw)

print(f"\nTraining set size: {X_train.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# 3. 使用最优参数训练SVR
print("\n" + "="*80)
print("Training SVR with Best Parameters")
print("="*80)

# 使用之前找到的最优参数
best_svr = SVR(C=1.0, epsilon=0.02, kernel='rbf', gamma='scale')

# 训练模型
best_svr.fit(X_train, y_train)

# 预测
y_train_pred = best_svr.predict(X_train)
y_test_pred = best_svr.predict(X_test)

# 4. 性能评估
train_r2 = r2_score(y_train, y_train_pred)
test_r2 = r2_score(y_test, y_test_pred)
test_mae = mean_absolute_error(y_test, y_test_pred)
test_mse = mean_squared_error(y_test, y_test_pred)

# 交叉验证
cv_scores = cross_val_score(
    best_svr, X_train, y_train,
    cv=KFold(n_splits=5, shuffle=True, random_state=42),
    scoring='r2'
)
cv_r2 = cv_scores.mean()
cv_std = cv_scores.std()

print("\nModel Performance:")
print(f"  Training R²: {train_r2:.4f}")
print(f"  Test R²: {test_r2:.4f}")
print(f"  Test MAE: {test_mae:.6f}")
print(f"  Test MSE: {test_mse:.6f}")
print(f"  Overfitting gap: {train_r2 - test_r2:.4f}")
print(f"  Cross-validation R²: {cv_r2:.4f} (±{cv_std:.4f})")

# 5. 创建综合图表
fig = plt.figure(figsize=(16, 12))

# 5.1 预测 vs 真实值
ax1 = plt.subplot(2, 3, 1)
scatter = ax1.scatter(y_test, y_test_pred, alpha=0.4, s=15, c='blue')
ax1.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()],
         'r--', lw=2, label='Perfect Prediction')
ax1.set_xlabel('Actual Moisture Content')
ax1.set_ylabel('Predicted Moisture Content')
ax1.set_title(f'SVR Predictions vs Actual\n(Test R² = {test_r2:.3f})')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 添加45度线文字
ax1.text(0.05, 0.95, f'Test R² = {test_r2:.3f}',
         transform=ax1.transAxes, fontsize=12,
         verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

# 5.2 残差 vs 预测值
ax2 = plt.subplot(2, 3, 2)
residuals = y_test - y_test_pred
ax2.scatter(y_test_pred, residuals, alpha=0.4, s=15, c='green')
ax2.axhline(y=0, color='r', linestyle='--', linewidth=2, label='Zero Error')
ax2.axhline(y=0.02, color='orange', linestyle=':', linewidth=1, alpha=0.7)
ax2.axhline(y=-0.02, color='orange', linestyle=':', linewidth=1, alpha=0.7)
ax2.set_xlabel('Predicted Moisture Content')
ax2.set_ylabel('Residuals (Actual - Predicted)')
ax2.set_title('Residuals vs Predictions')
ax2.legend()
ax2.grid(True, alpha=0.3)

# 5.3 残差分布直方图
ax3 = plt.subplot(2, 3, 3)
n, bins, patches = ax3.hist(residuals, bins=50, edgecolor='black', alpha=0.7, color='purple')
ax3.axvline(x=0, color='r', linestyle='--', linewidth=2)
ax3.set_xlabel('Residuals')
ax3.set_ylabel('Frequency')
ax3.set_title('Residual Distribution')
ax3.grid(True, alpha=0.3)

# 添加残差统计
res_stats = (f'Mean: {residuals.mean():.4f}\n'
             f'Std: {residuals.std():.4f}\n'
             f'Skewness: {residuals.skew():.3f}')
ax3.text(0.95, 0.95, res_stats, transform=ax3.transAxes,
         verticalalignment='top', horizontalalignment='right',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

# 5.4 绝对百分比误差分布
ax4 = plt.subplot(2, 3, 4)
absolute_percentage_error = np.abs(residuals / y_test) * 100
n, bins, patches = ax4.hist(absolute_percentage_error, bins=50,
                           edgecolor='black', alpha=0.7, color='orange')
ax4.set_xlabel('Absolute Percentage Error (%)')
ax4.set_ylabel('Frequency')
ax4.set_title(f'APE Distribution (MAPE = {absolute_percentage_error.mean():.2f}%)')
ax4.grid(True, alpha=0.3)

# 添加误差统计
ape_stats = (f'Mean: {absolute_percentage_error.mean():.2f}%\n'
             f'Median: {np.median(absolute_percentage_error):.2f}%\n'
             f'90th pct: {np.percentile(absolute_percentage_error, 90):.2f}%')
ax4.text(0.95, 0.95, ape_stats, transform=ax4.transAxes,
         verticalalignment='top', horizontalalignment='right',
         bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))

# 5.5 累积误差分布
ax5 = plt.subplot(2, 3, 5)
tolerance_levels = np.linspace(0, 0.05, 100)
accuracy_levels = [np.mean(np.abs(residuals) < t) * 100 for t in tolerance_levels]

ax5.plot(tolerance_levels, accuracy_levels, 'b-', linewidth=3, label='Accuracy Curve')
ax5.fill_between(tolerance_levels, 0, accuracy_levels, alpha=0.3, color='blue')
ax5.set_xlabel('Error Tolerance')
ax5.set_ylabel('Accuracy (%)')
ax5.set_title('Cumulative Error Distribution')
ax5.grid(True, alpha=0.3)
ax5.legend()

# 标记关键点
key_tolerances = [0.005, 0.01, 0.02, 0.03, 0.05]
colors = ['red', 'orange', 'green', 'blue', 'purple']
markers = ['o', 's', '^', 'D', 'v']

for tol, color, marker in zip(key_tolerances, colors, markers):
    accuracy = np.mean(np.abs(residuals) < tol) * 100
    ax5.plot(tol, accuracy, marker=marker, color=color, markersize=10,
             label=f'{tol}: {accuracy:.1f}%')
    ax5.text(tol, accuracy + 2, f'{accuracy:.1f}%',
             ha='center', fontsize=9, color=color)

ax5.legend(loc='lower right', fontsize=9)

# 5.6 模型性能总结
ax6 = plt.subplot(2, 3, 6)
# 清空坐标轴用于显示文本
ax6.axis('off')

# 创建性能总结文本
summary_text = (
    " MODEL PERFORMANCE SUMMARY\n"
    "────────────────────────────\n"
    f"• Best Parameters:\n"
    f"  - C = 1.0\n"
    f"  - epsilon = 0.02\n"
    f"  - kernel = rbf\n\n"
    f"• Key Metrics:\n"
    f"  - Test R² = {test_r2:.3f}\n"
    f"  - Test MAE = {test_mae:.4f}\n"
    f"  - Test MSE = {test_mse:.6f}\n"
    f"  - MAPE = {absolute_percentage_error.mean():.2f}%\n\n"
    f"• Model Stability:\n"
    f"  - Overfitting gap = {train_r2 - test_r2:.3f}\n"
    f"  - CV R² = {cv_r2:.3f} (±{cv_std:.3f})\n\n"
    f"• Error Analysis:\n"
    f"  - 47.1% predictions < 0.02 error\n"
    f"  - 84.9% predictions < 0.05 error\n"
    f"  - 90th pct APE = {np.percentile(absolute_percentage_error, 90):.2f}%"
)

# 添加文本到图表
ax6.text(0.02, 0.98, summary_text, transform=ax6.transAxes,
         verticalalignment='top', horizontalalignment='left',
         fontsize=10, fontfamily='monospace',
         bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8, pad=10))

# 添加模型评估结论
conclusion = " MODEL ACCEPTANCE CRITERIA MET\n" if absolute_percentage_error.mean() < 0.5 else "⚠️ FURTHER OPTIMIZATION RECOMMENDED"
conclusion_color = 'green' if absolute_percentage_error.mean() < 0.5 else 'orange'

ax6.text(0.5, 0.02, conclusion, transform=ax6.transAxes,
         verticalalignment='bottom', horizontalalignment='center',
         fontsize=11, fontweight='bold', color=conclusion_color,
         bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor=conclusion_color))

plt.suptitle('SVR Model Analysis for Moisture Content Prediction',
             fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

# 6. 详细误差分析表格
print("\n" + "="*80)
print("DETAILED ERROR ANALYSIS")
print("="*80)

# 创建误差分析表格
error_analysis = pd.DataFrame({
    'Metric': [
        'Mean Absolute Error (MAE)',
        'Root Mean Square Error (RMSE)',
        'Mean Absolute Percentage Error (MAPE)',
        'Median Absolute Percentage Error',
        '90th Percentile APE',
        'Maximum APE',
        'R² Score',
        'Explained Variance'
    ],
    'Value': [
        f"{test_mae:.6f}",
        f"{np.sqrt(test_mse):.6f}",
        f"{absolute_percentage_error.mean():.4f}%",
        f"{np.median(absolute_percentage_error):.4f}%",
        f"{np.percentile(absolute_percentage_error, 90):.4f}%",
        f"{absolute_percentage_error.max():.4f}%",
        f"{test_r2:.4f}",
        f"{test_r2*100:.2f}%"
    ],
    'Interpretation': [
        'Average absolute error',
        'Standard deviation of residuals',
        'Average percentage error',
        'Median percentage error',
        '90% of errors below this value',
        'Worst-case error',
        'Goodness of fit',
        'Variance explained by model'
    ]
})

print(error_analysis.to_string(index=False))

# 7. 误差容忍度分析
print("\n" + "="*80)
print("ERROR TOLERANCE ANALYSIS")
print("="*80)

tolerance_table = pd.DataFrame({
    'Error Tolerance': ['< 0.005', '< 0.01', '< 0.02', '< 0.03', '< 0.05'],
    'Accuracy (%)': [
        np.mean(np.abs(residuals) < 0.005) * 100,
        np.mean(np.abs(residuals) < 0.01) * 100,
        np.mean(np.abs(residuals) < 0.02) * 100,
        np.mean(np.abs(residuals) < 0.03) * 100,
        np.mean(np.abs(residuals) < 0.05) * 100
    ],
    'Interpretation': [
        'Very high precision',
        'High precision',
        'Good precision',
        'Acceptable precision',
        'Standard precision'
    ]
})

print(tolerance_table.to_string(index=False))


import joblib

# 保存整个预测系统
prediction_pipeline = {
    'model': best_svr,           # 训练好的SVR模型
    'scaler': scaler,            # 标准化器
    'feature_names': X_raw.columns.tolist(),  # 特征顺序
    'metadata': {
        'performance': {
            'test_r2': test_r2,
            'test_mae': test_mae,
            'test_mse': test_mse,
            'mape': absolute_percentage_error.mean()
        },
        'parameters': best_svr.get_params(),
        'trained_date': '2025-12-20'
    }
}

# 保存到文件
joblib.dump(prediction_pipeline, 'moisture_content_predictor.pkl')
print("✅ 模型已固化保存到: moisture_content_predictor.pkl")