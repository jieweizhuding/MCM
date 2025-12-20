import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.linear_model import Ridge, HuberRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, BaggingRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')


plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
# 读取数据
data = pd.read_excel("data/Data_problem1_del.xlsx")

# 分离特征和目标
X_raw = data.iloc[:, :-1]
y = data.iloc[:, -1]

print("=" * 80)
print("改进策略：处理小变化目标变量")
print("=" * 80)

# 策略1：将回归问题转为分类问题（因为y变化很小）
print("\n策略1：将回归转为分类问题")
y_mean = y.mean()
y_std = y.std()

# 创建分类标签：根据与均值的偏差程度
y_category = pd.cut(y, bins=[
    y.min(), y_mean - 0.5 * y_std, y_mean + 0.5 * y_std, y.max()
], labels=[0, 1, 2])

print(f"类别分布：")
print(y_category.value_counts().sort_index())

# 策略2：聚焦于异常值检测（识别显著偏离的点）
print("\n策略2：异常值分析")
y_zscore = (y - y_mean) / y_std
outliers = np.abs(y_zscore) > 2  # 2个标准差以外
print(f"异常值比例：{outliers.mean() * 100:.2f}%")
print(f"异常值数量：{outliers.sum()}")

# 策略3：差分处理（如果数据有时序性）
print("\n策略3：差分处理")
y_diff = y.diff().dropna()
print(f"差分后标准差：{y_diff.std():.6f} (原始：{y.std():.6f})")
print(f"差分后变化幅度增大：{y_diff.std() / y.std():.2f}倍")

# 重新划分数据集（保持原问题，但改进建模方法）
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_raw, y, test_size=0.2, random_state=42, shuffle=True
)

# 数据标准化（使用RobustScaler，对异常值更鲁棒）
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train_raw)
X_test_scaled = scaler.transform(X_test_raw)

# 特征选择（只保留最重要的特征，防止过拟合）
print("\n" + "=" * 80)
print("特征选择分析")
print("=" * 80)

# 方法1：互信息特征选择
selector_mi = SelectKBest(score_func=mutual_info_regression, k=5)
X_train_mi = selector_mi.fit_transform(X_train_scaled, y_train)
X_test_mi = selector_mi.transform(X_test_scaled)

# 方法2：方差分析特征选择
selector_f = SelectKBest(score_func=f_regression, k=5)
X_train_f = selector_f.fit_transform(X_train_scaled, y_train)
X_test_f = selector_f.transform(X_test_scaled)

print(f"互信息选择的前5特征：{X_raw.columns[selector_mi.get_support()].tolist()}")
print(f"方差分析选择的前5特征：{X_raw.columns[selector_f.get_support()].tolist()}")

# 方法3：PCA降维
pca = PCA(n_components=0.95)  # 保留95%方差
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)
print(f"PCA降维后特征数：{X_train_pca.shape[1]} (原始：{X_train_scaled.shape[1]})")


# 定义更稳健的模型
def evaluate_robust_model(model, model_name, X_train, X_test, y_train, y_test, feature_method):
    """评估模型并返回详细结果"""

    # 交叉验证
    cv_scores = cross_val_score(
        model, X_train, y_train,
        cv=KFold(n_splits=5, shuffle=True, random_state=42),
        scoring='neg_mean_squared_error',
        n_jobs=-1
    )
    cv_mse = -cv_scores.mean()

    # 训练和预测
    model.fit(X_train, y_train)

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # 计算指标
    metrics = {
        '模型': model_name,
        '特征方法': feature_method,
        '训练R2': r2_score(y_train, y_train_pred),
        '测试R2': r2_score(y_test, y_test_pred),
        '测试MSE': mean_squared_error(y_test, y_test_pred),
        '测试MAE': mean_absolute_error(y_test, y_test_pred),
        '交叉验证MSE': cv_mse,
        '过拟合差距(R2)': r2_score(y_train, y_train_pred) - r2_score(y_test, y_test_pred)
    }

    return metrics, y_test_pred


# 尝试多种模型组合
models_to_try = []

# 1. 鲁棒回归模型（对异常值不敏感）
models_to_try.append(('Huber回归', HuberRegressor(alpha=0.0001, max_iter=1000)))

# 2. 强正则化的岭回归
models_to_try.append(('强正则化岭回归', Ridge(alpha=100.0)))

# 3. K最近邻（适合小变化数据）
models_to_try.append(('KNN', KNeighborsRegressor(n_neighbors=50, weights='distance')))

# 4. 支持向量回归（适合小样本）
models_to_try.append(('SVR', SVR(C=1.0, epsilon=0.01, kernel='rbf')))

# 5. Bagging回归（降低方差）
base_estimator = Ridge(alpha=10.0)
models_to_try.append(('Bagging回归', BaggingRegressor(
    estimator=base_estimator,  # 这里改为 estimator
    n_estimators=20,
    max_samples=0.8,
    max_features=0.8,
    random_state=42,
    n_jobs=-1
)))

# 6. 限制更严格的随机森林
models_to_try.append(('严格随机森林', RandomForestRegressor(
    n_estimators=50,
    max_depth=3,
    min_samples_split=50,
    min_samples_leaf=20,
    max_features=0.5,
    random_state=42,
    n_jobs=-1
)))

# 7. 简单的梯度提升（严格控制）
models_to_try.append(('简单GBDT', GradientBoostingRegressor(
    n_estimators=100,
    learning_rate=0.05,
    max_depth=3,
    min_samples_split=30,
    min_samples_leaf=15,
    subsample=0.8,
    random_state=42
)))

# 运行所有模型组合
results = []
all_predictions = []

print("\n" + "=" * 80)
print("开始训练各种模型组合")
print("=" * 80)

feature_methods = {
    '原始特征': (X_train_scaled, X_test_scaled),
    '互信息选择': (X_train_mi, X_test_mi),
    '方差分析选择': (X_train_f, X_test_f),
    'PCA降维': (X_train_pca, X_test_pca)
}

for feat_name, (X_tr, X_te) in feature_methods.items():
    print(f"\n特征方法: {feat_name}")
    print("-" * 40)

    for model_name, model in models_to_try:
        metrics, y_pred = evaluate_robust_model(
            model, model_name, X_tr, X_te, y_train, y_test, feat_name
        )
        results.append(metrics)
        all_predictions.append({
            '模型': model_name,
            '特征': feat_name,
            '预测值': y_pred
        })

        print(f"  {model_name:20s} 测试R²: {metrics['测试R2']:.4f}  MSE: {metrics['测试MSE']:.6f}")

# 分析结果
results_df = pd.DataFrame(results)
print("\n" + "=" * 80)
print("最佳模型Top 10（按测试R²排序）")
print("=" * 80)

# 找出最佳模型组合
best_results = results_df.sort_values('测试R2', ascending=False).head(10)
print(best_results.round(4).to_string(index=False))

# 获取最佳模型
best_result = results_df.loc[results_df['测试R2'].idxmax()]
best_model_name = best_result['模型']
best_feat_method = best_result['特征方法']

print(f"\n最佳组合：{best_model_name} + {best_feat_method}")
print(f"测试R²：{best_result['测试R2']:.4f}")
print(f"测试MSE：{best_result['测试MSE']:.6f}")
print(f"过拟合差距：{best_result['过拟合差距(R2)']:.4f}")

# 可视化
fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# 1. 模型性能对比热图
ax1 = axes[0, 0]
performance_pivot = results_df.pivot_table(
    index='模型',
    columns='特征方法',
    values='测试R2',
    aggfunc='mean'
)
sns.heatmap(performance_pivot, annot=True, fmt='.3f', cmap='YlOrRd', ax=ax1)
ax1.set_title('各模型在不同特征方法下的测试R²')
ax1.tick_params(axis='x', rotation=45)

# 2. 最佳模型预测 vs 真实
ax2 = axes[0, 1]
# 找到最佳模型的预测值
best_pred = None
for pred_info in all_predictions:
    if pred_info['模型'] == best_model_name and pred_info['特征'] == best_feat_method:
        best_pred = pred_info['预测值']
        break

if best_pred is not None:
    ax2.scatter(y_test, best_pred, alpha=0.5, s=10)
    # 添加理想线
    ax2.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()],
             'r--', lw=1.5, label='理想线')
    ax2.set_xlabel('真实值')
    ax2.set_ylabel('预测值')
    ax2.set_title(f'最佳模型预测 vs 真实\n{best_model_name} + {best_feat_method}')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 计算预测误差
    residuals = y_test - best_pred

    # 3. 残差分布
    ax3 = axes[0, 2]
    ax3.hist(residuals, bins=50, edgecolor='black', alpha=0.7)
    ax3.axvline(x=0, color='r', linestyle='--', linewidth=2)
    ax3.set_xlabel('残差')
    ax3.set_ylabel('频数')
    ax3.set_title('残差分布')
    ax3.grid(True, alpha=0.3)

    # 4. 残差 vs 预测值
    ax4 = axes[1, 0]
    ax4.scatter(best_pred, residuals, alpha=0.5, s=10)
    ax4.axhline(y=0, color='r', linestyle='--', linewidth=2)
    ax4.set_xlabel('预测值')
    ax4.set_ylabel('残差')
    ax4.set_title('残差 vs 预测值')
    ax4.grid(True, alpha=0.3)

# 5. 模型稳定性对比
ax5 = axes[1, 1]
model_stability = results_df.groupby('模型').agg({
    '测试R2': ['mean', 'std'],
    '过拟合差距(R2)': 'mean'
}).round(4)

# 取前8个模型展示
top_models = model_stability['测试R2']['mean'].sort_values(ascending=False).head(8).index
top_stability = model_stability.loc[top_models]

x_pos = np.arange(len(top_models))
ax5.bar(x_pos, top_stability['测试R2']['mean'],
        yerr=top_stability['测试R2']['std'],
        capsize=5, alpha=0.7)
ax5.set_xticks(x_pos)
ax5.set_xticklabels(top_models, rotation=45, ha='right')
ax5.set_ylabel('平均测试R²')
ax5.set_title('模型稳定性对比（误差条表示标准差）')
ax5.grid(True, alpha=0.3, axis='y')

# 6. 不同特征方法的效果
ax6 = axes[1, 2]
feature_performance = results_df.groupby('特征方法')['测试R2'].agg(['mean', 'std']).sort_values('mean', ascending=False)

x_pos = np.arange(len(feature_performance))
bars = ax6.bar(x_pos, feature_performance['mean'],
               yerr=feature_performance['std'],
               capsize=5, alpha=0.7)
ax6.set_xticks(x_pos)
ax6.set_xticklabels(feature_performance.index, rotation=45, ha='right')
ax6.set_ylabel('平均测试R²')
ax6.set_title('不同特征处理方法效果对比')

# 添加数值标签
for i, (mean_val, std_val) in enumerate(zip(feature_performance['mean'], feature_performance['std'])):
    ax6.text(i, mean_val + std_val + 0.01, f'{mean_val:.3f}',
             ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.show()

# 深入分析残差
print("\n" + "=" * 80)
print("残差深入分析")
print("=" * 80)

if best_pred is not None:
    residuals = y_test - best_pred

    print(f"残差统计：")
    print(f"  均值：{residuals.mean():.6f}")
    print(f"  标准差：{residuals.std():.6f}")
    print(f"  偏度：{residuals.skew():.4f}")
    print(f"  峰度：{residuals.kurtosis():.4f}")

    # 计算预测准确率（在某个容忍范围内）
    tolerance = 0.01  # 1%的容忍度
    within_tolerance = np.abs(residuals) < tolerance
    print(f"\n在{tolerance}范围内的预测比例：{within_tolerance.mean() * 100:.2f}%")

    # 更大的容忍度
    tolerance2 = 0.02  # 2%的容忍度
    within_tolerance2 = np.abs(residuals) < tolerance2
    print(f"在{tolerance2}范围内的预测比例：{within_tolerance2.mean() * 100:.2f}%")

    # 计算绝对百分比误差
    ape = np.abs(residuals / y_test) * 100
    print(f"\n绝对百分比误差统计：")
    print(f"  MAPE（平均绝对百分比误差）：{ape.mean():.4f}%")
    print(f"  中位数绝对百分比误差：{np.median(ape):.4f}%")
    print(f"  90分位数绝对百分比误差：{np.percentile(ape, 90):.4f}%")

# 最终建议
print("\n" + "=" * 80)
print("最终建模建议")
print("=" * 80)

print("1. 对于这种目标变量变化极小的数据（变异系数0.81%）：")
print("   - 不要期望R²很高，能到0.3-0.4已经不错")
print("   - 更关注绝对误差（MAE）和百分比误差")

print("\n2. 推荐建模策略：")
print("   - 使用鲁棒回归（Huber）或强正则化模型")
print("   - 结合特征选择（互信息或PCA）")
print("   - 考虑将问题转为异常检测或分类问题")

print("\n3. 如果R²仍然太低，可以考虑：")
print("   - 增加滞后特征（如果数据有时序性）")
print("   - 尝试非线性变换（如对数变换）")
print("   - 使用更复杂的集成方法")
print("   - 或者接受这是一个很难预测的问题")

print("\n4. 实际应用建议：")
print(f"   - 当前最佳模型误差：{best_result['测试MAE']:.4f}")
print(f"   - 相对于y的均值，相对误差：{best_result['测试MAE'] / y.mean() * 100:.2f}%")
print(f"   - 如果这个误差在工艺允许范围内，模型可以接受")