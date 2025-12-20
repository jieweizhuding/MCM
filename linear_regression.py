import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
import warnings


plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

warnings.filterwarnings('ignore')

# 读取数据
data = pd.read_excel("data/Data_problem1_del.xlsx")
print(f"数据形状: {data.shape}")
print(f"特征数量: {data.shape[1] - 1}")

# 分离特征和目标
X_raw = data.iloc[:, :-1]
y = data.iloc[:, -1]

print(f"\n目标变量 y 的统计信息:")
print(f"均值: {y.mean():.4f}")
print(f"标准差: {y.std():.4f}")
print(f"范围: [{y.min():.4f}, {y.max():.4f}]")
print(f"变异系数: {y.std() / y.mean() * 100:.2f}%")

# 检查特征的零值比例
print("\n特征零值比例:")
zero_ratios = {}
for col in X_raw.columns:
    zero_ratio = (X_raw[col] == 0).mean() * 100
    zero_ratios[col] = zero_ratio
    if zero_ratio > 50:
        print(f"  {col}: {zero_ratio:.1f}% (高零值比例)")
    elif zero_ratio > 20:
        print(f"  {col}: {zero_ratio:.1f}% (中等零值比例)")

# 1. 数据分割
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_raw, y, test_size=0.2, random_state=42, shuffle=True
)

print(f"\n训练集大小: {X_train_raw.shape}")
print(f"测试集大小: {X_test_raw.shape}")

# 2. 数据标准化（很重要，特别是对于正则化模型）
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_raw)
X_test_scaled = scaler.transform(X_test_raw)


# 3. 构建基础模型 - 重点：防止过拟合
def evaluate_model(model, model_name, X_train, X_test, y_train, y_test):
    """评估模型并防止过拟合"""

    # 训练模型
    model.fit(X_train, y_train)

    # 预测
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # 计算指标
    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    train_mse = mean_squared_error(y_train, y_train_pred)
    test_mse = mean_squared_error(y_test, y_test_pred)
    train_mae = mean_absolute_error(y_train, y_train_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)

    # 计算过拟合程度
    overfit_r2 = train_r2 - test_r2
    overfit_mse = test_mse - train_mse

    # 5折交叉验证
    cv_scores = cross_val_score(
        model, X_train, y_train,
        cv=KFold(n_splits=5, shuffle=True, random_state=42),
        scoring='neg_mean_squared_error'
    )
    cv_mse = -cv_scores.mean()
    cv_std = cv_scores.std()

    # 特征重要性（如果模型支持）
    feature_importance = None
    if hasattr(model, 'coef_'):
        feature_importance = np.abs(model.coef_)
    elif hasattr(model, 'feature_importances_'):
        feature_importance = model.feature_importances_

    return {
        'model': model,
        'name': model_name,
        'train_r2': train_r2,
        'test_r2': test_r2,
        'train_mse': train_mse,
        'test_mse': test_mse,
        'train_mae': train_mae,
        'test_mae': test_mae,
        'overfit_r2': overfit_r2,
        'overfit_mse': overfit_mse,
        'cv_mse': cv_mse,
        'cv_std': cv_std,
        'feature_importance': feature_importance,
        'y_test_pred': y_test_pred
    }


# 4. 训练多个基础模型（重点防止过拟合）
models = {}

# 4.1 岭回归（L2正则化）- 有效防止过拟合
print("\n" + "=" * 60)
print("训练岭回归模型 (Ridge Regression)")
print("=" * 60)
ridge = Ridge(alpha=10.0)  # 较强的正则化
models['ridge'] = evaluate_model(
    ridge, "岭回归", X_train_scaled, X_test_scaled, y_train, y_test
)

# 4.2 Lasso回归（L1正则化）- 自动特征选择
print("\n" + "=" * 60)
print("训练Lasso回归模型 (Lasso Regression)")
print("=" * 60)
lasso = Lasso(alpha=0.1, max_iter=10000)
models['lasso'] = evaluate_model(
    lasso, "Lasso回归", X_train_scaled, X_test_scaled, y_train, y_test
)

# 4.3 弹性网络（结合L1和L2）
print("\n" + "=" * 60)
print("训练弹性网络模型 (ElasticNet)")
print("=" * 60)
elastic = ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=10000)
models['elastic'] = evaluate_model(
    elastic, "弹性网络", X_train_scaled, X_test_scaled, y_train, y_test
)

# 4.4 简单的随机森林（限制复杂度防止过拟合）
print("\n" + "=" * 60)
print("训练随机森林模型 (Random Forest)")
print("=" * 60)
rf = RandomForestRegressor(
    n_estimators=100,
    max_depth=5,  # 限制树深防止过拟合
    min_samples_split=20,  # 限制最小样本分割
    min_samples_leaf=10,  # 限制叶子节点最小样本
    max_features='sqrt',  # 限制每棵树使用的特征
    random_state=42,
    n_jobs=-1
)
models['rf'] = evaluate_model(
    rf, "随机森林", X_train_raw, X_test_raw, y_train, y_test
)

# 5. 模型对比分析
print("\n" + "=" * 80)
print("模型性能对比（按测试集R²排序）")
print("=" * 80)

results_df = pd.DataFrame({
    '模型': [m['name'] for m in models.values()],
    '训练R²': [m['train_r2'] for m in models.values()],
    '测试R²': [m['test_r2'] for m in models.values()],
    '过拟合差距(R²)': [m['overfit_r2'] for m in models.values()],
    '测试MSE': [m['test_mse'] for m in models.values()],
    '交叉验证MSE': [m['cv_mse'] for m in models.values()],
    '测试MAE': [m['test_mae'] for m in models.values()],
    '特征数量': [X_raw.shape[1] for _ in models.values()]
})

# 添加非零特征数量（对于Lasso）
if models['lasso']['feature_importance'] is not None:
    nonzero_features = np.sum(models['lasso']['feature_importance'] > 0.001)
    results_df.loc[results_df['模型'] == 'Lasso回归', '有效特征数'] = nonzero_features

results_df = results_df.sort_values('测试R²', ascending=False)
print(results_df.round(4).to_string(index=False))

# 6. 可视化结果
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 6.1 预测值与真实值对比（选择最佳模型）
best_model_name = results_df.iloc[0]['模型']
best_model = [m for m in models.values() if m['name'] == best_model_name][0]

ax1 = axes[0, 0]
ax1.scatter(y_test, best_model['y_test_pred'], alpha=0.6, s=30)
ax1.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()],
         'r--', lw=2, label='理想线')
ax1.set_xlabel('真实值')
ax1.set_ylabel('预测值')
ax1.set_title(f'{best_model_name} - 预测 vs 真实')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 6.2 残差图
ax2 = axes[0, 1]
residuals = y_test - best_model['y_test_pred']
ax2.scatter(best_model['y_test_pred'], residuals, alpha=0.6, s=30)
ax2.axhline(y=0, color='r', linestyle='--', lw=2)
ax2.set_xlabel('预测值')
ax2.set_ylabel('残差')
ax2.set_title(f'{best_model_name} - 残差图')
ax2.grid(True, alpha=0.3)

# 6.3 模型性能对比
ax3 = axes[1, 0]
models_names = results_df['模型']
test_r2_values = results_df['测试R²']
train_r2_values = results_df['训练R²']

x = np.arange(len(models_names))
width = 0.35

bars1 = ax3.bar(x - width / 2, train_r2_values, width, label='训练R²', alpha=0.8)
bars2 = ax3.bar(x + width / 2, test_r2_values, width, label='测试R²', alpha=0.8)

ax3.set_xlabel('模型')
ax3.set_ylabel('R²分数')
ax3.set_title('模型训练/测试性能对比')
ax3.set_xticks(x)
ax3.set_xticklabels(models_names, rotation=45, ha='right')
ax3.legend()
ax3.grid(True, alpha=0.3, axis='y')

# 添加数值标签
for bar in bars1:
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width() / 2., height,
             f'{height:.3f}', ha='center', va='bottom', fontsize=9)

for bar in bars2:
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width() / 2., height,
             f'{height:.3f}', ha='center', va='bottom', fontsize=9)

# 6.4 特征重要性（如果存在）
ax4 = axes[1, 1]
if best_model['feature_importance'] is not None:
    importance = best_model['feature_importance']
    feature_names = X_raw.columns

    # 对于线性模型，显示系数绝对值
    if best_model_name in ['岭回归', 'Lasso回归', '弹性网络']:
        importance_df = pd.DataFrame({
            '特征': feature_names,
            '重要性': importance
        }).sort_values('重要性', ascending=False).head(10)

        colors = ['red' if imp < 0.01 else 'blue' for imp in importance_df['重要性']]
        bars = ax4.barh(range(len(importance_df)),
                        importance_df['重要性'].values,
                        color=colors)
        ax4.set_yticks(range(len(importance_df)))
        ax4.set_yticklabels(importance_df['特征'].values)
        ax4.set_xlabel('系数绝对值')
        ax4.set_title(f'{best_model_name} - 前10重要特征')
    else:
        # 对于树模型
        importance_df = pd.DataFrame({
            '特征': feature_names,
            '重要性': importance
        }).sort_values('重要性', ascending=False).head(10)

        bars = ax4.barh(range(len(importance_df)),
                        importance_df['重要性'].values,
                        color='green', alpha=0.7)
        ax4.set_yticks(range(len(importance_df)))
        ax4.set_yticklabels(importance_df['特征'].values)
        ax4.set_xlabel('特征重要性')
        ax4.set_title(f'{best_model_name} - 前10重要特征')
else:
    ax4.text(0.5, 0.5, '无特征重要性数据',
             ha='center', va='center', transform=ax4.transAxes)
    ax4.set_title('特征重要性')

plt.tight_layout()
plt.show()

# 7. 详细分析最佳模型
print("\n" + "=" * 80)
print(f"最佳模型分析: {best_model_name}")
print("=" * 80)

print(f"1. 模型稳定性:")
print(f"   训练集R²: {best_model['train_r2']:.4f}")
print(f"   测试集R²: {best_model['test_r2']:.4f}")
print(f"   过拟合差距: {best_model['overfit_r2']:.4f} (越小越好)")

print(f"\n2. 误差指标:")
print(f"   测试集MSE: {best_model['test_mse']:.6f}")
print(f"   测试集MAE: {best_model['test_mae']:.6f}")
print(f"   交叉验证MSE均值: {best_model['cv_mse']:.6f}")
print(f"   交叉验证MSE标准差: {best_model['cv_std']:.6f}")

print(f"\n3. 预测误差分布:")
residuals = y_test - best_model['y_test_pred']
print(f"   残差均值: {residuals.mean():.6f}")
print(f"   残差标准差: {residuals.std():.6f}")
print(f"   最大正残差: {residuals.max():.6f}")
print(f"   最大负残差: {residuals.min():.6f}")

# 8. 如果过拟合仍然严重，建议的改进措施
print("\n" + "=" * 80)
print("如果仍然过拟合，建议的改进措施:")
print("=" * 80)

print("1. 增加正则化强度:")
print("   - 对于岭回归: 增加alpha值 (如 alpha=50, 100)")
print("   - 对于Lasso: 增加alpha值 (如 alpha=0.5, 1.0)")

print("\n2. 简化模型:")
print("   - 使用主成分分析(PCA)降维")
print("   - 手动选择最相关的特征")

print("\n3. 更多的正则化技术:")
print("   - 使用Early Stopping")
print("   - 增加Dropout (对于神经网络)")

print("\n4. 数据层面:")
print("   - 增加训练数据量")
print("   - 数据增强 (如果适用)")

print("\n5. 集成方法:")
print("   - 使用Bagging (如BaggingRegressor)")
print("   - 使用简单的模型集成")

# 9. 最终建议的基础模型
print("\n" + "=" * 80)
print("推荐的基础模型配置:")
print("=" * 80)

if best_model_name in ['岭回归', 'Lasso回归', '弹性网络']:
    print(f"推荐使用: {best_model_name}")
    print("优点: 正则化内置，解释性好，不易过拟合")
    print("缺点: 假设线性关系")
else:
    print(f"推荐使用: 随机森林 (限制复杂度版本)")
    print("配置建议:")
    print("  - max_depth=3~5 (限制树深度)")
    print("  - min_samples_split=20~50")
    print("  - min_samples_leaf=10~20")
    print("  - max_features='sqrt' or 0.3")