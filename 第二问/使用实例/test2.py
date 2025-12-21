import joblib
import pandas as pd
import numpy as np

# 1. 加载保存的模型
prediction_pipeline = joblib.load('../模型构建/linear_predictor.pkl')

# 2. 查看模型信息
print("📋 模型信息:")


# 3. 获取模型组件
model = prediction_pipeline['model']
scaler = prediction_pipeline['scaler']
feature_names = prediction_pipeline['feature_names']

model = prediction_pipeline['model']
feature_names = prediction_pipeline['feature_names']

# 生成数学表达式
expression = f"y = {model.intercept_:.6f}"
for i, (coef, feature) in enumerate(zip(model.coef_, feature_names)):
    sign = " + " if coef >= 0 else " - "
    expression += f"{sign}{abs(coef):.6f} × {feature}"

print("\n📐 重新生成的公式:")
print(expression)


# 4. 准备新数据进行预测
# 注意：特征顺序必须与训练时一致
new_data = pd.DataFrame({
    '一混测水拟合值': [6.44],  # 示例值
    '二混加水流量': [2.47]     # 示例值
})


# 5. 预测步骤
# 5.1 标准化（与训练时相同的变换）
new_data_scaled = scaler.transform(new_data)

# 5.2 进行预测
predictions = model.predict(new_data_scaled)

# 6. 输出结果
print(f"\n🎯 预测结果:")
for i, (features, pred) in enumerate(zip(new_data.values, predictions)):
    print(f"样本{i+1}:")
    print(f"  特征值: {dict(zip(feature_names, features))}")
    print(f"  预测含水量: {pred:.4f}")
    print()