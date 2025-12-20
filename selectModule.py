import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf


# 1. 读取数据
df = pd.read_excel("data/Data_problem1.xlsx")
import re

def sanitize_col(col):
    # 替换所有非字母数字为下划线
    col = re.sub(r'\W+', '_', col)
    # 如果开头是数字，加前缀
    if re.match(r'^\d', col):
        col = 'col_' + col
    return col

df.columns = [sanitize_col(c) for c in df.columns]

# 3. 特征非线性变换
for col in df.columns:
    if col != '一混测水拟合值':  # 假设目标列为'y'
        df[f'{col}_sq'] = df[col]**2          # 平方
        df[f'{col}_sqrt'] = np.sqrt(np.abs(df[col]))  # 开方（取绝对值避免负数）
        df[f'{col}_log'] = np.log1p(np.abs(df[col])) # 对数（避免log(0)）
        df[f'{col}_sin'] = np.sin(df[col])    # 正弦

# 4. 构建 GLM 公式
# 包含原始特征和非线性变换特征
feature_cols = [col for col in df.columns if col != '一混测水拟合值']
formula = '一混测水拟合值 ~ ' + ' + '.join(feature_cols)

# 5. 拟合 GLM（高斯分布 + identity 链接，相当于线性回归）
glm_model = smf.glm(formula=formula, data=df, family=sm.families.Gaussian()).fit()

# 6. 输出结果
# print(glm_model.summary())

# # 7. 保存处理后的数据和预测结果
# df['y_pred'] = glm_model.predict(df)
# df.to_csv("data/module", index=False)

# 获取系数表
summary_table = glm_model.summary2().tables[1]  # summary2() 更易处理

# 筛选出显著特征（p < 0.05）
significant_features = summary_table[summary_table['P>|z|'] < 0.05]

# 排除截距
significant_features = significant_features.drop('Intercept', errors='ignore')

print(significant_features[['Coef.', 'P>|z|']])

