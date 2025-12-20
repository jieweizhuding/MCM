from mpmath.libmp import ln10_fixed
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import pandas as pd
import numpy as np

data = pd.read_excel("data/Data_problem1_del.xlsx")

W = data.iloc[:, 1:-1].values   # W1~Wk
F = data.iloc[:,0].values           # 加水流量
M = data.iloc[:,-1].values           # 含水量（真实）


y = M * (W.sum(axis=1) + F) - F
X = W

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 建模
model = LinearRegression()
model.fit(X_train, y_train)


# 系数
beta = model.coef_

numerator = X @ beta + F
denominator = X.sum(axis=1) + F

M_pred = numerator / denominator

S = W.sum(axis=1) + F  # S = 每行W的和 + F
# 2. 原始物理预测
M_phy = (W @ beta + F) / S  # 物理模型预测

# 3. 二次回归修正
# 目标是 M / M_phy 对 S 做线性回归
X_corr = np.column_stack([np.ones(len(S)), S])  # 构造设计矩阵 [1, S]
y_corr = M / M_phy  # 目标变量

# 最小二乘拟合
coef = np.linalg.lstsq(X_corr, y_corr, rcond=None)[0]
a, b = coef

# 4. 计算修正后的预测值
M_pred_corr = (a + b * S) * M_phy


from sklearn.metrics import r2_score, mean_squared_error

r2 = r2_score(M, M_pred_corr)
rmse = np.sqrt(mean_squared_error(M, M_pred_corr))

print("R2 =", r2)
print("RMSE =", rmse)


import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


# # 排序
# import numpy as np
# indices = np.argsort(np.abs(beta))[::-1]
#
# # 回归系数可视化
# plt.figure(figsize=(10,6))
# plt.bar(
#     [X.columns[i] for i in indices],
#     beta[indices]
# )
# plt.xticks(rotation=90)
# plt.ylabel("标准化回归系数")
# plt.title("各原料对一混含水率影响的权重分析")
# plt.tight_layout()
# plt.show()


plt.figure()
plt.scatter(M, M_pred_corr)
plt.plot([M.min(), M.max()], [M.min(), M.max()])
plt.xlabel("Measured M")
plt.ylabel("Predicted M")
plt.title("Measured vs Predicted Moisture")
plt.show()


residual = M - M_pred_corr

plt.figure()
plt.scatter(M_pred_corr, residual)
plt.axhline(0)
plt.xlabel("Predicted M")
plt.ylabel("Residual")
plt.title("Residual Analysis")
plt.show()



# # 自变量
# X_pre = data[['一混加水流量', '1#混匀矿',
#           '2#混匀矿', '3#混匀矿','4#混匀矿','5#铁精矿','6#铁精矿','7#焦炭','8#煤粉',
#           '9#石灰石','10#石灰石','11#白云石','12#白云石','13#返矿','14#返矿','15#返矿','16#粉尘',
#           '17#粉尘','18#生石灰','19#生石灰']]
# X_pre['混匀矿']=X_pre['1#混匀矿']+X_pre['2#混匀矿']+X_pre['3#混匀矿']+X_pre['4#混匀矿']
# X_pre['铁精矿']=X_pre['5#铁精矿']+X_pre['5#铁精矿']
# X_pre['焦炭']=X_pre['7#焦炭']
# X_pre['煤粉']=X_pre['8#煤粉']
# X_pre['石灰石']=X_pre['9#石灰石']+X_pre['10#石灰石']
# X_pre['白云石']=X_pre['11#白云石']+X_pre['12#白云石']
# X_pre['返矿']=X_pre['13#返矿']+X_pre['14#返矿']+X_pre['15#返矿']
# X_pre['粉尘']=X_pre['16#粉尘']+X_pre['17#粉尘']
# X_pre['生石灰']=X_pre['18#生石灰']+X_pre['19#生石灰']
#
# X=X_pre[['一混加水流量','混匀矿','铁精矿','焦炭','煤粉','石灰石','白云石','返矿','粉尘','生石灰']]
#

# X=  data.iloc[:,:-1]
# cols_to_transform = [
#                      # '一混加水流量',
#                      # '混匀矿',
#                      '铁精矿',
#                      '焦炭',
#                      # '煤粉',
#                      '石灰石',
#                      # '白云石',
#                      # '返矿',
#                      '粉尘',
#                      # '生石灰'
#                      ]
# import numpy as np
# for col in cols_to_transform:
#     X[f'{col}_sqrt'] = X[col].apply(lambda x: x**(-1) if x != 0 else 0)

# # 因变量
# y = data.iloc[:,-1]*(X.sum(axis=1))

# # 划分训练集和测试集
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42
# )
#
# # 建模
# model = LinearRegression()
# model.fit(X_train, y_train)

# # 预测
# y_pred = model.predict(X_test)

# # 把预测结果转成 Series，索引对齐
# y_pred_series = pd.Series(y_pred, index=X_test.index, name='y_pred')
# # 合并输入与预测结果
# result_df = X_test.copy()
# result_df['y_pred'] = y_pred_series
# result_df['y_true'] = y_test
# # 筛选预测值小于 4 的样本
# low_pred_df = result_df[(result_df['y_pred'] < 4) & (result_df['y_pred']>1)]
# print(low_pred_df)

from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import numpy as np

# r2 = r2_score(y_test, y_pred)
# rmse = np.sqrt(mean_squared_error(y_test, y_pred))
# mae = mean_absolute_error(y_test, y_pred)
#
# print(r2, rmse, mae)

#
# import matplotlib.pyplot as plt
# plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
# plt.rcParams['axes.unicode_minus'] = False
#
# # 排序
# import numpy as np
# indices = np.argsort(np.abs(coef))[::-1]
#
# # 回归系数可视化
# plt.figure(figsize=(10,6))
# plt.bar(
#     [X.columns[i] for i in indices],
#     coef[indices]
# )
# plt.xticks(rotation=90)
# plt.ylabel("标准化回归系数")
# plt.title("各原料对一混含水率影响的权重分析")
# plt.tight_layout()
# plt.show()
#
# # 真实值与预测值的散点图
# plt.figure(figsize=(6,6))
# plt.scatter(y_test, y_pred, alpha=0.6)
# plt.plot([y_test.min(), y_test.max()],
#          [y_test.min(), y_test.max()],
#          'r--')
#
# plt.xlabel("实际一混含水率")
# plt.ylabel("预测一混含水率")
# plt.title("实际值与预测值对比")
# plt.tight_layout()
# plt.show()
# #
# # 残差分布图
# residuals = y_test - y_pred
#
# plt.figure(figsize=(6,4))
# plt.scatter(y_pred, residuals, alpha=0.6)
# plt.axhline(0, color='r', linestyle='--')
#
# plt.xlabel("预测值")
# plt.ylabel("残差")
# plt.title("残差分布图")
# plt.tight_layout()
# plt.show()
