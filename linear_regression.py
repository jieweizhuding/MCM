from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import pandas as pd
from sklearn.preprocessing import StandardScaler

data = pd.read_excel("data/Data.xlsx")
data.drop(columns=['序号','日期时间'],inplace=True)

# 自变量（示例）
X = data[['一混加水流量', '二混加水流量', '1#混匀矿',
          '2#混匀矿', '3#混匀矿','4#混匀矿','5#铁精矿','6#铁精矿','7#焦炭','8#煤粉',
          '9#石灰石','10#石灰石','11#白云石','12#白云石','13#返矿','14#返矿','15#返矿','16#粉尘',
          '17#粉尘','18#生石灰','19#生石灰']]
# 因变量
y = data['二混测水拟合值']

# 标准化
scaler = StandardScaler()
X_std = scaler.fit_transform(X)

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    X_std, y, test_size=0.2, random_state=42
)

# 建模
model = LinearRegression()
model.fit(X_train, y_train)

# 预测
y_pred = model.predict(X_test)

# 系数
coef = model.coef_

# 排序
import numpy as np
indices = np.argsort(np.abs(coef))[::-1]
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 回归系数可视化
plt.figure(figsize=(10,6))
plt.bar(
    [X.columns[i] for i in indices],
    coef[indices]
)
plt.xticks(rotation=90)
plt.ylabel("标准化回归系数")
plt.title("各原料对二混含水率影响的权重分析")
plt.tight_layout()
plt.show()

# 真实值与预测值的散点图
plt.figure(figsize=(6,6))
plt.scatter(y_test, y_pred, alpha=0.6)
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         'r--')

plt.xlabel("实际二混含水率")
plt.ylabel("预测二混含水率")
plt.title("实际值与预测值对比")
plt.tight_layout()
plt.show()

# 残差分布图
residuals = y_test - y_pred

plt.figure(figsize=(6,4))
plt.scatter(y_pred, residuals, alpha=0.6)
plt.axhline(0, color='r', linestyle='--')

plt.xlabel("预测值")
plt.ylabel("残差")
plt.title("残差分布图")
plt.tight_layout()
plt.show()
