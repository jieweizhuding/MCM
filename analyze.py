import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 读取数据
data = pd.read_excel("data/Data.xlsx")
data.drop(columns=['序号','日期时间','一混测水仪表显示值','二混测水仪表显示值'],inplace=True)

# 只对原料添加量做处理
data[data.columns] = data[data.columns].clip(lower=0)


X_pre = data[['一混测水拟合值','一混加水流量','二混测水拟合值','二混加水流量', '1#混匀矿',
          '2#混匀矿', '3#混匀矿','4#混匀矿','5#铁精矿','6#铁精矿','7#焦炭','8#煤粉',
          '9#石灰石','10#石灰石','11#白云石','12#白云石','13#返矿','14#返矿','15#返矿','16#粉尘',
          '17#粉尘','18#生石灰','19#生石灰']]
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
y = (data['二混加水流量'])

X_pre['混匀矿']=X_pre['1#混匀矿']+X_pre['2#混匀矿']+X_pre['3#混匀矿']+X_pre['4#混匀矿']
X_pre['铁精矿']=X_pre['5#铁精矿']+X_pre['5#铁精矿']
X_pre['焦炭']=X_pre['7#焦炭']
X_pre['煤粉']=X_pre['8#煤粉']
X_pre['石灰石']=X_pre['9#石灰石']+X_pre['10#石灰石']
X_pre['白云石']=X_pre['11#白云石']+X_pre['12#白云石']
X_pre['返矿']=X_pre['13#返矿']+X_pre['14#返矿']+X_pre['15#返矿']
X_pre['粉尘']=X_pre['16#粉尘']+X_pre['17#粉尘']
X_pre['生石灰']=X_pre['18#生石灰']+X_pre['19#生石灰']
X_=X_pre[['一混测水拟合值','二混测水拟合值','一混加水流量','混匀矿','铁精矿','焦炭','煤粉','石灰石','白云石','返矿','粉尘','生石灰']]

df = X_.copy()
df['y'] = y

df = df[~(
    (df['一混加水流量'] < 0.8) &
    (df['混匀矿'] < 24.5) &
    (df['铁精矿'] < 11) &
    (df['焦炭'] < 0.6) &
    (df['煤粉'] < 1.25) &
    (df['石灰石'] < 0.425) &
    (df['白云石'] < 0.85) &
    (df['返矿'] < 8.5) &
    (df['粉尘'] < 0.35) &
    (df['生石灰'] < 1.4)
)]

X = df[['一混测水拟合值', '二混测水拟合值']]
y = df['y']

df1 = X.copy()
df1['y'] = y
# from sklearn.preprocessing import StandardScaler
#
# feature_cols = df.columns[:-1]  # X
# target_col = df.columns[-1]     # y
#
# scaler = StandardScaler()
#
# df_std = df.copy()
# df_std[feature_cols] = scaler.fit_transform(df[feature_cols])


df1.to_excel("data/Data_problem2.xlsx", index=False)

# # 计算相关系数
# corr = data.corr()
#
# # 画热力图
# plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
# plt.rcParams['axes.unicode_minus'] = False
#
# plt.figure(figsize=(10,8))
# sns.heatmap(corr, cmap="coolwarm", annot=False)
# plt.title("Correlation Heatmap")
# plt.show()
