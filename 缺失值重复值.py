import pandas as pd
import numpy as np

# 示例数据
df = pd.DataFrame({
    '语文成绩': [80, np.nan, 90, np.nan],
    '数学成绩': [np.nan, 85, 95, 88],
    '英语成绩': [70, 75, np.nan, 80]
})

# 查看缺失值
print('Series缺失值个数：', df['语文成绩'].isna().sum())
print('df每列缺失值个数：\n', df.isna().sum())
print('df每行缺失值个数：\n', df.isna().sum(axis=1))

# 剔除缺失值
print("--- 默认剔除 (只要有缺失就删行) ---")
print(df.dropna())

print("--- how='all' (全为空才删) ---")
print(df.dropna(how='all'))

print("--- thresh=2 (至少2个非空才保留) ---")
print(df.dropna(thresh=2))

print("--- axis=1 (剔除整列) ---")
print(df.dropna(axis=1))

print("--- subset (只看'语文成绩'列，为空则删行) ---")
print(df.dropna(subset=['语文成绩']))

# 配置项：防止数据类型下转时的静默警告 (针对较新版本的Pandas)
pd.set_option('future.no_silent_downcasting', True)

print("--- 指定常数填充 ---")
# 语文填20，英语填10
print(df.fillna({'语文成绩': 20, '英语成绩': 10}))

print("--- 均值填充 ---")
# 数学成绩填该列平均值
print(df.fillna(df[['数学成绩']].mean()))

print("--- 前向填充 (用前面的值补) ---")
print(df.ffill())

print("--- 后向填充 (用后面的值补) ---")
print(df.bfill())

data = {
    "name": ['alice', 'alice', 'bob', 'alice', 'jack', 'bob'],
    "age": [26, 25, 30, 25, 35, 30],
    "city": ['NY', 'NY', 'LA', 'NY', 'SF', 'LA']
}
df_dup = pd.DataFrame(data)

# 判断整行是否重复
print("--- 整行重复标记 ---")
print(df_dup.duplicated())

# 判断指定列(name)是否重复
print("--- 仅'name'列重复标记 ---")
print(df_dup.duplicated(subset=['name']))

# 剔除重复项
print("--- 默认去重 (保留第一次) ---")
print(df_dup.drop_duplicates())

print("--- 根据'name'列去重 (保留第一次) ---")
print(df_dup.drop_duplicates(subset=['name']))

print("--- 根据'name'列去重 (保留最后一次) ---")
print(df_dup.drop_duplicates(subset=['name'], keep='last'))

print("--- 根据'name'列去重 (所有重复的都删掉) ---")
print(df_dup.drop_duplicates(subset=['name'], keep=False))