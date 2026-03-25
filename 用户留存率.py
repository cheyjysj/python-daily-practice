import pandas as pd
import numpy as np

# 模拟数据：用户登录日志
data = {
    'user_id': [1, 1, 1, 2, 2, 3, 3, 3, 4, 5],
    'login_date': [
        '2023-10-01', '2023-10-02', '2023-10-05',  # 用户1: 1号来，2号来(次日留存), 5号来
        '2023-10-01', '2023-10-03',                # 用户2: 1号来，3号来(非次日)
        '2023-10-02', '2023-10-03', '2023-10-04',  # 用户3: 2号来，3号来(次日), 4号来
        '2023-10-01',                              # 用户4: 1号来，只来一次
        '2023-10-05'                               # 用户5: 5号来，新用户
    ]
}

df = pd.DataFrame(data)
df['login_date'] = pd.to_datetime(df['login_date'])

print("原始数据：")
print(df)

# 按 user_id 分组，取 login_date 的最小值
user_cohorts = df.groupby('user_id')['login_date'].min().reset_index()
user_cohorts.rename(columns={'login_date': 'cohort_date'}, inplace=True)

print("\n用户同期群表 (每个用户的首次登录时间)：")
print(user_cohorts)

# 左连接：以原表 df 为主，匹配 user_cohorts 的信息
merged_df = pd.merge(df, user_cohorts, on='user_id', how='left')

# 计算时间差：当前登录日期 - 首次登录日期 = 第几天 (Timedelta)
merged_df['days_diff'] = (merged_df['login_date'] - merged_df['cohort_date']).dt.days

print("\n合并并计算天数差后的数据：")
print(merged_df)


# 使用 pivot_table 进行透视
# index: 同期群日期 (行)
# columns: 过了几天 (列)
# values: 用户ID (用于计数)
# aggfunc: 'nunique' (去重计数，防止用户一天登录多次被算作多人)
retention_table = pd.pivot_table(
    merged_df,                # 1. 【原材料】：那本长长的流水账
    values='user_id',         # 2. 【要统计什么】：我要数“用户ID” (不是数行数，是数人)
    index='cohort_date',      # 3. 【行标题】：把“首次登录日期”放在最左边当行名
    columns='days_diff',      # 4. 【列标题】：把“第几天”(0,1,2...) 放在最上面当列名
    aggfunc='nunique',        # 5. 【怎么算】：对格子里的 user_id 进行“去重计数”
                              #    (如果用户1在第1天登录了2次，nunique只算1个人)
    fill_value=0              # 6. 【填空】：如果某个格子没数据(比如没人第5天来)，填0而不是NaN
)

print("\n留存用户数统计表 (绝对值)：")
print(retention_table)

# 获取第0天的用户数 (分母)
cohort_sizes = retention_table[0]

# 计算留存率：每一行除以对应的第0天人数
# axis=0 表示按行索引对齐进行除法
retention_rate = retention_table.div(cohort_sizes, axis=0)

# 格式化为百分比显示 (可选)
retention_rate_pct = retention_rate.applymap(lambda x: f"{x:.2%}")

print("\n用户留存率表：")
print(retention_rate)
# print(retention_rate_pct) # 如果想看百分比字符串