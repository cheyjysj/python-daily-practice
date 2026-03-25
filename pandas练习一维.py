###########SERIES##############

import pandas as pd
import numpy as np
# 创建一个包含10名学生数学成绩的Series，成绩范围在50-100。
# ● 计算平均分、最高分、最低分
# ● 找出高于平均分的学生人数
score = pd.Series(np.random.randint(50,101,10),
                  index=[i for i in range(1,11)], name="数学成绩")
print(score)
print(score.mean())
print(score.max())
print(score.min())
print(score[score>score.mean()].count())



# 给定某城市一周每天的最高温度Series，完成以下任务：
# ● 找出温度超过30度的天数
# ● 计算平均温度
# ● 将温度从高到低排序
# ● 找出温度变化最大的两天
temperatures = pd.Series([28,31,29,32,30,27,33],
                         index=['周一','周二','周三','周四','周五','周六','周日'])
print(temperatures)
print(temperatures[temperatures>30].count()) # numpy没有count
print(temperatures.mean())
print(temperatures.sort_values(ascending=False))
# .keys().tolist()提取索引并转为列表
diff = temperatures.diff()
diffnum = diff.abs()
print(diffnum.sort_values(ascending=False).head(2).keys().tolist())


# 给定某股票连续10个交易日的收盘价Series：
# ● 计算每日收益率（当日收盘价/前日收盘价-1）
# ● 找出收益率最高和最低的日期
# ● 计算波动率（收益率的标准差）
prices = pd.Series([102.3,103.5,105.1,104.8,106.2,107.0,106.5,108.1,109.3,110.2],
                   index=pd.date_range(start='2023-01-01', periods=10),
                   name='收盘价')

a = prices.pct_change() # 计算收益率
print('收益率：\n', a)
print('收益率最高的日期：', a.idxmax()) # 获取最大值的索引
print('收益率最低的日期：', a.idxmin()) # 获取最小值的索引
print('波动率：', a.std())




# 某产品过去12个月的销售量Series：
# ● 计算季度平均销量
# ● 找出销量最高的月份
# ● 计算月环比增长率
# ● 找出连续增长超2个月的月份
sales = pd.Series([120,135,145,160,155,170,180,175,190,200,210,220],
                  index=pd.date_range(start='2022-01-01', periods=12, freq='MS'),
                  name='销量')
# date_range中：D-天，MS-月（月初），ME-月（月末），QS-季度（季度初），QE-季度（季度末），YS-年（年初），YE-年（年末）。
print(sales.resample('QS').mean())
print(sales.idxmax())
print(sales.pct_change())
a=sales.pct_change()
# 判断哪些月份是增长的，将月份Series转换为布尔型Series
b = a>0
# 通过rolling函数（窗口滚动条），将Series按每3个月分组
# 因为True会转换为数字1，所以只要sum结果为3就表示这个窗口内的3个月都是增长的
print('连续增长超过2个月的月份：',b[b.rolling(3).sum()==3].keys().tolist())

# 某商店每小时销售额Series：
# ● 按天重采样计算每日总销售额
# ● 计算每天营业时间(8:00-22:00)和非营业时间的销售额比例
# ● 找出销售额最高的3个小时
np.random.seed(42)
hourly_sales = pd.Series(np.random.randint(10, 100, 24),
                         index=pd.date_range(start='2025-01-01', periods=24,freq='h'),
                         name='销售额')
print(hourly_sales.resample('D').sum())
a = hourly_sales.between_time('8:00','22:00')
b = hourly_sales.sum() - a.sum()
print(a.sum()/b)
print(hourly_sales.sort_values(ascending=False).head(3).keys().tolist())

