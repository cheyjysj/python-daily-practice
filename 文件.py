# 数据的导入
import pandas as pd

# CSV文件处理

#  pandas 中 read_xxx 的方法可以读入对应格式的文件,只有使用 read_excel 时，才能通过 sheet_name 参数指定读取哪一张表
df = pd.read_csv('C:/Users/sita9/Desktop/orders.csv')

print(df.head(5))
print(df.isnull().sum())

# 第一步：确保时间列是 datetime 类型 (如果还没转，必须先转)
df['payment_time'] = pd.to_datetime(df['payment_time'])

# 第二步：筛选出“成功”的订单 (这步很重要，不然会统计失败的单)
# 试图给 df_sucess 添加新列 day 时，Pandas 担心你可能无意中修改了原始数据 df，或者你的修改不会生效，所以发出警告提醒你。
# 3. 【关键修改】筛选数据并显式创建副本 (.copy())
# 这样 df_sucess 就是一个独立的 DataFrame，修改它不会影响 df，也不会报警告
df_sucess = df[df['status'] == '成功'].copy()
print(df_sucess.head(5))
df_sucess['day'] = df_sucess['payment_time'].dt.to_period('D')
print(df_sucess.head(5))

order_nums = df_sucess.groupby('day')['order_id'].count()
print(order_nums)

import matplotlib.pyplot as plt
from matplotlib import rcParams # 用于设置字体等属性

rcParams['font.sans-serif'] = ['SimHei'] # 导入字体，使其兼容中文

# 创建图表画布，设置大小
plt.figure(figsize=(10,5))

days = df_sucess['day'].unique()
# 绘制折线图
plt.plot(order_nums.index.astype(str) ,order_nums.values,
         label='产品A',  # 图例展示的信息
         color='orange', linestyle='--', # 设置折线的颜色、线型等样式
         marker='*', markersize=5   # 设置折线上的数据点的样式、大小
         )
# 添加标题
plt.title('每日订单数', fontsize=20)
# 添加坐标轴标签
plt.xlabel('日期', fontsize=10)
plt.ylabel('订单数', fontsize=10)
# 添加图例
plt.legend(loc='upper left') # loc 配置图例在图中的位置
# 添加背景网格线
# plt.grid(axis='x')  # 只展示x轴
plt.grid(True, # x,y轴都展示
         alpha=0.1,  # alpha设置透明度
         linestyle='--'  # 设置线的类型：-为实线，--为虚线
         )
# 设置坐标轴刻度
plt.xticks(fontsize=10, rotation=30) # 设置x轴刻度字体大小、逆时针旋转角度
plt.yticks(fontsize=10, rotation=30)
plt.show()