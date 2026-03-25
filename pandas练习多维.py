import pandas as pd
import numpy as np

# 场景：某班级的学生成绩数据如下，请完成以下任务：
# ● 计算每位学生的总分和平均分
# ● 找出数学成绩高于90分或英语成绩高于85分的学生
# ● 按总分从高到低排序，并输出前3名学生
data = {
    '姓名': ['张三', '李四', '王五', '赵六', '钱七'],
    '数学': [85,92,78,88,95],
    '英语': [90,88,85,92,80],
    '物理': [75,80,88,85,90]
}

scores = pd.DataFrame(data)
scores['总分'] = scores[['数学','英语','物理']].sum(axis=1)
scores[(scores['数学']>90) | (scores['英语']>85)]
# scores['总分'].sort_values().head(3).keys().tolist()
print(scores.sort_values('总分', ascending=False).head(3))




# 场景：某公司销售数据如下，请完成以下任务：
# ● 计算每种产品的总销售额（销售额 = 单价 x 销量）
# ● 找出销售额最高的产品
# ● 按销售额从高到低排序，并输出所有产品信息
data = {
    '产品名称': ['A', 'B', 'C', 'D'],
    '单价': [100,150,200,120],
    '销量': [50,30,20,40]
}
df = pd.DataFrame(data)
df["总销售额"] = df['单价'] * df['销量']
print(df['总销售额'])
print(df.sort_values('总销售额', ascending=False).head(1))
print(df.sort_values('总销售额', ascending=False))



# 场景：某电商平台的用户行为数据如下：
# ● 计算每位用户的总消费金额（消费金额 = 商品单价 x 购买数量）
# ● 找出消费金额最高的用户，并输出其所有信息
# ● 计算所有用户平均消费金额（保留2位小数）
# ● 统计电子产品的总购买数量
data = {
    '用户ID': [101,102,103,104,105],
    '用户名': ['Alice','Bob','Charlie','David','Eve'],
    '商品类别': ['电子产品','服饰','电子产品','家居','服饰'],
    '商品单价': [1200,300,800,150,200],
    '购买数量': [1,3,2,5,4]
}
money = pd.DataFrame(data)
money['总消费金额'] = money['商品单价'] * money['购买数量']
print(money['总消费金额'])
print(money.sort_values('总消费金额', ascending=False).head(1))
print(round(money['总消费金额'].mean(),2))
print(money['购买数量'].sum())