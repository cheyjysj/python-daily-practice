# 某城市一周的最高气温为 [28, 30, 29, 31, 32, 30, 29]
# ● 计算平均气温、最高气温、最低气温
# ● 找出气温超过30度的天数
import numpy as np
temps = np.array([28, 30, 29, 31, 32, 30, 29])
print(temps)
print(f"该周的平均温度为{np.mean(temps)}")
print(f"该周的最高温度为{np.max(temps)}")
print(f"该周的最低温度为{np.min(temps)}")
print(f"该周温度超过30度的天数为{temps[temps>30].size}")

# 某班级5名学生的数学成绩为 [85, 90, 78, 92, 88]
# ● 计算成绩的平均分、中位数、标准差
# ● 将成绩从百分制转换为十分制
score = np.array([85, 90, 78, 92, 88])
print(score)
print(np.mean(score))
print(np.median(score))
print(np.round(np.std(score),decimals=2))
print(score*0.10)


#生成一个 3x4 的随机整数数组，范围 [0, 10)
# ● 计算每列的最大值和每行的最小值
# ● 将数组中的所有奇数替换为-1
int_num = np.random.randint(0,10,(3,4))
print(np.max(int_num,axis=0))
print(np.min(int_num,axis=1))
int_num[int_num%2==1]=-1
print(int_num)

# 创建一个1到12的一维数组，并转换为 3x4的二维数组
# ● 计算每行的和、每列的平均值
# ● 将数组展平为一维数组
num = np.random.randint(1.13,size=12)
print(num)
num1 = np.reshape(num,(3,4))
sum_num = np.sum(num1,axis=1)
mean_num = np.mean(num1,axis=0)
num = np.reshape(num,(12))

# 生成一个 5x5 的随机数组，范围 [0, 20)
# ● 找出数组中大于10的元素
# ● 将所有大于10的元素替换为0
arr = np.random.randint(0,20,(5,5))
print(arr[arr>10])
arr[arr>10] = 0

# 某公司6个月的销售额 (万元）为[120, 135, 110, 125, 130, 140]
# ● 计算销售额的总和、均值、方差
# ● 找出销售额最高的月份和最低的月份
money = np.array([120, 135, 110, 125, 130, 140])
print(money)
print(np.sum(money))
print(np.mean(money))
print(np.var(money))
max_money = np.argmax(money)+1
min_money = np.argmin(money)+1


# 给定数组[2,1,2,3,1,4,3]
# 找出数组中的唯一值并排序
# 计算每个唯一值出现的次数
arr1 = np.array([2,1,2,3,1,4,3])
print(arr1)
arr2 = np.unique(arr1)
print(arr2)
arr3 , counts = np.unique(arr1, return_counts=True)