from functools import reduce

DIGITS = {'0': 0, '1': 1, '2': 2, '3': 3, '4': 4, '5': 5, '6': 6, '7': 7, '8': 8, '9': 9}

def str2int(s):
    def fn(x, y):
        return x * 10 + y
    def char2num(s):
        return DIGITS[s]
    return reduce(fn, map(char2num, s))

# 11111利用map()函数，把用户输入的不规范的英文名字，变为首字母大写，其他小写的规范名字。
# 输入：['adam', 'LISA', 'barT']，输出：['Adam', 'Lisa', 'Bart']：
def normalize(name):
    name = name[0].upper() + name[1:].lower()
    return name

# 测试:
L1 = ['adam', 'LISA', 'barT']
L2 = list(map(normalize, L1))
print(L2)

# 22222Python提供的sum()函数可以接受一个list并求和，请编写一个prod()函数，
# 可以接受一个list并利用reduce()求积：
def prod(L):
    return reduce(lambda x, y: x * y, L)
    pass

print('3 * 5 * 7 * 9 =', prod([3, 5, 7, 9]))
if prod([3, 5, 7, 9]) == 945:
    print('测试成功!')
else:
    print('测试失败!')



# 3333利用map和reduce编写一个str2float函数，
# 把字符串'123.456'转换成浮点数123.456：

from functools import reduce

# 1. 定义数字映射表 (不需要包含 '.', 因为我们要分开处理)
DIGITS = {'0': 0, '1': 1, '2': 2, '3': 3, '4': 4, '5': 5, '6': 6, '7': 7, '8': 8, '9': 9}


# 2. 定义字符转数字的辅助函数 (放在前面)
def char2float(s):
    return DIGITS[s]
def str2float(s):
    # 3. 以小数点为界，分割字符串
    parts = s.split('.')
    integer_part = parts[0]
    decimal_part = parts[1] if len(parts) > 1 else ''

    # 4.计算整数部分
    integer_num = reduce(lambda x, y: x * 10 + y, map(char2float, integer_part))

    # 5.小数部分变为456
    if decimal_part:

        decimal_num = reduce(lambda x, y: x * 10 + y, map(char2float, decimal_part))
        decimal_num = decimal_num / (10**len(decimal_part))
    else:
        decimal_num = 0.0

    # 6. 合并
    return integer_num + decimal_num


# 测试代码
print('str2float(\'123.456\') =', str2float('123.456'))
if abs(str2float('123.456') - 123.456) < 0.00001:
    print('测试成功!')
else:
    print('测试失败!')