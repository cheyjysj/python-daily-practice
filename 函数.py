# 定义函数，可以接收多值参数
def foo_multi(name, *scale, **properties):
    print(name)
    print(scale)
    print(properties)

# 调用多值函数
# 小明会被赋值给 name
# 剩下的 100, 78, 95, 80 这个元组会被赋值给scale
# 剩下的键值对 age=16, gender=True 这个字典会被赋值给prperties
ab = [1,2,4]
cd = {"age":"16", "gender":"True"}
foo_multi("小明", ab, cd)

# 多值参数计算任意多个数字求和
def sum_num(*args):
    total = 0
    for num in args:
        total += num
    return total
print(sum_num(1, 2, 3, 4, 5))

# 写一个简单函数，计算平均值(要考虑为0的情况)
def mean_num(*args):
    if not args:
        return 0
    total = 0
    for num in args:
        total += num
    return sum(args) / len(args)


from functools import reduce
a =[1,2,3,4,5]
b = reduce(lambda x,y:x+y, a)
print(b/len(a))


def mean_num_reduce(*args):
    if not args:
        return 0
    # 使用 reduce 求和
    total = reduce(lambda x, y: x + y, args)
    return total / len(args)

# 迭代器转换为列表（List）才能看到里面的内容。请使用 list() 函数包裹它们
result1 = map(lambda x:x**2, [2,3,4,5])
result2 = filter(lambda x:x%2 == 0, [2,3,4,5])
print(list(result1))
print(result2)