from functools import reduce  # 虽然这里没用到reduce，但习惯上导入


# --- 辅助函数定义 ---

# 1. 生成奇数序列的生成器 (3, 5, 7, 9, 11, ...)
def _odd_iter():
    n = 1
    while True:
        n = n + 2
        yield n


# 2. 筛选规则工厂：返回一个“不能被 n 整除”的判断函数
def _not_divisible(n):
    # 返回一个 lambda 函数：如果 x % n > 0 (不能整除)，则保留
    return lambda x: x % n > 0


# --- 核心素数生成器 ---

def primes():
    yield 2  # 第一步：直接产出唯一的偶数素数 2

    # 第二步：初始化原始数据流 (3, 5, 7, 9, 11, 13, 15, 17, 19, 21...)
    it = _odd_iter()

    while True:
        # 第三步：从当前的流中取出第一个数
        # 为什么它一定是素数？因为之前所有的过滤器已经把小于它的倍数都筛掉了
        n = next(it)

        yield n  # 第四步：把这个素数交给用户

        # 第五步：【最关键的一步】重构数据流
        # 创建一个新的过滤器，把当前流中所有是 n 的倍数的数都扔掉
        # 注意：it 被重新赋值了，新的 it 包裹在旧的 it 外面
        it = filter(_not_divisible(n), it)


# --- 测试与使用 ---

if __name__ == '__main__':
    print("开始生成 100 以内的素数：")
    count = 0
    for p in primes():
        if p < 100:
            print(p, end=' ')
            count += 1
        else:
            break
    print(f"\n共找到 {count} 个素数。")

    # 演示：手动查看前几个步骤的过滤逻辑
    print("\n--- 内部逻辑演示 ---")
    g = primes()
    print(f"第1个素数: {next(g)}")  # 2
    print(f"第2个素数: {next(g)}")  # 3 (此时流里过滤了2的倍数，但奇数流本来就没有2的倍数)
    print(f"第3个素数: {next(g)}")  # 5 (此时流里过滤了3的倍数：9, 15, 21...被移除)
    print(f"第4个素数: {next(g)}")  # 7 (此时流里过滤了5的倍数：25, 35...被移除)