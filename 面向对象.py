class Person(object):
# 这里就是初始化你将要创建的实例的属性
    def __init__(self,hight,weight,age):
        self.hight = hight
        self.weight = weight
        self.age = age

# 定义你将要创建的实例所有用的技能
    def youqian(self):
        print('你拥有有钱的技能')

    def eat(self):
        print('you can eat')

# 开始创建实例
zhangsan=Person(170,50,29)
lisi = Person(175,100,30)

# 你的实例开始使用它的技能
zhangsan.youqian()
lisi.eat()

# __init__ 方法的主要作用,就是初始化你的属性,这些属性,在上帝初始化你的时候就要赋予给你,
# 比如zhangsan = Person(170,29,50)这时上帝就把你创造出来了，也就是实例化了你，
# 然后，你到底有哪些技能呢，这就看有没有在类里面定义了，如果有定义吃饭的技能，那么你就可以调用吃饭的技能来吃饭




# 使用类提供的公开方法（Setter）
class Animal:
    def __init__(self, name):
        self.__name = name

    # 提供一个公开的接口来修改
    def set_name(self, new_name):
        if not isinstance(new_name, str):
            raise ValueError("名字必须是字符串！")
        self.__name = new_name  # 在内部调用，触发改名，真正修改了 _Animal__name

    # 2. 获取名字 (Getter) - 不需要参数，返回当前名字
    def get_name(self):
        return self.__name
sheep = Animal('喜羊羊')
sheep.set_name('灰太狼')  # ✅ 正确：调用了内部方法，真正改掉了数据

# 第一步：修改名字 (必须传入参数)
sheep.set_name('灰太狼')

# 第二步：打印名字 (调用 get_name 获取值)
print(sheep.get_name())

# 输出：'灰太狼' (成功修改！)


# 请把下面的Student对象的gender字段对外隐藏起来，用get_gender()和set_gender()代替，并检查参数有效性：
class Student(object):
    def __init__(self, name, gender):
        self.name = name
        self.__gender = gender

    def get_gender(self):
        return self.__gender

    def set_gender(self, new_gender):
        if new_gender not in ['male', 'female']:
            raise ValueError("性别必须是'male'或者 'female'！")
        self.__gender = new_gender


# 测试:
bart = Student('Bart', 'male')
if bart.get_gender() != 'male':
    print('测试失败!')
else:
    bart.set_gender('female')
    if bart.get_gender() != 'female':
        print('测试失败!')
    else:
        print('测试成功!')
