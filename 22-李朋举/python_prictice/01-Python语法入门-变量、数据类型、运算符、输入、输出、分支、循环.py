'''
1 变量、数据类型、运算符、输入、输出、分支、循环
'''

'''
1.1 变量：存储程序数据的容器，python是【弱类型】语言，根据数据自动推断数据类型
'''
# 定义变量
name = '李鹏举'
# 打印变量数据
print(name)
# 打印变量数据类型
print(type(name))

'''
1.2 常见的数据类型有int、long、float、布尔类型、string、list、tuple等，
    可以用type(变量的名字)，来查看变量的类型
'''
age = 25
print(type(age))
6
'''
1.3 格式化输入输出, %s是占位符号, 后面跟上实际值 %name
    %s输出字符串
    %d输出整型数字
    %f 输出浮点数字
    %x输出16进制数据
'''
name = "小明"
print("你好，%s！" % name)
width = 640
print("图片宽度是 %d 像素" % width)
price = 3.5
print("单价是 %f 元" % price)  # 输出：单价是 3.500000 元
print("单价是 %.2f 元" % price)  # 输出：单价是 3.50 元
value = 255
print("十进制写法：%d" % value)  # 输出：十进制写法：255
print("十六进制写法：%x" % value)  # 输出：十六进制写法：ff

'''
判断-if-else
python写法
java写法：
    if (条件) {
        // 条件为 true 时执行
    } else {
        // 条件为 false 时执行
    }
'''
chePiao = 1  # 用1代表有车票，0代表没有车票
if chePiao == 1:
    print("有车票，可以上火车")
else:
    print("没有车票，不能上车")

'''
while循环语法
    while 条件:
    条件满足时，做的事情1
    条件满足时，做的事情2
    条件满足时，做的事情3
    ...(省略)...
'''
i = 0
while i < 5:
    print("当前是抄写第%d遍笔记" % (i + 1))
    print("i=%d" % i)
    i += 1

'''
for循环
for循环同样可以进行类似于while循环语法，但是它还可以进行字符串的遍历
'''
goods = ['冰箱', '电脑', '洗衣机']
for i in goods:
    print(i)

'''
break语句用于提前退出循环语句
'''
for i in [1, 2, 3, 4, 5]:
    print('----------')
    print(i)
    if i == 3:
        break

'''
continue
用来结束本次循环，紧接着执行下一次的循环
'''
for i in range(5):
    print('======')
    if i == 2:
        continue
    print(i)
