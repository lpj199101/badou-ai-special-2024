'''
数据结构:
    函数： 定义， 调用， 参数， 返回值， 局部变量， 全局变量
'''
'''
定义： 将独立功能的代码块组织为一个小模块，提高编写的效率记忆代码的复用。
            def 函数名(参数[可选])：         # 
                功能代码                    # 功能代码
                pass                       # 表示该函数什么也不做
'''

'''
1.参数：在定义函数的时候可以让函数接收数据，使函数更通用。
     比如想让它计算哪两个数的和就让它计算哪两个数的和，定义了参数就可以解决这个问题。
        1.1. 必需参数: 顺序和数量要和声明的一致
        1.2. 关键字参数: 用参数名匹配参数值，顺序可调整自行判断
            1.3. 默认参数：没有传入则使用默认值，多个参数则按顺序赋值
                1.4. 不定长参数：*args元组，**kargs字典
'''
'''
 1.1.必需参数: 顺序和数量要和声明的一致
              必需参数须以正确的顺序传入函数。调用时的数量必须和声明时的一样。
'''
# 定义函数，声明参数str
def print1(str):
    print(str)
    return
# 调用函数，按照声明的顺序和数量传入参数，否则报错。
print1('你好')
'''
1.2.关键字参数: 顺序可调整自行判断匹配
               关键字参数和函数调用关系紧密，函数调用使用关键字参数来确定传入的参数值。
'''
# 定义函数，声明参数str
def print2(str):
    print(str)
    return
# 调用函数，根据参数名匹配参数值。
print2(str='你好')
'''
1.3.默认函数：传参则使用，不传则使用默认参数 
             如果没有传递参数，则会使用默认参数,按顺序赋值给参数。
'''
def sum_num2(num1 = 1, num2 = 2):
    result = num1 + num2
    return result
re2 = sum_num2(2)
print(re2)
'''
1.4.不定长参数
'''
# 不定长必选参数(*args)
def sum_num(*args):
    print(args, type(args))
    result = 0
    for value in args:
        result += value
    return result
re = sum_num(1, 2, 3, 4)
print(re)
# 不定长关键字参数(**args)字典
def sum_sum(**kargs):
    print(kargs, type(kargs))
    for key, value in kargs.items():
        print(key, value)
sum_sum(num = 1, num2 = 2)

'''
2.返回值: 是程序中函数完成一件事情后，最后给调用者的结果
'''
# 无参数，没有返回值
def show():
    print('hello world')
#调用，不需传参
show()

# 形参: 有参数，没有返回值
def show(name,age):
    print('名字%s,年龄 %d'%(name,age))
#调用 传入实参
show('张三',28)

# 无参数，有返回值 函数由return 调用可接结果
def showl():
    return 'hello world'
#调用，不禽要传参，可接结果
str = showl()

# 有参数，有返回值
def show2(name,age):
    return '名字%s,年龄 %d' %(name,age)
#调用
str2 = show2('张三',15)
print(str2)

'''
3.局部变量、全局变量
  局部变量(Local Variables)：
        局部变量是在 函数内部 定义的变量，它们只在该函数内部有效，当函数执行结束后，这些变量就会被销毁，
  全局变量(GLobal Variables) 尽量使用大写或者 global_variable
        全局变量是在 函数外部 定义的变量，它们在整个程序中都有效。全局变量的作用域是整个程序。
'''
# 局部变量
def test_function():
    local_variable = 'Im a local variable'
    print(local_variable)
test_function()
# print(local_variable) XXX
# 全局变量
global_variable = 'Im a global variable'
def test_function1():
    print(global_variable)
test_function1()
print(global_variable)














