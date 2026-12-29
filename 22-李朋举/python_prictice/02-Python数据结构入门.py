'''
2 数据结构
---    字符串、列表[]、字典{}    ---
              元组()、集合{}
'''

'''
2.1 字符串-str
    字符串的常见表达形式为:单引号、多引号、三引号
'''

'''
字符串-索引
    tr[index] ->  获取字符串中指定位置的元素 ，index代表字符串的索引或者下标，从0开始
                h e l l o
                0 1 2 3 4
    字符申的长度 Len(str)
    获取最后一个元素 str[Len(my_str)-1]:长度函数-1             
'''
my_str = 'hello'
# 获取字符串中指定位置的元素str[index]，index代表字符串的索引或者下标，从0开始
print(my_str[0])
# 字符申的长度 Len(str)
print(len(my_str))
# 获取最后一个元素
print(my_str[len(my_str) - 1])

'''
字符串-切片
    可以通过下标获取对应的元素，若是截取部分内容就要使用到“切片”，常见的字符串、列表、元组都支持切片
    [起始位置:结束位置:步进] 左闭右开
        ->    str[x，y] -> 从x开始截取到y，如果大于字符申的最大长度，则截取到最后
        ->    str[x:]  -> 从x开始截取到最后
'''
# hello
print(my_str[1:7])
print(my_str[1:])

'''
字符串-统计字符串出现的次数
     mystr.count(str, start=0, end=len(mystr)) -> 返回str在start和end之间在 mystr里面出现的次数
'''
mystr = 'hello badou hi badou'
print(mystr.count('badou'))

'''
2.2 列表 -> [value1, value2, value3]
    即"list”，是一种 有序集合 ，可以进行添加和删除，书写在方括号之间，
        使用逗号间隔，列表中的数据类型未必相同，如 list=[109,刘秀,1.75]
'''
'''
列表访问 -> list[index]
    通过索引来访问列表中元素，索引从0开始, list[0]获取第一个集合元素。
    len(my_list)-1 -> 获取最后一个元素 或者 直接使用-1，获取最后一个元素
'''
my_list = [101, '刘熙', 1.8]
print(my_list[0])
'''
添加元素 -> list.append(元素) 
    列表中存放的数据是可以进行修改的，比如"增”、"删”、"改”"，通过append可以向列表添加元素。
'''
my_list = [101, '刘曦', 1.74]
print(my_list.append(90))
'''
删除元素 -> del/pop/remove
    del:根据下标进行删除
    pop:删除最后一个元素
    remove:根据元素的值进行删除
'''
del_list = ['李华', '柳北', '张可']
del del_list[0]
print(del_list)
del_list.pop()
print(del_list)
del_list.remove('柳北')
print(del_list)
'''
修改元素 -> list.[i] = 新元素
    通过下标来确定要修改的是哪个元素，然后才能进行修改。
'''
my_list = [101, '刘曦', 1.74]
my_list[0] = 102
print(my_list)
'''
查找元素 -> in / not in 
    in(存在)，如果存在那么结果为true，否则为false
    notin(不存在)，如果不存在那么结果为true，否则false
'''
my_list = ['李华', '刘曦', '张可可']
if '李华' in my_list:
    print('该用户已经存在')

'''
for循环 -> for value in myList:
'''
myList = [1, 2, 3, 4, 5]
for value in myList:
    print(value)
for index, value in enumerate(myList):
    print(index, value)
print(2 in myList)
print(6 not in myList)
'''
while循环 -> 为了更有效率的输出列表的每个数据，可以使用循环来完成
'''
my_list = ['李华', '刘曦', '张可可']
length = len(my_list)
i = 0
while i < length:
    print(my_list[i])
    i += 1

'''
2.3 字典 -> {key1:value1, key2:value2, key3:value3}
            字典是一个数据存储模型，可以存储多种数据类型
'''
'''
添加元素 -> d[key] = value
           如果'键'存在字典中就修改，不存在就新增这个元素
'''
d = {'李逵': 89, '剑圣': 90, '嫦娥': 81}
d['猪八戒'] = 66
print(d)
'''
删除元素 -> del d[key] 
'''
del d['剑圣']
print(d)
'''
修改元素 -> d[key] = value
'''
d['李逵'] = 70
print(d)
'''
查询元素 -> d[key]
'''
print(d['嫦娥'])
'''
键值对个数 -> len(d)
'''
print(len(d))
'''
返回包含字典所有key的列表 d.keys
返回包含字典所有value的列表 d.values
返回包含字典所有key:value的列表 d.items
'''
print(d.keys())
print(d.values())
print(d.items())
'''
遍历 -> 
'''
for key, value in d.items():
    print("key:%s, value:%s" % (key, value))

'''
2.4 元组 -> 不能直接 修改、删除 元素
    元组与列表类似，不同之处在于元组的元素不能修改。也可进行分片和连接操作.元组使用小括号，列表使用方捨号。
'''
my_tuple = (1, 2, 'abe')
print(my_tuple[2])

'''
2.5 集合(set) -> 无序的不重合的元素序列, 使用{} 或者 set()创建集合
        {元素1， 元素2， ...}
'''
my_set = {1, 2, 'hello', '明天'}
# 不支持下标赋值  my_set[0] = '你好'  XXX
# 通过遍历获取数据 - 结果无序不重复
for key, value in enumerate(my_set):
    print(key, value)
'''
0 hello
1 1
2 2
3 明天
'''
my_list = {}








