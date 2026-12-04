#!/usr/bin/python
# -*- coding: utf-8 -*-

import numpy as np
import cv2

'''
双线性插值(bilinear interpolation)
   通过双线性插值的方法算出dst中每一个像素点的像素值：是通过dst像素点的坐标对应到src图像当中的坐标，然后通过双线性插值的方法算出src中相应坐标的像素值
   双线性差值法的计算比最邻近插值法复杂，计算量较大，但没有灰度不连续的缺点，图像看起来更光滑。
'''

'''
公式： 原图位置 = (目标位置 + 0.5) * 原图尺寸 / 目标尺寸 - 0.5
        src_x  = (dst_x + 0.5) * scale_x - 0.5
                       
缩放图片，就是给新图片的每个像素，去原图【找位置、算颜色】。
    1. 找位置：新图片的这个点，对应原图哪里？
          目标图中的像素              原图中的对应位置
    
             □                            ●─────●
             P          ─────→            │  P  │
                                          ●─────●
          映射后，P 可能落在原图像素之间。那里没有现成的颜色，就需要估算。
    2. 算颜色：用周围四个像素，越靠近谁，谁的贡献越大
          下面用一个灰度通道举例，四个邻居的值是 10、20、30、40。点击按钮，观察 P 移动后，各个邻居的贡献怎样变化：
          --------------------------------------------------
          □10                                           □20
                    □P点
                        
          
          □30                                           □40    
          -------------------------------------------------- 
          P点位置
             正中间：   P 的灰度 = 25　｜　百分比表示各邻居的贡献 ，
             靠近左上： P 的灰度 = 17.5　｜　百分比表示各邻居的贡献 ，
             靠近右下： P 的灰度 = 32.5　｜　百分比表示各邻居的贡献
          P 在正中间时，四个邻居各贡献 25%，就是取平均；偏向左上时，结果就更接近左上角的值。
          彩色图片对 B、G、R 三个通道分别这样计算即可。
    3. +0.5 是干什么的？只管位置对齐
          一个像素有宽度，整数坐标标的是它的中心：
                      一个像素
            左边界 ├──────●──────┤ 右边界
                        中心
                   ← 半格 →
          中心距离左边界有半格，所以公式里的三个动作是：
          目标像素坐标
                ↓ +0.5：从左边界量距离
                ↓ × 原图尺寸/目标尺寸：换算距离
                ↓ −0.5：换回像素中心坐标
          原图中的对应位置
          因此：原图位置 = (目标位置 + 0.5) * 原图尺寸 / 目标尺寸 - 0.5
               src_x = (dst_x + 0.5) * scale_x-0.5
          这条公式负责“去哪里找”；周围四点的加权计算负责“取什么颜色”。
'''

def bilinear_interpolation(img, out_dim):
    src_h, src_w, channel = img.shape  # 512*512 3通道
    dst_h, dst_w = out_dim[1], out_dim[0]
    print("原图 src_h, src_w = ", src_h, src_w)  # 打印 原图 h,w
    print("目标图 dst_h, dst_w = ", dst_h, dst_w)  # 打印 目标图 h,w
    if src_h == dst_h and src_w == dst_w:  # 判断 如果 缩放图的h,w 和 原图的 h,w 一样, 则直接返回不做处理
        return img.copy()
    dst_img = np.zeros((dst_h, dst_w, 3), dtype=np.uint8)  # 建立一个全0的3通道图像
    scale_x, scale_y = float(src_w) / dst_w, float(src_h) / dst_h  # scale_x = 0.7314285714285714, scale_y = 0.7314285714285714 为缩放比例
    for i in range(channel):  # 遍历3通道
        for dst_y in range(dst_h):  # dst_y 为 缩放后图像的坐标
            for dst_x in range(dst_w):  # dst_x 为 缩放后图像的坐标
                """
                要通过双线性插值的方法算出dst中每一个像素点的像数值：
                1. 通过dst像素点的坐标对应到src图像当中的坐标 
                2. 然后通过双线性插值的方法算出src相应的坐标值
                    
                    1. 通过dst像素点的坐标对应到src图像当中的坐标 
                    for:循环目标图像中的每一个像素    
                    例： 假设目标图dst_x    
                        缩放scale_x        float(src)/dst            [scale=src/dst]
                        原图src_x          src_x = dst_x * scale_x   [dst * scale]   
                        为使 几何中心重合 公式如下：
                                          src_x = (dst_x + 0.5) * scale_x-0.5
                """
                # find the origin x and y coordinates of dst image x and y
                # use geometric center symmetry
                # if use direct way, src_x = dst_x * scale_x
                #  直接使用结论公式
                src_x = (dst_x + 0.5) * scale_x - 0.5
                src_y = (dst_y + 0.5) * scale_y - 0.5

                """
                1. 单线性插值：
                    已知（X0,Y0）(X1,Y1)，求（X,Y）点的rgb坐标值    
                         x1 - X                x - x0
                    y = -------- * f(Q11)  +  -------- * f(Q21)     
                         x1 - x0               x1 -x0
                2. 然后通过双线性插值的方法算出src相应的坐标值
                              y ^
                                |
                   y2(src_y1)   -      Q12            R2                     Q22
                                |             
                         (y)    -                     P(x,y) (src_x,src_y)
                                |
                                |
                   y1(src_y0)   -      Q11            R1                     Q21
                                |
                                |-------|-------------------------------------|------------> x          
                                      x1(src_x0)                           x2(src_x1)
                   
                  双线性插值：在x方向做两次单线性插值，在y方向做一次单线性插值
                        在x方向做插值：                  
                                                       x2 - x                x - x1
                                    f(R1) = f(x,y1) ≈ -------- * f(Q11)  +  -------- * f(Q21)     单线性插值  [∵ x2 - x1 = 1  ∴ x2 - x1 可简化]  
                                                       x2 - x1               x2 -x1
                                                       
                                                       x2 - x                x - x1
                                    f(R2) = f(x,y2) ≈ -------- * f(Q12)  +  -------- * f(Q22)     单线性插值  [∵ x2 - x1 = 1  ∴ x2 - x1 可简化]
                                                       x2 - x1               x2 -x1                    
                        在y方向做插值：
                                                y2 - y                y - y1
                                    f(x,y) ≈   -------- * f(R1)  +  -------- * f(Q22)             单线性插值  [∵ y2 - y1 = 1  ∴ y2 - y1 可简化]
                                                y2 - y1               y2 -y1                                                               
                """
                # find the coordinates of the points which will be used to compute the interpolation
                # 4个坐标
                src_x0 = int(np.floor(src_x))  # np.floor()返回不大于输入参数的最大整数。（向下取整）                        x1
                src_x1 = min(src_x0 + 1, src_w - 1)  # 防呆 避免超出边界 在算出的src_x0 和 原图像src_w 中取最小值            x2
                src_y0 = int(np.floor(src_y))                                                                      # y1
                src_y1 = min(src_y0 + 1, src_h - 1)                                                                # y2

                # calculate the interpolation
                # 将上面4个坐标及f(Q)的值  代入双线性插值算法公式 求出其RGB值    其中 img[src_y0,src_x0,i]为f(Q11) ...
                temp0 = (src_x1 - src_x) * img[src_y0, src_x0, i] + (src_x - src_x0) * img[src_y0, src_x1, i]    # f(R1)
                temp1 = (src_x1 - src_x) * img[src_y1, src_x0, i] + (src_x - src_x0) * img[src_y1, src_x1, i]    # f(R2)
                dst_img[dst_y, dst_x, i] = int((src_y1 - src_y) * temp0 + (src_y - src_y0) * temp1)              # f(x,y)

    return dst_img


if __name__ == '__main__':
    img = cv2.imread('D:\cv_workspace\picture\lenna.png')  # 读取彩色原图 三通道
    dst = bilinear_interpolation(img, (700, 700))  # out_dim 定义放大尺寸 原尺寸512*512
    cv2.imshow('bilinear interp', dst)
    cv2.waitKey()
