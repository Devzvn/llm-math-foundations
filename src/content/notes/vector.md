---
title: 从标量到向量：大模型怎样用一列数表示信息
section: 线性代数
order: 2
description: 详细理解标量、行向量与列向量，以及向量的加法、数乘、内积、长度和方向。
published: true
---

> 大模型不会直接处理“猫”“北京”或“一段话”的含义。进入模型以后，这些对象首先要变成一列可以计算的数。

## 为什么先学向量

一个词元进入模型后，会从嵌入矩阵中取出一条向量。假设隐藏维度是 $d$，那么这个词元就由 $d$ 个数共同表示：

$$
\boldsymbol{x}
=
\begin{bmatrix}
x_1 \\
x_2 \\
\vdots \\
x_d
\end{bmatrix}
\in \mathbb{R}^{d}
$$

某一个分量通常没有可以单独解释的固定含义。信息分散在整条向量的长度、方向以及各分量之间的组合里。因此第一步要弄清一条向量是什么、两条向量之间能做哪些运算，以及不同运算得到的是标量还是向量。

## 标量、行向量和列向量

标量（scalar）是一个单独的数，只有大小。例如学习率 $0.001$、温度参数 $0.7$ 和一句话的损失 $2.3$，都可以看成标量。

向量（vector）由多个有顺序的标量组成。下面两种写法包含相同的三个数，但形状不同：

行向量：

$$
\begin{bmatrix}2 & 5 & 8\end{bmatrix}
\in \mathbb{R}^{1\times 3}
$$

列向量：

$$
\begin{bmatrix}2\\5\\8\end{bmatrix}
\in \mathbb{R}^{3\times 1}
$$

数学推导通常默认向量是列向量。列向量转置以后变成行向量：

$$
\boldsymbol{x}
=
\begin{bmatrix}2\\5\\8\end{bmatrix},
\qquad
\boldsymbol{x}^{\top}
=
\begin{bmatrix}2&5&8\end{bmatrix}
$$

NumPy 中 `np.array([2, 5, 8])` 的形状是 `(3,)`。它是一维数组，并不是严格的行向量或列向量，所以直接写 `x.T` 不会改变形状。需要真正的列向量时，要显式增加一个轴：

```python
import numpy as np

x = np.array([2, 5, 8])
print(x, x.shape)
print(x.T, x.T.shape)

column = x.reshape(-1, 1)
print(column)
print(column.shape)
print(column.T, column.T.shape)
```

<div class="run-result">
<p>运行结果</p>
<pre><code>[2 5 8] (3,)
[2 5 8] (3,)
[[2]
 [5]
 [8]]
(3, 1)
[[2 5 8]] (1, 3)</code></pre>
</div>

## 向量的基本运算

向量运算要回答的是：两条表示信息的数怎样组合、怎样缩放，以及怎样比较它们。下面始终使用两条三维向量：

$$
\boldsymbol{x}
=
\begin{bmatrix}2\\5\\8\end{bmatrix},
\qquad
\boldsymbol{y}
=
\begin{bmatrix}1\\3\\7\end{bmatrix}
$$

### 相加和数乘

相加用来把两条向量合成一条新向量，对应位置的信息叠在一起。数乘用来把整条向量拉长、缩短或反向。两条向量只有维数相同时才能相加。相加时，对应位置分别相加：

$$
(\boldsymbol{x}+\boldsymbol{y})_i=x_i+y_i
$$

$$
\begin{bmatrix}2\\5\\8\end{bmatrix}
+
\begin{bmatrix}1\\3\\7\end{bmatrix}
=
\begin{bmatrix}3\\8\\15\end{bmatrix}
$$

标量 $c$ 乘向量，是把每个分量都乘上 $c$：

$$
(c\boldsymbol{x})_i=cx_i,
\qquad
3
\begin{bmatrix}2\\5\\8\end{bmatrix}
=
\begin{bmatrix}6\\15\\24\end{bmatrix}
$$

$c>1$ 时向量被拉长；$0<c<1$ 时向量被缩短；$c<0$ 时除了缩放，方向还会反转。

### 对应位置相乘与内积

对应位置相乘会留下每个分量各自放大或缩小后的结果。内积则把这些乘积加总成一个数，用来衡量两条向量有多对齐：方向接近时内积较大，接近垂直时内积接近 $0$。后面矩阵乘向量，每一行都在和输入做一次内积。

对应位置相乘也叫 Hadamard 积，结果仍然是一条向量：

$$
(\boldsymbol{x}\odot\boldsymbol{y})_i=x_i y_i
$$

$$
\begin{bmatrix}2\\5\\8\end{bmatrix}
\odot
\begin{bmatrix}1\\3\\7\end{bmatrix}
=
\begin{bmatrix}2\\15\\56\end{bmatrix}
$$

内积（dot product）则在对应位置相乘之后继续求和，所以结果是一个标量：

$$
\boldsymbol{x}^{\top}\boldsymbol{y}
=
\sum_{i=1}^{d}x_i y_i
$$

$$
\boldsymbol{x}^{\top}\boldsymbol{y}
=2\times1+5\times3+8\times7
=73
$$

这两种运算最容易混淆：$\boldsymbol{x}\odot\boldsymbol{y}$ 得到向量，$\boldsymbol{x}^{\top}\boldsymbol{y}$ 得到标量。

```python
import numpy as np

x = np.array([2, 5, 8])
y = np.array([1, 3, 7])

print(x + y)
print(3 * x)
print(x * y)
print(x.dot(y))
print(x @ y)
```

<div class="run-result">
<p>运行结果</p>
<pre><code>[ 3  8 15]
[ 6 15 24]
[ 2 15 56]
73
73</code></pre>
</div>

在 NumPy 中，`*` 是对应位置相乘，`dot` 和 `@` 才是这里的内积。

## 范数：怎样度量向量的大小

比较两条向量之前，常常先要知道一条向量本身有多长。范数（norm）把一条向量的大小写成一个非负数。真正的范数需要满足非负性、齐次性和三角不等式。常见的 $L_p$ 范数是：

$$
\lVert\boldsymbol{x}\rVert_p
=
\left(\sum_i|x_i|^p\right)^{1/p}
$$

### L1 和 L2

$L_1$ 把各分量的绝对值相加，$L_2$ 是熟悉的欧几里得长度：

$$
\begin{aligned}
\lVert\boldsymbol{x}\rVert_1
&=\sum_i|x_i|\\
\lVert\boldsymbol{x}\rVert_2
&=\sqrt{\sum_i x_i^2}
\end{aligned}
$$

取 $\boldsymbol{x}=(0,2,-1)$：

$$
\lVert\boldsymbol{x}\rVert_1=3,\qquad
\lVert\boldsymbol{x}\rVert_2=\sqrt{5}
$$

```python
import numpy as np

x = np.array([0.0, 2.0, -1.0])
print(np.linalg.norm(x, ord=1))
print(np.linalg.norm(x, ord=2))
```

<div class="run-result">
<p>运行结果</p>
<pre><code>3.0
2.23606797749979</code></pre>
</div>

$L_1$ 和 $L_2$ 都能描述向量大小，但计算方式不同。本专栏后文主要使用更符合几何直觉的 $L_2$ 范数。

## 余弦相似度只比较方向

内积会同时受到方向和长度影响。两条方向相同但长度不同的向量，内积可能差很多。只想比较方向时，可以把内积除以两条向量的长度：

$$
\cos\theta
=
\frac{\boldsymbol{x}^{\top}\boldsymbol{y}}
{\lVert\boldsymbol{x}\rVert_2\lVert\boldsymbol{y}\rVert_2}
$$

余弦值落在 $[-1,1]$。接近 $1$ 表示方向接近，接近 $0$ 表示两条向量近似垂直，接近 $-1$ 表示方向相反。

仍用前面的 $\boldsymbol{x}=(2,5,8)^{\top}$ 和 $\boldsymbol{y}=(1,3,7)^{\top}$。它们的内积是 $73$，长度分别约为 $9.6437$ 和 $7.6811$，所以余弦相似度约为 $0.9855$。内积本身是 $73$，看起来很大；除掉长度以后，才能看出这两条向量方向非常接近。

```python
import numpy as np

x = np.array([2.0, 5.0, 8.0])
y = np.array([1.0, 3.0, 7.0])

print(x @ y)
print(np.linalg.norm(x))
print(np.linalg.norm(y))
print((x @ y) / (np.linalg.norm(x) * np.linalg.norm(y)))
```

<div class="run-result">
<p>运行结果</p>
<pre><code>73.0
9.643650760992955
7.681145747868608
0.9854971666997188</code></pre>
</div>

## 本文小结

- 标量是一个数，向量是有顺序的一列数。
- 数学中默认使用列向量；NumPy 的一维数组没有行列之分。
- 向量相加和 Hadamard 积得到向量，内积得到标量。
- 范数度量大小，余弦相似度主要比较方向。
