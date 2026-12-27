---
title: 矩阵与线性变换：一层神经网络到底算了什么
section: 线性代数
order: 3
description: 从矩阵的形状讲到矩阵乘向量、线性变换、仿射变换和矩阵乘法。
published: true
---

> 把矩阵只看成一张数字表，只能看见元素；把它看成一个变换，才能看见神经网络的一层在做什么。

## 矩阵是什么

一个 $m\times n$ 的矩阵有 $m$ 行、$n$ 列，可以写成：

$$
A=
\begin{bmatrix}
a_{11} & a_{12} & \cdots & a_{1n}\\
a_{21} & a_{22} & \cdots & a_{2n}\\
\vdots & \vdots & \ddots & \vdots\\
a_{m1} & a_{m2} & \cdots & a_{mn}
\end{bmatrix}
\in\mathbb{R}^{m\times n}
$$

下标 $a_{ij}$ 表示第 $i$ 行、第 $j$ 列的元素。例如：

$$
A=
\begin{bmatrix}
1&2\\
3&5\\
4&8
\end{bmatrix}
\in\mathbb{R}^{3\times2}
$$

它有 $3$ 行、$2$ 列。形状不是附属信息，而是矩阵能否参与某次运算的条件。

### 几种常见矩阵

行数和列数相同的矩阵叫方阵。主对角线以外全为 $0$ 的方阵叫对角矩阵：

$$
\begin{bmatrix}
2&0&0\\
0&5&0\\
0&0&9
\end{bmatrix}
$$

对角线全为 $1$ 的对角矩阵叫单位矩阵：

$$
I_3=
\begin{bmatrix}
1&0&0\\
0&1&0\\
0&0&1
\end{bmatrix}
$$

单位矩阵对矩阵和向量的作用类似数字 $1$：尺寸合适时，$AI=A$、$IA=A$、$I\boldsymbol{x}=\boldsymbol{x}$。

全为 $0$ 的矩阵叫零矩阵。满足 $A^{\top}=A$ 的方阵叫对称矩阵。协方差矩阵和后面会出现的 $X^{\top}X$ 都是对称矩阵。

## 矩阵乘向量

矩阵乘向量是在做一次变换：吃进一条向量，吐出另一条向量。神经网络的一层对输入做的核心计算，就是这种乘法。设 $A\in\mathbb{R}^{m\times n}$，$\boldsymbol{x}\in\mathbb{R}^{n}$。矩阵的列数等于向量的维数时，$A\boldsymbol{x}$ 才有定义，结果是一个 $m$ 维向量：

$$
A\boldsymbol{x}\in\mathbb{R}^{m}
$$

第 $i$ 个输出，是 $A$ 的第 $i$ 行与 $\boldsymbol{x}$ 的内积：

$$
(A\boldsymbol{x})_i
=
\sum_{j=1}^{n}a_{ij}x_j
$$

把上一节的矩阵乘上 $\boldsymbol{x}=(1,1)^{\top}$：

$$
\begin{bmatrix}
1&2\\
3&5\\
4&8
\end{bmatrix}
\begin{bmatrix}
1\\
1
\end{bmatrix}
=
\begin{bmatrix}
1\times1+2\times1\\
3\times1+5\times1\\
4\times1+8\times1
\end{bmatrix}
=
\begin{bmatrix}
3\\
8\\
12
\end{bmatrix}
$$

这张 $3\times2$ 矩阵“吃进”两个数，“吐出”三个数。矩阵的列数决定输入维数，行数决定输出维数。

```python
import numpy as np

A = np.array([[1, 2], [3, 5], [4, 8]])
x = np.array([1, 1])

print(A.shape, x.shape)
print(A @ x)
```

<div class="run-result">
<p>运行结果</p>
<pre><code>(3, 2) (2,)
[ 3  8 12]</code></pre>
</div>

## 为什么矩阵代表线性变换

矩阵乘向量满足两条重要性质：

$$
A(\boldsymbol{u}+\boldsymbol{v})
=
A\boldsymbol{u}+A\boldsymbol{v}
$$

$$
A(c\boldsymbol{u})
=
c(A\boldsymbol{u})
$$

第一条说“先相加再变换”和“分别变换再相加”结果相同；第二条说输入放大几倍，输出也放大几倍。满足这两条的变换叫线性变换。

仍使用：

$$
A=
\begin{bmatrix}
1&2\\
3&5\\
4&8
\end{bmatrix}
$$

取两条基向量：

$$
\boldsymbol{e}_1=
\begin{bmatrix}1\\0\end{bmatrix},
\qquad
\boldsymbol{e}_2=
\begin{bmatrix}0\\1\end{bmatrix}
$$

矩阵乘第一条基向量会取出第一列，乘第二条会取出第二列：

$$
A\boldsymbol{e}_1
=
\begin{bmatrix}1\\3\\4\end{bmatrix},
\qquad
A\boldsymbol{e}_2
=
\begin{bmatrix}2\\5\\8\end{bmatrix}
$$

任意二维向量都可以写成 $\boldsymbol{x}=x_1\boldsymbol{e}_1+x_2\boldsymbol{e}_2$，所以：

$$
A\boldsymbol{x}
=
x_1A\boldsymbol{e}_1+x_2A\boldsymbol{e}_2
$$

这说明矩阵的每一列都在回答一个问题：输入空间的一条基向量经过变换以后去了哪里。知道所有基向量的去向，就知道任意向量的去向。

用数字验证加法和数乘：

```python
import numpy as np

A = np.array([[1, 2], [3, 5], [4, 8]])
u = np.array([1, 0])
v = np.array([0, 1])

print(A @ u)
print(A @ v)
print(A @ (u + v))
print(A @ u + A @ v)
print(A @ (2 * u))
print(2 * (A @ u))
```

<div class="run-result">
<p>运行结果</p>
<pre><code>[1 3 4]
[2 5 8]
[ 3  8 12]
[ 3  8 12]
[2 6 8]
[2 6 8]</code></pre>
</div>

## 从线性变换到仿射变换

线性变换一定把零向量送到零向量：

$$
A\boldsymbol{0}=\boldsymbol{0}
$$

因此线性变换不会把整个空间平移。神经网络中的线性层通常还要加偏置：

$$
\boldsymbol{y}
=
W\boldsymbol{x}+\boldsymbol{b}
$$

这里：

- $\boldsymbol{x}\in\mathbb{R}^{n}$ 是输入；
- $W\in\mathbb{R}^{m\times n}$ 是权重矩阵；
- $\boldsymbol{b}\in\mathbb{R}^{m}$ 是偏置；
- $\boldsymbol{y}\in\mathbb{R}^{m}$ 是输出。

加入偏置后，零向量会被送到 $\boldsymbol{b}$：

$$
W\boldsymbol{0}+\boldsymbol{b}
=
\boldsymbol{b}
$$

这种“先线性变换，再整体平移”的操作叫仿射变换。许多深度学习框架把它命名为 `Linear` 层，但严格地说，带偏置时它是仿射变换。

## 两个矩阵怎样相乘

矩阵乘法用来把两次变换接成一次。先弄清结果的形状和每个元素怎么算，下一节再看它为什么表示复合变换。设：

$$
A\in\mathbb{R}^{m\times n},
\qquad
B\in\mathbb{R}^{n\times p}
$$

$A$ 的列数等于 $B$ 的行数时，乘积 $AB$ 有定义，结果形状是 $m\times p$：

$$
AB\in\mathbb{R}^{m\times p}
$$

结果第 $i$ 行、第 $j$ 列，是 $A$ 的第 $i$ 行与 $B$ 的第 $j$ 列做内积：

$$
(AB)_{ij}
=
\sum_{k=1}^{n}a_{ik}b_{kj}
$$

例如：

$$
\begin{bmatrix}
1&0&2\\
-1&3&1
\end{bmatrix}
\begin{bmatrix}
3&1\\
2&1\\
1&0
\end{bmatrix}
=
\begin{bmatrix}
5&1\\
4&2
\end{bmatrix}
$$

左上角的 $5$ 来自：

$$
1\times3+0\times2+2\times1=5
$$

矩阵乘法满足结合律和分配律：

$$
(AB)C=A(BC)
$$

$$
(A+B)C=AC+BC
$$

但通常不满足交换律。$AB$ 和 $BA$ 可能结果不同，也可能其中一个根本没有定义。

## 为什么复合变换要从右往左读

表达式 $AB\boldsymbol{x}$ 的计算顺序是：

$$
\boldsymbol{x}
\xrightarrow{B}
B\boldsymbol{x}
\xrightarrow{A}
A(B\boldsymbol{x})
$$

因此最靠近输入的 $B$ 先执行，$A$ 后执行。两层网络写成：

$$
W_2(W_1\boldsymbol{x})
$$

也是先经过 $W_1$，再经过 $W_2$。这与函数复合 $f(g(x))$ 先算 $g$、后算 $f$ 是同一个顺序。

```python
import numpy as np

A = np.array([[1, 0, 2], [-1, 3, 1]])
B = np.array([[3, 1], [2, 1], [1, 0]])

print(A.shape, B.shape)
print(A @ B)
```

<div class="run-result">
<p>运行结果</p>
<pre><code>(2, 3) (3, 2)
[[5 1]
 [4 2]]</code></pre>
</div>

## 常见误区

第一，形状相同不代表可以做矩阵乘法。两个 $2\times3$ 矩阵不能直接相乘，因为左边的列数 $3$ 不等于右边的行数 $2$。

第二，NumPy 的 `A * B` 不是矩阵乘法，而是对应位置相乘；矩阵乘法要写 `A @ B`。

第三，矩阵的行数决定输出维数，列数决定输入维数。权重写成 $W\in\mathbb{R}^{m\times n}$ 时，它把 $n$ 维输入变成 $m$ 维输出。

第四，$W\boldsymbol{x}+\boldsymbol{b}$ 严格说是仿射变换。它仍然是神经网络线性层的核心计算，只是比纯线性变换多了一次平移。

## 本文小结

- 矩阵既是一块有形状的数，也可以代表从一个向量空间到另一个向量空间的变换。
- $m\times n$ 矩阵接收 $n$ 维输入，输出 $m$ 维向量。
- 矩阵的列给出输入基向量经过变换后的去向。
- $W\boldsymbol{x}+\boldsymbol{b}$ 表示先做线性变换，再加一次平移。
- 矩阵乘法表示变换的复合，计算顺序从右向左。
