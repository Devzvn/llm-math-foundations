---
title: 矩阵转置与常见运算
section: 线性代数
order: 4
description: 详细区分矩阵转置、数乘、逐元素乘法、矩阵乘法和 NumPy 广播。
published: true
---

> 写深度学习代码时，很多错误不是公式不会推，而是把转置、矩阵乘法、逐元素乘法和广播混成了同一件事。

## 矩阵转置

转置用来交换行和列。形状对不上、需要把行向量改成列向量，或者要一次计算两批向量的两两内积时，都要先转置。矩阵 $A\in\mathbb{R}^{m\times n}$ 的转置记为 $A^{\top}$。转置把行变成列、列变成行，因此：

$$
A^{\top}\in\mathbb{R}^{n\times m}
$$

元素之间的对应关系是：

$$
(A^{\top})_{ij}=a_{ji}
$$

例如：

$$
A=
\begin{bmatrix}
1&2\\
3&5\\
4&8
\end{bmatrix},
\qquad
A^{\top}
=
\begin{bmatrix}
1&3&4\\
2&5&8
\end{bmatrix}
$$

原矩阵是 $3\times2$，转置后是 $2\times3$。

### 转置的常用性质

转置两次会回到原矩阵：

$$
(A^{\top})^{\top}=A
$$

加法和数乘可以分别转置：

$$
(A+B)^{\top}=A^{\top}+B^{\top}
$$

$$
(cA)^{\top}=cA^{\top}
$$

乘积转置时必须反转顺序：

$$
(AB)^{\top}=B^{\top}A^{\top}
$$

顺序反转不是记号习惯，而是由形状决定的。假设 $A$ 是 $m\times n$、$B$ 是 $n\times p$，那么 $(AB)^{\top}$ 是 $p\times m$。右边只有 $B^{\top}A^{\top}$ 的形状是 $(p\times n)(n\times m)=p\times m$。

```python
import numpy as np

A = np.array([[1, 2, 3], [4, 5, 6]])
B = np.array([[1, 3, 7], [5, 0, 2]])

print(A.T)
print((A + B).T)
print(A.T + B.T)
print(np.array_equal((A + B).T, A.T + B.T))
```

<div class="run-result">
<p>运行结果</p>
<pre><code>[[1 4]
 [2 5]
 [3 6]]
[[ 2  9]
 [ 5  5]
 [10  8]]
[[ 2  9]
 [ 5  5]
 [10  8]]
True</code></pre>
</div>

## 三种容易混淆的乘法

同样写出 $A$ 和 $B$，可以做三种完全不同的乘法。先分清每种乘法在算什么，再看数字结果。设：

$$
A=
\begin{bmatrix}
1&2&3\\
4&5&6
\end{bmatrix},
\qquad
B=
\begin{bmatrix}
1&3&7\\
5&0&2
\end{bmatrix}
$$

两张矩阵的形状都是 $2\times3$。

### 标量乘矩阵

标量乘矩阵用来把整张表按同一个比例放大或缩小。它会把每个元素都乘上同一个数：

$$
3A=
\begin{bmatrix}
3&6&9\\
12&15&18
\end{bmatrix}
$$

### Hadamard 积

Hadamard 积用来对每个位置单独缩放，例如用掩码关掉一部分元素。它是对应位置相乘，要求两张矩阵形状相同，结果形状不变：

$$
(A\odot B)_{ij}=a_{ij}b_{ij}
$$

$$
A\odot B
=
\begin{bmatrix}
1&6&21\\
20&0&12
\end{bmatrix}
$$

它常出现在掩码、门控和逐元素缩放中。

### 矩阵乘法

矩阵乘法用来做线性变换，或者一次算出许多内积。它要求和左边的列数等于右边的行数。$A$ 和 $B$ 都是 $2\times3$，所以 $AB$ 没有定义。把 $B$ 转置为 $3\times2$ 后，$AB^{\top}$ 才能计算：

$$
AB^{\top}
=
\begin{bmatrix}
28&11\\
61&32
\end{bmatrix}
$$

左上角的 $28$ 是 $A$ 第一行与 $B$ 第一行的内积：

$$
1\times1+2\times3+3\times7=28
$$

在相似度矩阵中经常出现这种形式：两批向量各占一行，用 $AB^{\top}$ 一次算出所有两两内积。

```python
import numpy as np

A = np.array([[1, 2, 3], [4, 5, 6]])
B = np.array([[1, 3, 7], [5, 0, 2]])

print(3 * A)
print(A * B)
print(A @ B.T)
```

<div class="run-result">
<p>运行结果</p>
<pre><code>[[ 3  6  9]
 [12 15 18]]
[[ 1  6 21]
 [20  0 12]]
[[28 11]
 [61 32]]</code></pre>
</div>

## 广播不是矩阵乘法

NumPy 允许形状不同但兼容的数组做逐元素运算，这叫广播（broadcasting）。

设：

$$
\boldsymbol{x}=
\begin{bmatrix}2&3&4\end{bmatrix}
$$

`A * x` 会把 $\boldsymbol{x}$ 对齐到 $A$ 的每一行：

$$
A\odot\boldsymbol{x}
=
\begin{bmatrix}
1\times2&2\times3&3\times4\\
4\times2&5\times3&6\times4
\end{bmatrix}
=
\begin{bmatrix}
2&6&12\\
8&15&24
\end{bmatrix}
$$

而 `A @ x` 是矩阵乘向量，得到两个数：

$$
A\boldsymbol{x}
=
\begin{bmatrix}
1\times2+2\times3+3\times4\\
4\times2+5\times3+6\times4
\end{bmatrix}
=
\begin{bmatrix}
20\\
47
\end{bmatrix}
$$

```python
import numpy as np

A = np.array([[1, 2, 3], [4, 5, 6]])
x = np.array([2, 3, 4])

print(A * x)
print(A @ x)
```

<div class="run-result">
<p>运行结果</p>
<pre><code>[[ 2  6 12]
 [ 8 15 24]]
[20 47]</code></pre>
</div>

两段代码都能运行，但数学含义完全不同。调试神经网络形状时，不能把“代码没有报错”当成“计算就是想要的那一个”。

## 本文小结

- 转置交换行和列，乘积转置时要反转乘法顺序。
- `A @ B` 是矩阵乘法，`A * B` 是逐元素乘法。
- 广播可能让形状不同的逐元素运算成功，但它仍然不是矩阵乘法。
- 看到矩阵运算时，先检查形状，再判断使用的是哪一种乘法。
