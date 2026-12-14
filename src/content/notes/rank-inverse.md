---
title: 秩、行列式与逆矩阵
section: 线性代数
order: 5
description: 从线性相关理解矩阵的秩，再学习行列式、可逆条件和线性方程组。
published: false
---

> 逆矩阵不是一种“把矩阵倒过来”的技巧。它回答的是：这个变换有没有丢失信息，能不能把输出唯一还原成输入。

## 线性组合与线性相关

给定向量 $\boldsymbol{v}_1,\ldots,\boldsymbol{v}_k$，用一组标量加权再相加：

$$
c_1\boldsymbol{v}_1+\cdots+c_k\boldsymbol{v}_k
$$

叫这些向量的线性组合。

如果存在一组不全为 $0$ 的系数，使线性组合等于零向量：

$$
c_1\boldsymbol{v}_1+\cdots+c_k\boldsymbol{v}_k
=
\boldsymbol{0}
$$

那么这组向量线性相关。直观上，至少有一条向量可以由其他向量组合出来，没有提供新的方向。

例如：

$$
\boldsymbol{v}_1=
\begin{bmatrix}1\\2\end{bmatrix},
\qquad
\boldsymbol{v}_2=
\begin{bmatrix}2\\4\end{bmatrix}
$$

因为 $\boldsymbol{v}_2=2\boldsymbol{v}_1$，所以：

$$
2\boldsymbol{v}_1-\boldsymbol{v}_2
=
\boldsymbol{0}
$$

这两条向量线性相关。它们虽然有两列数字，但只指向同一条直线。

## 矩阵的秩在数独立方向

把向量作为矩阵的列：

$$
A=
\begin{bmatrix}
1&2\\
2&4
\end{bmatrix}
$$

矩阵的秩（rank）是列向量中最大线性无关组的个数，也等于行向量中最大线性无关组的个数。上面两列相关，所以：

$$
\operatorname{rank}(A)=1
$$

对 $m\times n$ 矩阵：

$$
\operatorname{rank}(A)\leq\min(m,n)
$$

当秩达到 $\min(m,n)$ 时，称矩阵满秩。

秩还可以理解为线性变换真正保留下来的维数。上面的矩阵把二维输入压到一条直线上，因此不同输入可能得到同一个输出，丢失的信息无法唯一恢复。

```python
import numpy as np

A = np.array([[1.0, 2.0], [2.0, 4.0]])
B = np.array([[1.0, 2.0], [3.0, 4.0]])

print(np.linalg.matrix_rank(A))
print(np.linalg.matrix_rank(B))
```

<div class="run-result">
<p>运行结果</p>
<pre><code>1
2</code></pre>
</div>

$B$ 的两列不成比例，秩是 $2$，保留了二维空间中的两个独立方向。

## 二阶行列式在测什么

行列式只对方阵定义。对二阶矩阵：

$$
A=
\begin{bmatrix}
a&b\\
c&d
\end{bmatrix}
$$

行列式是：

$$
\det(A)=ad-bc
$$

几何上，$|\det(A)|$ 表示单位正方形经过 $A$ 变换后面积被放大多少倍。符号表示方向是否翻转。

如果 $\det(A)=0$，单位正方形被压成一条线或一个点，面积变为 $0$。这意味着至少有一个方向丢失，矩阵不满秩。

例如：

$$
\det
\begin{bmatrix}
1&2\\
2&4
\end{bmatrix}
=
1\times4-2\times2
=0
$$

而：

$$
\det
\begin{bmatrix}
1&2\\
3&5
\end{bmatrix}
=
1\times5-2\times3
=-1
$$

第二张矩阵没有把平面压扁，因此有可能逆转。

## 逆矩阵

对方阵 $A$，如果存在矩阵 $A^{-1}$，满足：

$$
AA^{-1}=A^{-1}A=I
$$

就说 $A$ 可逆，$A^{-1}$ 是它的逆矩阵。

对 $n\times n$ 方阵，下面几件事等价：

- $A$ 可逆；
- $A$ 满秩，即 $\operatorname{rank}(A)=n$；
- $\det(A)\neq0$；
- 方程 $A\boldsymbol{x}=\boldsymbol{b}$ 对任意 $\boldsymbol{b}$ 都有唯一解；
- $A$ 没有把两个不同输入映射成同一个输出。

### 二阶矩阵的逆

对：

$$
A=
\begin{bmatrix}
a&b\\
c&d
\end{bmatrix}
$$

当 $ad-bc\neq0$ 时：

$$
A^{-1}
=
\frac{1}{ad-bc}
\begin{bmatrix}
d&-b\\
-c&a
\end{bmatrix}
$$

取：

$$
A=
\begin{bmatrix}
1&2\\
3&5
\end{bmatrix}
$$

因为 $\det(A)=-1$：

$$
A^{-1}
=
-1
\begin{bmatrix}
5&-2\\
-3&1
\end{bmatrix}
=
\begin{bmatrix}
-5&2\\
3&-1
\end{bmatrix}
$$

乘回去：

$$
\begin{bmatrix}
1&2\\
3&5
\end{bmatrix}
\begin{bmatrix}
-5&2\\
3&-1
\end{bmatrix}
=
\begin{bmatrix}
1&0\\
0&1
\end{bmatrix}
$$

左上角是 $1\times(-5)+2\times3=1$；右上角是 $1\times2+2\times(-1)=0$。

```python
import numpy as np

A = np.array([[1.0, 2.0], [3.0, 5.0]])
A_inv = np.linalg.inv(A)

print(A_inv)
print(np.round(A @ A_inv, 10))
```

<div class="run-result">
<p>运行结果</p>
<pre><code>[[-5.  2.]
 [ 3. -1.]]
[[1. 0.]
 [0. 1.]]</code></pre>
</div>

浮点计算中，理论上的 $0$ 有时会显示成 $10^{-16}$ 附近的小数。这是数值误差，不代表公式失效。

## 逆矩阵与线性方程组

方程：

$$
A\boldsymbol{x}=\boldsymbol{b}
$$

如果 $A$ 可逆，可以在两边左乘 $A^{-1}$：

$$
A^{-1}A\boldsymbol{x}
=
A^{-1}\boldsymbol{b}
$$

于是：

$$
\boldsymbol{x}
=
A^{-1}\boldsymbol{b}
$$

不过实际数值计算通常不显式求逆，而是直接用线性方程求解器。`np.linalg.solve(A, b)` 通常比先算 `inv(A) @ b` 更快，也更稳定。

```python
import numpy as np

A = np.array([[1.0, 2.0], [3.0, 5.0]])
b = np.array([5.0, 13.0])

x = np.linalg.solve(A, b)
print(x)
print(A @ x)
```

<div class="run-result">
<p>运行结果</p>
<pre><code>[1. 2.]
[ 5. 13.]</code></pre>
</div>

## 本文小结

- 线性相关表示某些向量没有提供新方向；秩统计独立方向的数量。
- 方阵满秩、行列式非零和可逆是同一件事的不同表述。
- 逆矩阵可以撤销一个没有丢失信息的线性变换。
- 数值计算优先直接解线性方程，不要为了求解而显式求逆。
