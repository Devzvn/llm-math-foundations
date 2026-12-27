---
title: 秩、行列式与逆矩阵
section: 线性代数
order: 5
description: 先弄清线性组合和线性相关在判断什么，再理解矩阵的秩、行列式、可逆条件和线性方程组。
published: true
---

> 逆矩阵不是一种“把矩阵倒过来”的技巧。它回答的是：这个变换有没有丢失信息，能不能把输出唯一还原成输入。

## 线性组合与线性相关

后面要判断一张矩阵有没有丢掉信息、能不能求逆。这两件事都先回到同一个问题：把矩阵的各列放在一起，它们能生成哪些向量；其中有没有列是重复的。线性组合回答前半句，线性相关回答后半句。

### 线性组合在算这些向量能走到哪里

给定向量 $\boldsymbol{v}_1,\ldots,\boldsymbol{v}_k$，用一组标量加权再相加：

$$
c_1\boldsymbol{v}_1+\cdots+c_k\boldsymbol{v}_k
$$

叫这些向量的线性组合。系数 $c_i$ 负责把对应向量拉长、缩短或反向，加法再把这些结果合在一起。

算线性组合，是为了看清：只允许缩放和相加时，手头这些向量能到达哪些位置。能到达的全体位置，就是这些向量真正张开的范围。

例如取：

$$
\boldsymbol{v}_1=
\begin{bmatrix}1\\2\end{bmatrix},
\qquad
\boldsymbol{v}_2=
\begin{bmatrix}3\\5\end{bmatrix}
$$

线性组合 $2\boldsymbol{v}_1-\boldsymbol{v}_2$ 得到：

$$
2
\begin{bmatrix}1\\2\end{bmatrix}
-
\begin{bmatrix}3\\5\end{bmatrix}
=
\begin{bmatrix}-1\\-1\end{bmatrix}
$$

$\boldsymbol{v}_1$ 和 $\boldsymbol{v}_2$ 本身都不等于 $(-1,-1)^{\top}$，但把它们按系数混合以后可以到达这里。换一组系数，还能走到平面上的其他位置。后面会看到，这两条向量指向不同方向，所以它们的线性组合能铺满整个平面。

矩阵乘向量就是一次线性组合。若矩阵 $A$ 的列是 $\boldsymbol{a}_1,\ldots,\boldsymbol{a}_n$，输入是 $\boldsymbol{x}=(x_1,\ldots,x_n)^{\top}$，那么：

$$
A\boldsymbol{x}
=
x_1\boldsymbol{a}_1+\cdots+x_n\boldsymbol{a}_n
$$

输入里的每个数，就是对应那一列的系数。一层网络计算 $W\boldsymbol{x}$ 时，也是在用权重矩阵的各列做线性组合。输出能落到哪里，由这些列能组合出什么来决定。

### 线性相关在查有没有方向是重复的

如果存在一组不全为 $0$ 的系数，使线性组合等于零向量：

$$
c_1\boldsymbol{v}_1+\cdots+c_k\boldsymbol{v}_k
=
\boldsymbol{0}
$$

那么这组向量线性相关。检查这件事，是为了判断：这组向量里有没有谁可以由其余向量组合出来。如果有，这条向量没有提供新方向，看起来多了一列数字，真正能走的范围却没有变大。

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

这两条向量线性相关。它们虽然有两列数字，但只指向同一条直线。无论系数怎么取，$c_1\boldsymbol{v}_1+c_2\boldsymbol{v}_2$ 都还停在这条直线上，到不了直线以外的点。

把这两条向量当作矩阵的列：

$$
A=
\begin{bmatrix}
1&2\\
2&4
\end{bmatrix}
$$

此时 $A\boldsymbol{x}$ 只是在对这两列做线性组合，所以输出也只能落在这条直线上。下面三个不同输入得到同一个输出：

$$
A
\begin{bmatrix}1\\0\end{bmatrix}
=
\begin{bmatrix}1\\2\end{bmatrix},
\qquad
A
\begin{bmatrix}0\\0.5\end{bmatrix}
=
\begin{bmatrix}1\\2\end{bmatrix},
\qquad
A
\begin{bmatrix}3\\-1\end{bmatrix}
=
\begin{bmatrix}1\\2\end{bmatrix}
$$

```python
import numpy as np

A = np.array([[1.0, 2.0], [2.0, 4.0]])

print(A @ np.array([1.0, 0.0]))
print(A @ np.array([0.0, 0.5]))
print(A @ np.array([3.0, -1.0]))
```

<div class="run-result">
<p>运行结果</p>
<pre><code>[1. 2.]
[1. 2.]
[1. 2.]</code></pre>
</div>

三个输入并不相同，变换后的结果却一样。只看见输出 $\begin{bmatrix}1\\2\end{bmatrix}$ 时，无法判断原来的输入是哪一个。这就是列向量线性相关带来的后果：变换把不同输入压到了同一个位置，丢失的信息无法唯一还原。

如果两列线性无关，例如前面的 $\boldsymbol{v}_1=(1,2)^{\top}$ 和 $\boldsymbol{v}_2=(3,5)^{\top}$，它们指向不同方向，线性组合就能铺开更大的范围。下一节用秩把“还剩几个独立方向”数出来。

## 秩在数矩阵还剩几个独立方向

线性相关只能回答“有没有重复方向”。秩（rank）接着回答：去掉这些重复以后，这张矩阵还留下几个真正有用的方向。后面判断矩阵满不满秩、能不能求逆，看的就是这个数。

把上一节那两列相关的向量继续当作矩阵的列：

$$
A=
\begin{bmatrix}
1&2\\
2&4
\end{bmatrix}
$$

从这些列里挑出一组尽可能多、并且彼此线性无关的向量，这一组里有几条，秩就是几。行向量里最大线性无关组的个数也等于同一个数。$A$ 的两列指向同一条直线，最多只能挑出 $1$ 条独立的列，所以：

$$
\operatorname{rank}(A)=1
$$

这个 $1$ 的意思是：$A$ 虽然接收二维输入，输出却只铺在一条直线上。上一节三个不同输入得到同一个结果，就是因为真正起作用的方向只剩这一个。

再看两列不成比例的矩阵：

$$
B=
\begin{bmatrix}
1&2\\
3&4
\end{bmatrix}
$$

$B$ 的第一列是 $(1,3)^{\top}$，第二列是 $(2,4)^{\top}$。它们不在同一条直线上，两条都可以留下，所以：

$$
\operatorname{rank}(B)=2
$$

这时输出能铺开整个平面。不同输入会走到不同位置，信息没有因为方向重复而被压掉。

对 $m\times n$ 矩阵，独立方向的个数既不能超过行数，也不能超过列数：

$$
\operatorname{rank}(A)\leq\min(m,n)
$$

当秩达到 $\min(m,n)$ 时，称矩阵满秩。满秩表示这张矩阵把形状允许保留的方向都保留下来了。$A$ 是 $2\times 2$ 矩阵，满秩应当是 $2$，实际只有 $1$，所以不满秩。$B$ 的秩是 $2$，所以满秩。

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

因此，算秩是在数线性变换真正保留下来的维数。秩越小，被压掉的方向越多，越难从输出还原输入。

## 二阶行列式在测什么

秩已经能数出还剩几个独立方向。对方阵来说，行列式把同一件事写成一个数：这个变换有没有把面积或体积压成 $0$。后面判断能不能求逆，常常先看这个数是不是 $0$。行列式只对方阵定义。

对二阶矩阵：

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

几何上，$|\det(A)|$ 表示单位正方形经过 $A$ 变换后，面积被放大多少倍。符号表示方向是否翻转：正号保持原来的转向，负号表示翻面。算行列式，就是在量变换之后还留下多大一块面积。

如果 $\det(A)=0$，单位正方形被压成一条线或一个点，面积变为 $0$。这意味着至少有一个方向丢失，矩阵不满秩。

继续用上一节的两张矩阵。先算列相关的那一张：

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

面积被压成 $0$，和 $\operatorname{rank}(A)=1$ 说的是同一件事。再算列无关的那一张：

$$
\det
\begin{bmatrix}
1&2\\
3&4
\end{bmatrix}
=
1\times4-2\times3
=-2
$$

绝对值是 $2$，说明面积放大到原来的 $2$ 倍；负号说明方向翻转了。面积没有变成 $0$，平面没有被压扁，因此这张矩阵有可能逆转。

## 逆矩阵

前面已经看到，列相关时三个不同输入会得到同一个输出。这时只看见输出，无法判断原来是哪一个输入。逆矩阵要处理的就是反过来的问题：已知输出，能不能把输入唯一还原回来。

对方阵 $A$，如果存在矩阵 $A^{-1}$，满足：

$$
AA^{-1}=A^{-1}A=I
$$

就说 $A$ 可逆，$A^{-1}$ 是它的逆矩阵。先做 $A$、再做 $A^{-1}$，结果回到原向量：

$$
A^{-1}(A\boldsymbol{x})=\boldsymbol{x}
$$

所以逆矩阵的用处是撤销一次没有丢失信息的变换。单位矩阵 $I$ 表示“什么都不改”，乘回去得到 $I$，说明还原成功。

对 $n\times n$ 方阵，下面几件事等价：

- $A$ 可逆；
- $A$ 满秩，即 $\operatorname{rank}(A)=n$；
- $\det(A)\neq0$；
- 方程 $A\boldsymbol{x}=\boldsymbol{b}$ 对任意 $\boldsymbol{b}$ 都有唯一解；
- $A$ 没有把两个不同输入映射成同一个输出。

上一节那张 $\det=0$ 的矩阵不在这个名单里。它把平面压成一条直线，逆变换不存在。

### 二阶矩阵的逆

对：

$$
A=
\begin{bmatrix}
a&b\\
c&d
\end{bmatrix}
$$

只有当 $ad-bc\neq0$，也就是平面没有被压扁时，逆矩阵才存在：

$$
A^{-1}
=
\frac{1}{ad-bc}
\begin{bmatrix}
d&-b\\
-c&a
\end{bmatrix}
$$

取一张满秩矩阵，让手算数字保持整齐：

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

左上角是 $1\times(-5)+2\times3=1$；右上角是 $1\times2+2\times(-1)=0$。乘积是单位矩阵，说明这张逆矩阵确实能把变换撤回去。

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

方程

$$
A\boldsymbol{x}=\boldsymbol{b}
$$

问的是：哪一个输入 $\boldsymbol{x}$，经过矩阵 $A$ 之后会得到输出 $\boldsymbol{b}$。解方程，就是在做上一节说的还原。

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

仍用：

$$
A=
\begin{bmatrix}
1&2\\
3&5
\end{bmatrix},
\qquad
\boldsymbol{b}=
\begin{bmatrix}5\\13\end{bmatrix}
$$

先验证输入 $\begin{bmatrix}1\\2\end{bmatrix}$ 确实会得到这个输出：

$$
\begin{bmatrix}
1&2\\
3&5
\end{bmatrix}
\begin{bmatrix}1\\2\end{bmatrix}
=
\begin{bmatrix}
1\times1+2\times2\\
3\times1+5\times2
\end{bmatrix}
=
\begin{bmatrix}5\\13\end{bmatrix}
$$

所以方程的解就是 $\boldsymbol{x}=\begin{bmatrix}1\\2\end{bmatrix}$。用上一节求出的逆矩阵也可以还原：

$$
\begin{bmatrix}
-5&2\\
3&-1
\end{bmatrix}
\begin{bmatrix}5\\13\end{bmatrix}
=
\begin{bmatrix}
-5\times5+2\times13\\
3\times5+(-1)\times13
\end{bmatrix}
=
\begin{bmatrix}1\\2\end{bmatrix}
$$

实际数值计算通常不显式求逆，而是直接用线性方程求解器。`np.linalg.solve(A, b)` 通常比先算 `inv(A) @ b` 更快，也更稳定。它做的仍是同一件事：由输出找回输入。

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

如果换成前面那张 $\det=0$ 的矩阵，同一个输出可能对应许多输入，方程或者没有解，或者有无穷多解。这时不能再指望用一个逆矩阵把输入唯一找回来。

## 本文小结

- 线性组合用来看一组向量能生成哪些位置；矩阵乘向量就是对矩阵的列做线性组合。
- 线性相关表示某些向量没有提供新方向；列相关时，不同输入可能得到同一个输出。
- 秩在数去掉重复以后还剩几个独立方向；满秩表示形状允许保留的方向都还在。
- 行列式在测方阵变换后还留下多大面积；结果为 $0$ 表示平面被压扁。
- 方阵满秩、行列式非零和可逆是同一件事的不同表述。
- 逆矩阵用来把输出还原成输入，撤销一次没有丢失信息的线性变换。
- 解 $A\boldsymbol{x}=\boldsymbol{b}$ 是在找哪个输入产生了这个输出；数值计算优先直接求解。
