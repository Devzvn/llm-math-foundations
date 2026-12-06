---
title: 线性代数
section: 线性代数
order: 4
description: 从标量、向量和矩阵运算记到特征值、奇异值和卷积。
published: false
---
*课程：尚硅谷大模型技术之数学基础 · V1.2.1*

## 标量与向量

### 标量与向量的概念

#### 标量（scalar）

标量是一个单独的数，只有大小。

#### 向量（vector）

向量由标量组成，有大小有方向。

行向量：$\begin{pmatrix} 2 & 5 & 8 \end{pmatrix}$

列向量：$\begin{pmatrix} 2 \\ 5 \\ 8 \end{pmatrix}$

数学上通常把向量写成列向量。NumPy 里一维数组的形状是`(n,)`，没有“行向量 / 列向量”的区分；需要列向量时要用二维数组，例如`shape=(n, 1)`。

### 向量运算

#### 向量转置：列向量转置结果为行向量

$$
\boldsymbol{x}=\begin{pmatrix} 2 \\ 5 \\ 8 \end{pmatrix},\qquad
\boldsymbol{x}^{T}=\begin{pmatrix} 2 & 5 & 8 \end{pmatrix}
$$

#### 向量相加：对应元素相加

$$
\begin{pmatrix} 2 \\ 5 \\ 8 \end{pmatrix}
+\begin{pmatrix} 1 \\ 3 \\ 7 \end{pmatrix}
=\begin{pmatrix} 3 \\ 8 \\ 15 \end{pmatrix}
$$

#### 向量与标量相乘：标量与向量每个元素相乘

$$
3\times\begin{pmatrix} 2 \\ 5 \\ 8 \end{pmatrix}
=\begin{pmatrix} 6 \\ 15 \\ 24 \end{pmatrix}
$$

#### 向量内积：又称向量点乘，两向量对应元素乘积之和，结果为标量

$$
\langle \boldsymbol{x},\boldsymbol{y} \rangle
=\left\langle
\begin{pmatrix} 2 \\ 5 \\ 8 \end{pmatrix},
\begin{pmatrix} 1 \\ 3 \\ 7 \end{pmatrix}
\right\rangle
=2\times 1+5\times 3+8\times 7=73
$$

对应元素相乘得到的是另一个向量，不要和内积混淆：

$$
\begin{pmatrix} 2 \\ 5 \\ 8 \end{pmatrix}
\odot
\begin{pmatrix} 1 \\ 3 \\ 7 \end{pmatrix}
=\begin{pmatrix} 2 \\ 15 \\ 56 \end{pmatrix}
$$

两向量之间夹角满足

$$
\cos\theta=\frac{\langle \boldsymbol{x},\boldsymbol{y} \rangle}{\sqrt{\langle \boldsymbol{x},\boldsymbol{x} \rangle}\sqrt{\langle \boldsymbol{y},\boldsymbol{y} \rangle}}
$$

```python
import numpy as np

# 笔记中的两个向量：x = (2, 5, 8)，y = (1, 3, 7)
x = np.array([2, 5, 8])
y = np.array([1, 3, 7])
print(x, x.shape)  # 一维数组形状是 (3,)，没有行/列之分
print(x.T, x.T.shape)  # 一维转置形状不变

# [2 5 8] (3,)
# [2 5 8] (3,)
# 一维数组转置后形状不变

# 先变成 3×1 列向量，再转置，才得到 1×3 行向量
col = x.reshape(-1, 1)
print(col)  # 3×1
print(col.T, col.T.shape)  # 1×3

# [[2]
#  [5]
#  [8]]
# [[2 5 8]] (1, 3)

print(x + y)      # 对应相加：2+1, 5+3, 8+7
print(x * 3)      # 标量乘：每个分量乘 3
print(x * y)      # 对应相乘：2*1, 5*3, 8*7，结果仍是向量
print(x.dot(y))   # 内积：2*1 + 5*3 + 8*7 = 73
print(x @ y)      # 与 x.dot(y) 相同，也是内积

# [ 3  8 15]
# [ 6 15 24]
# [ 2 15 56]
# 73
# 73
```

`*`是对应元素相乘，`x.dot(y)`和`x @ y`才是内积。

向量很长时，内积会被长度抬高。余弦是把内积除以两个长度，只留下夹角。神经网络的注意力常用另一种缩放：维度为 $d$ 的两个向量 $\boldsymbol{q}$、$\boldsymbol{k}$，分数写成

$$
\frac{\boldsymbol{q}^{T}\boldsymbol{k}}{\sqrt{d}}
$$

softmax 把一组分数 $z_k$ 变成 $e^{z_k}/\sum_j e^{z_j}$，各项为正且和为 1。$\boldsymbol{q}=\boldsymbol{k}=(1,1,1,1)$ 时，$d=4$，内积是 4，缩放后是 2。把未缩放的分数 $(4,0)$ 和缩放后的 $(2,0)$ 分别送进 softmax，前者得到约 $(0.9820,0.0180)$，后者约 $(0.8808,0.1192)$。维度一大，不缩放的内积会把 softmax 推到接近 0 和 1，后面的梯度就很小。

```python
import numpy as np

def softmax(v):
    v = np.asarray(v, dtype=float)
    e = np.exp(v - v.max())  # 先减最大值，避免指数溢出
    return e / e.sum()

q = np.ones(4)
score = (q @ q) / np.sqrt(q.size)  # 点积再除以 sqrt(d)
print(f"{q @ q:.1f} {score:.1f}")
print(" ".join(f"{v:.4f}" for v in softmax([4.0, 0.0])))
print(" ".join(f"{v:.4f}" for v in softmax([2.0, 0.0])))

# 4.0 2.0
# 0.9820 0.0180
# 0.8808 0.1192
```

### 向量范数

范数（norm）是具有“长度”概念的函数。真正的范数需要满足非负性、齐次性（$\|c\boldsymbol{x}\|=|c|\,\|\boldsymbol{x}\|$）和三角不等式。

#### L0 范数（也称 0 范数）

$$
\|\boldsymbol{x}\|_{0}=非零元素的个数
$$

例如：

$$
\boldsymbol{x}=\begin{pmatrix} 0 \\ 2 \\ -1 \end{pmatrix},\qquad \|\boldsymbol{x}\|_{0}=2
$$

L0 并不满足齐次性：$\|c\boldsymbol{x}\|_{0}=\|\boldsymbol{x}\|_{0}$（$c\neq 0$），所以它不是严格意义上的范数，只是沿用了这个名字。它常用来度量稀疏程度。

#### L1 范数（也称和范数或 1 范数）

$$
\|\boldsymbol{x}\|_{1}=\sum_{i=1}^{m}{|x_{i}|}=|x_{1}|+\ldots+|x_{m}|
$$

例如：

$$
\boldsymbol{x}=\begin{pmatrix} 0 \\ 2 \\ -1 \end{pmatrix},\qquad \|\boldsymbol{x}\|_{1}=0+2+1=3
$$

#### L2 范数（也称欧几里得范数或 2 范数）

$$
\|\boldsymbol{x}\|_{2}=\left(\sum_{i=1}^{m}{|x_{i}|^{2}}\right)^{\frac{1}{2}}=\sqrt{|x_{1}|^{2}+\ldots+|x_{m}|^{2}}
$$

例如：

$$
\boldsymbol{x}=\begin{pmatrix} 0 \\ 2 \\ -1 \end{pmatrix},\qquad \|\boldsymbol{x}\|_{2}=\sqrt{0+4+1}=\sqrt{5}
$$

#### Lp 范数

$$
\|\boldsymbol{x}\|_{p}=\left(\sum_{i=1}^{m}{|x_{i}|^{p}}\right)^{\frac{1}{p}}
$$

在机器学习里，L2 范数常出现在权重衰减（L2 正则）中，倾向让参数整体变小；L1 正则更容易让部分参数变成 0，从而得到更稀疏的模型。

```python
import numpy as np

# 笔记中的例子：x = (0, 2, -1)
x = np.array([0.0, 2.0, -1.0])
print(np.linalg.norm(x, ord=0))  # L0：非零元素个数，0 不算，结果为 2
print(np.linalg.norm(x, ord=1))  # L1：|0| + |2| + |-1| = 3
print(np.linalg.norm(x, ord=2))  # L2：sqrt(0 + 4 + 1) = sqrt(5)

# 2.0
# 3.0
# 2.23606797749979
```

`2.23606797749979`就是$\sqrt{5}$。

## 矩阵与张量

### 矩阵的概念

一个$m\times n$的矩阵（matrix）是一个有$m$行$n$列元素的矩形阵列。用${R}^{m\times n}$表示所有$m\times n$实数矩阵的集合。

$$
\begin{bmatrix} 1 & 2 \\ 3 & 5 \\ 4 & 8 \end{bmatrix}\in {R}^{3\times 2}
$$

#### 方阵：行数等于列数的矩阵

$$
\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}\in {R}^{2\times 2}
$$

#### 对角矩阵：主对角线以外元素全为 0 的方阵

$$
\begin{bmatrix} 1 & 0 & 0 \\ 0 & 5 & 0 \\ 0 & 0 & 9 \end{bmatrix}
$$

#### 单位矩阵：主对角线元素全为 1 的对角矩阵

$$
\boldsymbol{I}_{3\times 3}=\begin{bmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \\ 0 & 0 & 1 \end{bmatrix}
$$

### 矩阵乘法

#### 矩阵乘法运算

两个矩阵的乘法仅当矩阵$\boldsymbol{A}$的列数和矩阵$\boldsymbol{B}$的行数相等时才能定义。如$\boldsymbol{A}\in {R}^{m\times n}$，$\boldsymbol{B}\in {R}^{n\times p}$，它们的乘积$\boldsymbol{AB}\in {R}^{m\times p}$，其中

$$
[\boldsymbol{AB}]_{ij}=\sum_{k=1}^{n}{a_{ik}b_{kj}}
$$

也就是：结果第$i$行第$j$列，等于$\boldsymbol{A}$的第$i$行与$\boldsymbol{B}$的第$j$列做内积。

例如：

$$
\begin{bmatrix} 1 & 0 & 2 \\ -1 & 3 & 1 \end{bmatrix}
\times
\begin{bmatrix} 3 & 1 \\ 2 & 1 \\ 1 & 0 \end{bmatrix}
=\begin{bmatrix} 5 & 1 \\ 4 & 2 \end{bmatrix}
$$

特别地，矩阵与单位矩阵相乘等于矩阵本身：

$$
\boldsymbol{AI}=\boldsymbol{A}\quad(\boldsymbol{A}\in {R}^{m\times n},\,\boldsymbol{I}\in {R}^{n\times n})
$$

或

$$
\boldsymbol{IA}=\boldsymbol{A}\quad(\boldsymbol{I}\in {R}^{n\times n},\,\boldsymbol{A}\in {R}^{n\times m})
$$

例如：

$$
\boldsymbol{AI}
=\begin{bmatrix} 1 & 2 \\ 3 & 5 \\ 4 & 8 \end{bmatrix}
\times
\begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}
=\begin{bmatrix} 1 & 2 \\ 3 & 5 \\ 4 & 8 \end{bmatrix}
=\boldsymbol{A}
$$

神经网络的一层线性变换$\boldsymbol{Wx}+\boldsymbol{b}$，本质就是矩阵乘向量再加偏置。

#### 矩阵乘法的性质

矩阵乘法满足结合律、左分配律和右分配律，**不满足交换律**，即一般有$\boldsymbol{AB}\neq \boldsymbol{BA}$（甚至$\boldsymbol{BA}$可能根本没法做）。

**结合律：**若$\boldsymbol{A}\in {R}^{m\times n},\boldsymbol{B}\in {R}^{n\times p},\boldsymbol{C}\in {R}^{p\times q}$，则$(\boldsymbol{AB})\boldsymbol{C}=\boldsymbol{A}(\boldsymbol{BC})$。

**左分配律：**若$\boldsymbol{A}\in {R}^{m\times n},\boldsymbol{B}\in {R}^{m\times n},\boldsymbol{C}\in {R}^{n\times p}$，则$(\boldsymbol{A}+\boldsymbol{B})\boldsymbol{C}=\boldsymbol{AC}+\boldsymbol{BC}$。

**右分配律：**若$\boldsymbol{A}\in {R}^{m\times n},\boldsymbol{B}\in {R}^{n\times p},\boldsymbol{C}\in {R}^{n\times p}$，则$\boldsymbol{A}(\boldsymbol{B}+\boldsymbol{C})=\boldsymbol{AB}+\boldsymbol{AC}$。

代码里要分清三种“乘法”：

- `A @ B`或`A.dot(B)`：矩阵乘法，要求列数与行数匹配。
- `A * B`：对应元素相乘（Hadamard 积），要求形状相同（或可广播）。
- `A * x`：若`x`是向量，常常是按列广播，**不是**矩阵乘向量。

```python
import numpy as np

# A、B 都是 2×3 矩阵
A = np.array([[1, 2, 3], [4, 5, 6]])
B = np.array([[1, 3, 7], [5, 0, 2]])
print(A)
print(A.shape)  # (2, 3)
print(A.T)  # 转置后变成 3×2：行变列
print(A.T.shape)

# [[1 2 3]
#  [4 5 6]]
# (2, 3)
# [[1 4]
#  [2 5]
#  [3 6]]
# (3, 2)

print(A + B)      # 对应元素相加
print((A + B).T)  # 先加再转置
print(A.T + B.T)  # 先转置再加，结果相同，验证 (A+B)^T = A^T + B^T

# [[ 2  5 10]
#  [ 9  5  8]]
# [[ 2  9]
#  [ 5  5]
#  [10  8]]
# [[ 2  9]
#  [ 5  5]
#  [10  8]]

print(A * 3)      # 每个元素乘 3
print(A * B)      # Hadamard 积：对应位置相乘，1*1、2*3、3*7 ...
print(A @ B.T)    # 矩阵乘法：A(2×3) 乘 B^T(3×2)，得到 2×2

# [[ 3  6  9]
#  [12 15 18]]
# [[ 1  6 21]
#  [20  0 12]]
# [[28 11]
#  [61 32]]

x = np.array([2, 3, 4])
print(A * x)  # 按列广播的对应相乘，不是矩阵乘向量 A @ x

# [[ 2  6 12]
#  [ 8 15 24]]
# 这是按列广播的对应相乘，不是 A 乘 x
```

`A @ B`无法计算，因为$2\times 3$不能左乘$2\times 3$；`A @ B.T`是$2\times 3$乘$3\times 2$，结果为$2\times 2$。

### 矩阵转置

#### 矩阵转置运算

矩阵$\boldsymbol{A}\in {R}^{m\times n}$的转置是一个$n\times m$的矩阵，记为$\boldsymbol{A}^{T}$。其中的第$i$个行向量是原矩阵的第$i$个列向量；或者说，转置矩阵$\boldsymbol{A}^{T}$第$i$行第$j$列的元素是原矩阵$\boldsymbol{A}$第$j$行第$i$列的元素。

$$
[\boldsymbol{A}^{T}]_{ij}=a_{ji}
$$

$$
\boldsymbol{A}=\begin{bmatrix} 1 & 2 \\ 3 & 5 \\ 4 & 8 \end{bmatrix}\in {R}^{3\times 2},\qquad
\boldsymbol{A}^{T}=\begin{bmatrix} 1 & 3 & 4 \\ 2 & 5 & 8 \end{bmatrix}\in {R}^{2\times 3}
$$

#### 矩阵转置的性质

$$
(\boldsymbol{A}^{T})^{T}=\boldsymbol{A}
$$

$$
(\boldsymbol{A}+\boldsymbol{B})^{T}=\boldsymbol{A}^{T}+\boldsymbol{B}^{T}
$$

$$
(k\boldsymbol{A})^{T}=k\boldsymbol{A}^{T}
$$

$$
(\boldsymbol{AB})^{T}=\boldsymbol{B}^{T}\boldsymbol{A}^{T}
$$

最后一条很常用：乘积的转置等于转置后**反过来乘**。

### 矩阵的逆

对于方阵$\boldsymbol{A}$，如果存在另一个方阵$\boldsymbol{A}^{-1}$，使得$\boldsymbol{A}\boldsymbol{A}^{-1}=\boldsymbol{I}$成立，此时$\boldsymbol{A}^{-1}\boldsymbol{A}=\boldsymbol{I}$也同样成立。称$\boldsymbol{A}^{-1}$为$\boldsymbol{A}$的逆矩阵。

并非每个方阵都有逆。可逆的充要条件是$\boldsymbol{A}$满秩，等价于$\det(\boldsymbol{A})\neq 0$。不可逆的方阵称为奇异矩阵。

例如：

$$
\boldsymbol{A}\boldsymbol{A}^{-1}
=\begin{bmatrix} 1 & 2 \\ 3 & 5 \end{bmatrix}
\times
\begin{bmatrix} -5 & 2 \\ 3 & -1 \end{bmatrix}
=\begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}
=\boldsymbol{I}
$$

中间计算是$1\times(-5)+2\times 3=1$，$1\times 2+2\times(-1)=0$，$3\times(-5)+5\times 3=0$，$3\times 2+5\times(-1)=1$。

非方阵没有通常意义下的逆，但可以求**伪逆**（Moore-Penrose 伪逆）。对行满秩矩阵$\boldsymbol{A}\in {R}^{m\times n}$（$m<n$），有$\boldsymbol{A}\boldsymbol{A}^{+}=\boldsymbol{I}_{m}$，但$\boldsymbol{A}^{+}\boldsymbol{A}$一般不是单位阵。

```python
import numpy as np

# 笔记中的可逆方阵 C = [[1, 2], [3, 5]]
C = np.array([[1, 2], [3, 5]])
C_inv = np.linalg.inv(C)   # 求逆，应得 [[-5, 2], [3, -1]]
print(C_inv)
print(C @ C_inv)           # 验证 C C^{-1} 是否为单位阵

# [[-5.  2.]
#  [ 3. -1.]]
# [[1.00000000e+00 2.22044605e-16]
#  [4.44089210e-16 1.00000000e+00]]

# 浮点误差会让结果接近单位阵而不是精确的 0/1
print(np.around(C_inv).astype(int))  # 四舍五入后对照笔记里的整数逆
print(C @ np.around(C_inv).astype(int))

# [[-5  2]
#  [ 3 -1]]
# [[1 0]
#  [0 1]]

# A 是 2×3，不是方阵，没有普通逆，只能求伪逆
A = np.array([[1, 2, 3], [4, 5, 6]])
A_pinv = np.linalg.pinv(A)
print(A_pinv)
print(A @ A_pinv)   # 左侧接近 2×2 单位阵
print(A_pinv @ A)   # 右侧是 3×3，一般不是单位阵

# [[-0.94444444  0.44444444]
#  [-0.11111111  0.11111111]
#  [ 0.72222222 -0.22222222]]
# [[ 1.00000000e+00  3.05311332e-16]
#  [-4.44089210e-16  1.00000000e+00]]
# [[ 0.83333333  0.33333333 -0.16666667]
#  [ 0.33333333  0.33333333  0.33333333]
#  [-0.16666667  0.33333333  0.83333333]]
```

$2\times 3$的$\boldsymbol{A}$左乘伪逆得到近似$2\times 2$单位阵；反过来得到的是$3\times 3$矩阵，不是单位阵。

### 其他矩阵运算

#### 矩阵的向量化

矩阵$\boldsymbol{A}\in {R}^{m\times n}$的向量化$\mathrm{vec}(\boldsymbol{A})$将矩阵$\boldsymbol{A}$的元素**按列**排列成一个$mn\times 1$的向量。

$$
\mathrm{vec}(\boldsymbol{A})=[a_{11},\ldots,a_{m1},\ldots,a_{1n},\ldots,a_{mn}]^{T}
$$

矩阵也可以转化为行向量$\mathrm{rvec}(\boldsymbol{A})$，称为矩阵的行向量化，即**按行**展开。

$$
\mathrm{rvec}(\boldsymbol{A})=[a_{11},\ldots,a_{1n},\ldots,a_{m1},\ldots,a_{mn}]
$$

例如：$\boldsymbol{A}=\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}$，则

$$
\mathrm{vec}(\boldsymbol{A})=\begin{pmatrix} 1 \\ 3 \\ 2 \\ 4 \end{pmatrix},\qquad
\mathrm{rvec}(\boldsymbol{A})=\begin{pmatrix} 1 & 2 & 3 & 4 \end{pmatrix}
$$

NumPy 的`flatten()`默认按行展开（C 顺序），对应$\mathrm{rvec}$；按列展开要写`order="F"`，才对应$\mathrm{vec}$。

#### 矩阵的内积

矩阵$\boldsymbol{A}\in {R}^{m\times n}$和矩阵$\boldsymbol{B}\in {R}^{m\times n}$的内积记作$\langle \boldsymbol{A},\boldsymbol{B} \rangle$，它是两个矩阵对应元素乘积之和，是一个标量。

$$
\langle \boldsymbol{A},\boldsymbol{B} \rangle=\langle \mathrm{vec}(\boldsymbol{A}),\mathrm{vec}(\boldsymbol{B}) \rangle=\sum_{i,j}{a_{ij}b_{ij}}
$$

#### 矩阵的 Hadamard 积

矩阵$\boldsymbol{A}\in {R}^{m\times n}$和矩阵$\boldsymbol{B}\in {R}^{m\times n}$的 Hadamard 积记作$\boldsymbol{A}\odot \boldsymbol{B}$，它是两个矩阵对应元素的乘积，是一个$m\times n$的矩阵。

$$
(\boldsymbol{A}\odot \boldsymbol{B})_{ij}=a_{ij}b_{ij}
$$

#### 矩阵的 Kronecker 积

矩阵$\boldsymbol{A}\in {R}^{m\times n}$和矩阵$\boldsymbol{B}\in {R}^{p\times q}$的 Kronecker 积记作$\boldsymbol{A}\otimes \boldsymbol{B}$，它是矩阵$\boldsymbol{A}$中每个元素与矩阵$\boldsymbol{B}$的乘积，是一个$mp\times nq$的矩阵。

$$
\boldsymbol{A}\otimes \boldsymbol{B}
=\begin{bmatrix}
a_{11}\boldsymbol{B} & a_{12}\boldsymbol{B} & \cdots & a_{1n}\boldsymbol{B} \\
a_{21}\boldsymbol{B} & a_{22}\boldsymbol{B} & \cdots & a_{2n}\boldsymbol{B} \\
\vdots & \vdots & \ddots & \vdots \\
a_{m1}\boldsymbol{B} & a_{m2}\boldsymbol{B} & \cdots & a_{mn}\boldsymbol{B}
\end{bmatrix}
$$

Kronecker 积也称为直积或张量积。

```python
import numpy as np

A = np.array([[1, 2, 3], [4, 5, 6]])
B = np.array([[1, 3, 7], [5, 0, 2]])

print(A.flatten())            # 按行展开，对应 rvec：[1, 2, 3, 4, 5, 6]
print(A.flatten(order="F"))    # 按列展开，对应 vec：[1, 4, 2, 5, 3, 6]
print(np.sum(A * B))          # 矩阵内积：对应元素乘完再求和，1+6+21+20+0+12=60
print(np.multiply(A, B))      # Hadamard 积，与 A * B 相同
print(np.kron(A, B))          # Kronecker 积：A 的每个元素各自乘上整个 B，形状 4×9

# [1 2 3 4 5 6]
# [1 4 2 5 3 6]
# 60
# [[ 1  6 21]
#  [20  0 12]]
# [[ 1  3  7  2  6 14  3  9 21]
#  [ 5  0  2 10  0  4 15  0  6]
#  [ 4 12 28  5 15 35  6 18 42]
#  [20  0  8 25  0 10 30  0 12]]
```

`A.flatten()`得到`[1 2 3 4 5 6]`，是按行展开；`order="F"`得到`[1 4 2 5 3 6]`，是按列展开。内积$1+6+21+20+0+12=60$。Kronecker 积的形状是$4\times 9$。

### 张量

张量（tensor）可视为多维数组，是标量、1 维向量和 2 维矩阵的高维推广。深度学习框架里的“张量”通常就指带形状的多维数组。

例如：形状为$(2,2,3)$的 3 维张量

```python
import numpy as np

# 最外层长度 2，每个元素是一个 2×3 矩阵，所以形状是 (2, 2, 3)
tensor = np.array([
    [[1, 2, 3], [4, 5, 6]],
    [[7, 8, 9], [10, 11, 12]],
])
print(tensor)
print(tensor.shape)  # (2, 2, 3)：2 个 2×3 切片叠在一起

# [[[ 1  2  3]
#   [ 4  5  6]]
#
#  [[ 7  8  9]
#   [10 11 12]]]
# (2, 2, 3)
```

可以把它理解成“2 个$2\times 3$矩阵叠在一起”。笔记插图里的写法是同一思想：每个切片都是一个矩阵。

$$
\left[
\begin{matrix}
\begin{bmatrix} 1 & 2 \\ 3 & 5 \\ 4 & 8 \end{bmatrix}
&
\begin{bmatrix} 3 & 2 \\ 1 & 6 \\ 7 & 3 \end{bmatrix}
&
\begin{bmatrix} 5 & 6 \\ 9 & 1 \\ 2 & 4 \end{bmatrix}
\end{matrix}
\right]
$$

## 矩阵求导

矩阵求导的本质就是函数对变元的每个元素逐个求导，只是写成了向量、矩阵的形式。

有一个容易踩坑的约定：**分子布局**和**分母布局**。两者相差一个转置。本笔记采用**分母布局**：标量对向量求导，结果与该向量同形状（列向量对列向量，得到列梯度）。不同教材、博客里的公式若差一个转置，多半是布局不同，不一定是谁算错了。

为方便理解，这里对变元（自变量）和函数作统一的符号规定：

- $\boldsymbol{x}=[x_{1},x_{2},\ldots,x_{m}]^{T}\in {R}^{m}$为实向量变元。
- $\boldsymbol{X}=[\boldsymbol{x}_{1},\boldsymbol{x}_{2},\ldots,\boldsymbol{x}_{m}]^{T}\in {R}^{m\times n}$为实矩阵变元。
- $f(\boldsymbol{x})\in R$为实标量函数，其变元$\boldsymbol{x}$为实向量。
- $f(\boldsymbol{X})\in R$为实标量函数，其变元$\boldsymbol{X}$为实矩阵。
- $\boldsymbol{f}(\boldsymbol{x})\in {R}^{p}$为实向量函数，其变元$\boldsymbol{x}$为实向量。
- $\boldsymbol{f}(\boldsymbol{X})\in {R}^{p}$为实向量函数，其变元$\boldsymbol{X}$为实矩阵。

当然，函数也可以是矩阵形式$\boldsymbol{F}$，可以看作是向量函数的扩展。

### 典型计算场景

**（1）标量$f(\boldsymbol{x})$对向量$\boldsymbol{x}$求导**

数学上一般定义向量为列向量。由于$\boldsymbol{x}=[x_{1},x_{2},\ldots,x_{m}]^{T}$，所以

$$
f(\boldsymbol{x})=f(x_{1},x_{2},\ldots,x_{m})
$$

它对向量变元$\boldsymbol{x}$求导，本质就是对$\boldsymbol{x}$的每个元素求偏导，结果仍是$m\times 1$列向量（也就是梯度）：

$$
\frac{\partial f(\boldsymbol{x})}{\partial \boldsymbol{x}}
=\left[\frac{\partial f}{\partial x_{1}},\frac{\partial f}{\partial x_{2}},\ldots,\frac{\partial f}{\partial x_{m}}\right]^{T}
$$

例如：函数$f(x_{1},x_{2})=x_{1}^{2}+x_{1}x_{2}+2x_{2}^{2}$，令$\boldsymbol{x}=[x_{1},x_{2}]^{T}$，则

$$
\frac{\partial f(\boldsymbol{x})}{\partial \boldsymbol{x}}
=\begin{bmatrix} 2x_{1}+x_{2} \\ x_{1}+4x_{2} \end{bmatrix}
$$

**（2）标量$f(\boldsymbol{X})$对矩阵$\boldsymbol{X}$求导**

变元$\boldsymbol{X}$是一个$m\times n$的矩阵：

$$
\boldsymbol{X}
=\begin{bmatrix}
x_{11} & x_{12} & \ldots & x_{1n} \\
x_{21} & x_{22} & \ldots & x_{2n} \\
\vdots & \vdots & \ddots & \vdots \\
x_{m1} & x_{m2} & \ldots & x_{mn}
\end{bmatrix}
\in {R}^{m\times n}
$$

那么$f$对$\boldsymbol{X}$求导，同样是对其中的每个元素求导，结果形状与$\boldsymbol{X}$相同：

$$
\frac{\partial f(\boldsymbol{X})}{\partial \boldsymbol{X}}
=\begin{bmatrix}
\frac{\partial f}{\partial x_{11}} & \frac{\partial f}{\partial x_{12}} & \ldots & \frac{\partial f}{\partial x_{1n}} \\
\frac{\partial f}{\partial x_{21}} & \frac{\partial f}{\partial x_{22}} & \ldots & \frac{\partial f}{\partial x_{2n}} \\
\vdots & \vdots & \ddots & \vdots \\
\frac{\partial f}{\partial x_{m1}} & \frac{\partial f}{\partial x_{m2}} & \ldots & \frac{\partial f}{\partial x_{mn}}
\end{bmatrix}
$$

**（3）向量$\boldsymbol{f}(x)$对标量$x$求导**

对于向量函数$\boldsymbol{f}$，可以写为：

$$
\boldsymbol{f}(x)=[f_{1}(x),f_{2}(x),\ldots,f_{p}(x)]^{T}
$$

此时的$\boldsymbol{f}$可以看作多个函数的组合，对$x$求导时，让其中的每个元素分别对$x$求导即可：

$$
\frac{\partial \boldsymbol{f}(x)}{\partial x}
=\left[\frac{\partial f_{1}}{\partial x},\frac{\partial f_{2}}{\partial x},\ldots,\frac{\partial f_{p}}{\partial x}\right]^{T}
$$

例如：函数$\boldsymbol{f}(x)=\begin{bmatrix} 2x^{2}+3x+1 \\ \sin x \end{bmatrix}$，则

$$
\frac{\partial \boldsymbol{f}(x)}{\partial x}
=\begin{bmatrix} 4x+3 \\ \cos x \end{bmatrix}
$$

**（4）向量$\boldsymbol{f}(\boldsymbol{x})$对向量$\boldsymbol{x}$求导（了解）**

类似（3）中的分析，向量函数$\boldsymbol{f}$可以写为：

$$
\boldsymbol{f}(\boldsymbol{x})=[f_{1}(\boldsymbol{x}),f_{2}(\boldsymbol{x}),\ldots,f_{p}(\boldsymbol{x})]^{T}
$$

这里$\boldsymbol{f}$的每一个元素，都是变元$\boldsymbol{x}$为向量的实标量函数。接下来只要应用（1）中的结论，将$\boldsymbol{f}$中的每个标量函数对$\boldsymbol{x}$求导，再按行排好：

$$
\frac{\partial \boldsymbol{f}(\boldsymbol{x})}{\partial \boldsymbol{x}}
=\begin{bmatrix}
\frac{\partial f_{1}}{\partial x_{1}} & \frac{\partial f_{1}}{\partial x_{2}} & \ldots & \frac{\partial f_{1}}{\partial x_{m}} \\
\frac{\partial f_{2}}{\partial x_{1}} & \frac{\partial f_{2}}{\partial x_{2}} & \ldots & \frac{\partial f_{2}}{\partial x_{m}} \\
\vdots & \vdots & \ddots & \vdots \\
\frac{\partial f_{p}}{\partial x_{1}} & \frac{\partial f_{p}}{\partial x_{2}} & \ldots & \frac{\partial f_{p}}{\partial x_{m}}
\end{bmatrix}
\in {R}^{p\times m}
$$

这个$p\times m$矩阵称为**雅可比矩阵**（Jacobian）。第$i$行是$f_{i}$对$\boldsymbol{x}$的梯度转置，第$j$列是$\boldsymbol{f}$对$x_{j}$的偏导。

### 常用求导结果

下面公式均按分母布局书写。

$$
\frac{\partial \boldsymbol{x}^{T}\boldsymbol{a}}{\partial \boldsymbol{x}}=\frac{\partial \boldsymbol{a}^{T}\boldsymbol{x}}{\partial \boldsymbol{x}}=\boldsymbol{a}
$$

$$
\frac{\partial \boldsymbol{x}^{T}\boldsymbol{x}}{\partial \boldsymbol{x}}=2\boldsymbol{x}
$$

$$
\frac{\partial \boldsymbol{Ax}}{\partial \boldsymbol{x}}=\boldsymbol{A}^{T}
$$

$$
\frac{\partial \boldsymbol{x}^{T}\boldsymbol{A}}{\partial \boldsymbol{x}}=\boldsymbol{A}
$$

$$
\frac{\partial \boldsymbol{x}^{T}\boldsymbol{Ax}}{\partial \boldsymbol{x}}=(\boldsymbol{A}^{T}+\boldsymbol{A})\boldsymbol{x}
$$

当$\boldsymbol{A}$对称时，上式简化为$2\boldsymbol{Ax}$。线性回归里的平方损失对参数求导，就会用到这一条。

$$
\frac{\partial \boldsymbol{a}^{T}\boldsymbol{Xb}}{\partial \boldsymbol{X}}=\boldsymbol{a}\boldsymbol{b}^{T}
$$

$$
\frac{\partial \boldsymbol{a}^{T}\boldsymbol{X}^{T}\boldsymbol{b}}{\partial \boldsymbol{X}}=\boldsymbol{b}\boldsymbol{a}^{T}
$$

$$
\frac{\partial \boldsymbol{a}^{T}\boldsymbol{X}\boldsymbol{X}^{T}\boldsymbol{b}}{\partial \boldsymbol{X}}=\boldsymbol{a}\boldsymbol{b}^{T}\boldsymbol{X}+\boldsymbol{b}\boldsymbol{a}^{T}\boldsymbol{X}
$$

$$
\frac{\partial \boldsymbol{a}^{T}\boldsymbol{X}^{T}\boldsymbol{Xb}}{\partial \boldsymbol{X}}=\boldsymbol{Xb}\boldsymbol{a}^{T}+\boldsymbol{Xa}\boldsymbol{b}^{T}
$$

### 梯度矩阵

对于实向量变元$\boldsymbol{x}$，实标量函数$f(\boldsymbol{x})$的梯度向量为$m\times 1$的列向量（与$\boldsymbol{x}$形状相同）：

$$
\nabla_{\boldsymbol{x}}f(\boldsymbol{x})
=\frac{\partial f(\boldsymbol{x})}{\partial \boldsymbol{x}}
=\left[\frac{\partial f(\boldsymbol{x})}{\partial x_{1}},\frac{\partial f(\boldsymbol{x})}{\partial x_{2}},\ldots,\frac{\partial f(\boldsymbol{x})}{\partial x_{m}}\right]^{T}
$$

对于矩阵变元$\boldsymbol{X}$（$m\times n$），可以类似地得到$f(\boldsymbol{X})$的梯度矩阵：

$$
\nabla_{\boldsymbol{X}}f(\boldsymbol{X})
=\frac{\partial f(\boldsymbol{X})}{\partial \boldsymbol{X}}
=\begin{bmatrix}
\frac{\partial f(\boldsymbol{X})}{\partial x_{11}} & \cdots & \frac{\partial f(\boldsymbol{X})}{\partial x_{1n}} \\
\vdots & \ddots & \vdots \\
\frac{\partial f(\boldsymbol{X})}{\partial x_{m1}} & \cdots & \frac{\partial f(\boldsymbol{X})}{\partial x_{mn}}
\end{bmatrix}
\in {R}^{m\times n}
$$

类似地，$f(\boldsymbol{x})$的二阶偏导构成的矩阵被称为**黑塞矩阵**（Hessian Matrix）：

$$
H(\boldsymbol{x})=\left[\frac{\partial^{2}f}{\partial x_{i}\partial x_{j}}\right]_{m\times m}
$$

黑塞矩阵是一维情形二阶导数的多元推广。若在驻点处$H$正定，则该点是局部极小；负定则是局部极大。牛顿法等二阶优化方法会用到黑塞矩阵，但深度网络里通常只用一阶梯度，因为黑塞的存储和计算都更贵。

## 秩、特征值与正定

### 线性相关与秩

一组向量里，如果存在不全为 0 的系数使它们的线性组合等于 $\boldsymbol{0}$，就称这组向量**线性相关**。矩阵的**秩**是列向量里最大线性无关组的个数，也等于行向量里的那个个数。

$$
\begin{bmatrix} 1 & 2 \\ 2 & 4 \end{bmatrix}
$$

第二列是第一列的 2 倍，秩为 1。方阵的秩小于阶数时，行列式为 0，没有逆。线性回归的正规方程要解 $X^{T}X\boldsymbol{\beta}=X^{T}\boldsymbol{y}$。$X$ 的列线性相关时，$X^{T}X$ 不可逆；岭回归加上 $\lambda I$ 之后才可逆。

### 特征值与特征向量

对方阵 $A$，如果存在非零向量 $\boldsymbol{v}$ 和标量 $\lambda$，使

$$
A\boldsymbol{v}=\lambda\boldsymbol{v}
$$

则 $\lambda$ 是**特征值**，$\boldsymbol{v}$ 是对应的**特征向量**。$A\boldsymbol{v}$ 仍落在 $\boldsymbol{v}$ 所在的直线上：$\lambda>0$ 时方向不变，$\lambda<0$ 时方向相反。$\lambda$ 满足 $\det(A-\lambda I)=0$。

$$
A=\begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}
$$

的特征值是 $3$ 和 $1$。对应方向 $(1,1)$ 和 $(1,-1)$：

$$
A\begin{bmatrix}1\\1\end{bmatrix}=3\begin{bmatrix}1\\1\end{bmatrix},\qquad
A\begin{bmatrix}1\\-1\end{bmatrix}=\begin{bmatrix}1\\-1\end{bmatrix}
$$

对称矩阵里，不同特征值的特征向量相互正交。把它们单位化后拼成正交矩阵 $Q$，就有 $A=Q\Lambda Q^{T}$，$\Lambda$ 是特征值组成的对角矩阵。主成分分析找的就是协方差矩阵的这组方向：特征值大的方向，数据散得更开。

### 正定

对称矩阵 $A$ 称为**正定**，如果对任意非零 $\boldsymbol{x}$ 都有 $\boldsymbol{x}^{T}A\boldsymbol{x}>0$。这等价于所有特征值为正。正定时，二次函数 $\frac{1}{2}\boldsymbol{x}^{T}A\boldsymbol{x}$ 有唯一的全局最小。损失在驻点处的黑塞矩阵正定，该驻点就是局部极小。

$X^{T}X$ 一定半正定：$\boldsymbol{v}^{T}X^{T}X\boldsymbol{v}=\|X\boldsymbol{v}\|^{2}\ge 0$。列满秩时它正定，正规方程有唯一解。

$$
\begin{bmatrix} 2 & 0 \\ 0 & 3 \end{bmatrix}
$$

特征值是 2 和 3，正定。$\boldsymbol{x}=(1,-2)$ 时，$\boldsymbol{x}^{T}A\boldsymbol{x}=14$。

$$
\begin{bmatrix} 1 & 2 \\ 2 & 1 \end{bmatrix}
$$

特征值是 $3$ 和 $-1$，有的方向上二次型为负，不是正定。

### 奇异值分解

任意实矩阵 $A$ 都可以写成

$$
A=U\Sigma V^{T}
$$

$U$、$V$ 是正交矩阵，$U^{T}U=I$，$V^{T}V=I$。$\Sigma$ 的对角元 $\sigma_{i}\ge 0$，称为**奇异值**，通常从大到小排列。$\sigma_{i}^{2}$ 是 $A^{T}A$ 的特征值，$V$ 的列是对应的特征向量。

$\mathrm{diag}(3,4)$ 的奇异值是 $4$ 和 $3$，用分解乘回去仍得到原矩阵。$A^{T}A=\mathrm{diag}(9,16)$，特征值正好是奇异值的平方。

只保留最大的几个奇异值，得到原矩阵的低秩近似。主成分分析保留的就是对应大奇异值的那些方向。

```python
import numpy as np

A = np.array([[2.0, 1.0], [1.0, 2.0]])
lam, V = np.linalg.eig(A)
print(" ".join(f"{v:.1f}" for v in np.sort(lam)))
print(f"{V[:, 0] @ V[:, 1]:.1f}")  # 不同特征值的特征向量正交

R = np.array([[1.0, 2.0], [2.0, 4.0]])
print(np.linalg.matrix_rank(R), np.linalg.det(R))  # 列成倍数，秩为 1，行列式为 0

B = np.array([[1.0, 2.0], [2.0, 1.0]])
print(" ".join(f"{v:.1f}" for v in np.sort(np.linalg.eigvalsh(B))))  # 有负特征值，不是正定

M = np.array([[3.0, 0.0], [0.0, 4.0]])
U, S, Vt = np.linalg.svd(M)
print(" ".join(f"{v:.1f}" for v in S))
print(np.round(U @ np.diag(S) @ Vt, 1))  # 乘回去恢复原矩阵

# 1.0 3.0
# 0.0
# 1 0.0
# -1.0 3.0
# 4.0 3.0
# [[3. 0.]
#  [0. 4.]]
```

## 卷积与互相关

把一个小的核在输入上滑动，每个位置做一次内积，得到一张新的图。深度学习框架里称为卷积的运算，实现的是**互相关**：核不翻转。

一维输入 $\boldsymbol{x}=(1,2,3,4)$，核 $\boldsymbol{k}=(1,0,-1)$，从左到右、不补零：

$$
1\cdot 1+2\cdot 0+3\cdot(-1)=-2
$$

$$
2\cdot 1+3\cdot 0+4\cdot(-1)=-2
$$

输出 $(-2,-2)$。这个核看的是右边比左边大多少，这里每一步都是右边比左边大 2，所以结果都是 $-2$。

图像是二维，核也是二维。多个输入通道时，每个通道各有一个核，同一位置的内积再相加。无论几维，局部这一步都是内积，整层对输入仍是线性的。非线性来自后面的激活函数。

```python
import numpy as np

x = np.array([1.0, 2, 3, 4])
k = np.array([1.0, 0, -1])
out = np.array([np.dot(x[i:i + 3], k) for i in range(2)])  # 核长 3，不补零，得到 2 个数
print(out)

# [-2. -2.]
```

