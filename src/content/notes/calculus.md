---
title: 高等数学
section: 微积分
order: 6
description: 从导数、梯度和泰勒公式记到反向传播里会用到的那几步。
published: false
---
## 导数

### 导数的概念

**导数**（derivative）是微积分中的一个概念。函数在某一点的导数是指这个函数在这一点附近的变化率（即函数在这一点的切线斜率）。导数的本质是通过极限的概念对函数进行局部的线性逼近。

![img_001](/imgs/math/img_001.png)

当函数 $f$ 的自变量在一点 $x_{0}$ 上产生一个增量 $\Delta x$ 时，函数输出值的增量 $\Delta y$ 与自变量增量 $\Delta x$ 的比值在 $\Delta x$ 趋于 0 时的极限如果存在，即为 $f$ 在 $x_{0}$ 处的导数，记作 $f'(x_{0})$、$\frac{df}{dx}(x_{0})$ 或 $\left.\frac{df}{dx}\right\vert_{x=x_{0}}$。

$$
f'(x_{0})=\lim_{\Delta x \rightarrow 0}{\frac{f(x_{0}+\Delta x)-f(x_{0})}{\Delta x}}
$$

![img_002](/imgs/math/img_002.png)

例如在运动学中，物体的位移对于时间的导数就是物体的瞬时速度：$v=\frac{dx}{dt}$。

在机器学习中，损失函数对参数的导数（更一般是梯度）描述了“参数往哪个方向调、损失会变大还是变小”。训练时沿负梯度方向更新参数，就是为了让损失尽快下降。

### 基本函数的导数

| **说明** | **公式** | **例子** |
| --- | --- | --- |
| **常数的导数** | $(C)'=0$ | $(3)'=0$ |
| **幂函数的导数** | $(x^{\alpha})'=\alpha x^{\alpha-1}$ | $(x^{3})'=3x^{2}$ |
| **指数函数的导数** | $(a^{x})'=a^{x}\ln a$ | $(3^{x})'=3^{x}\ln 3$ |
| **指数函数的导数** | $(e^{x})'=e^{x}$ | — |
| **对数函数的导数** | $(\log_{a} x)'=\frac{1}{x\ln a}$ | $(\log_{3} x)'=\frac{1}{x\ln 3}$ |
| **对数函数的导数** | $(\ln x)'=\frac{1}{x}$ | — |
| **三角函数的导数** | $(\sin x)'=\cos x$ | — |
| **三角函数的导数** | $(\cos x)'=-\sin x$ | — |
| **三角函数的导数** | $(\tan x)'=\sec^{2} x=\frac{1}{\cos^{2} x}$ | — |
| **三角函数的导数** | $(\cot x)'=-\csc^{2} x=\frac{-1}{\sin^{2} x}$ | — |

$e^{x}$ 是 $a^{x}$ 在 $a=e$ 时的特例，因为 $\ln e=1$。同样，$\ln x=\log_{e} x$。

### 导数的求导法则

| **说明** | **公式** |
| --- | --- |
| **两函数之和求导** | $(f+g)'=f'+g'$ |
| **两函数之积求导** | $(fg)'=f'g+fg'$ |
| **两函数之商求导** | $\left(\frac{f}{g}\right)'=\frac{f'g-fg'}{g^{2}}$（要求$g\neq 0$） |
| **复合函数的导数（链式法则）** | 若$f(x)=h[g(x)]$，则$f'(x)=h'[g(x)]\cdot g'(x)$ |

例如：求函数$f(x)=x^{4}+\sin(x^{2})-\ln(x)\,e^{x}+7$在$x=3$处的导数。

先逐项求导。其中$\sin(x^{2})$要用链式法则：外层$\sin u$的导数是$\cos u$，内层$u=x^{2}$的导数是$2x$。$\ln(x)\,e^{x}$要用乘法法则：

$$
\begin{aligned}
f'(x)
&=4x^{3}+\cos(x^{2})\cdot 2x-\left(\frac{1}{x}e^{x}+\ln(x)\,e^{x}\right) \\
&=4x^{3}+2x\cos(x^{2})-\frac{e^{x}}{x}-\ln(x)\,e^{x}
\end{aligned}
$$

代入$x=3$：

$$
f'(3)=108+6\cos 9-\frac{e^{3}}{3}-\ln 3\cdot e^{3}
$$

用定义做数值差分，可以核对解析结果：

```python
import numpy as np

# 笔记中的例子：f(x) = x^4 + sin(x^2) - ln(x) * e^x + 7
def f(x):
    return x**4 + np.sin(x**2) - np.log(x) * np.exp(x) + 7

x0 = 3.0
h = 1e-6  # 差分步长：太大切断误差大，太小又放大浮点误差
# 用导数定义做数值近似：[f(x0+h) - f(x0)] / h
approx = (f(x0 + h) - f(x0)) / h
# 按求导法则写出的解析值：4x^3 + 2x cos(x^2) - e^x/x - ln(x) e^x，再代入 x=3
exact = (
    4 * x0**3
    + 2 * x0 * np.cos(x0**2)
    - np.exp(x0) / x0
    - np.log(x0) * np.exp(x0)
)
print(approx)  # 数值差分
print(exact)  # 解析导数，两者应接近

# 73.77185083612403
# 73.77182176598502
```

差分步长$h$越小，近似值越接近解析导数；太大则截断误差明显，太小又会放大浮点误差。

### 利用导数求极值

导数等于零的点称为函数的**驻点**（或极值可疑点），在这类点上函数可能会取得**极大值**或**极小值**。进一步判断则需要知道导数在附近的符号。

- 若在驻点左侧$f'>0$、右侧$f'<0$，则该点是极大值点。
- 若在驻点左侧$f'<0$、右侧$f'>0$，则该点是极小值点。
- 若两侧同号，则该点不是极值点。

例如，$f(x)=x^{3}$在$x=0$处导数为 0，但左侧、右侧导数都非负，并不会取得极大值或者极小值。

![img_003](/imgs/math/img_003.png)

![img_004](/imgs/math/img_004.png)

驻点只是“可能取到极值”，不是充分条件。后面的二阶导数可以帮助做进一步判断。

### 二阶导数

#### 二阶导数的概念

在微积分中，函数的二阶导数是函数导数的导数。粗略来说，某个量的二阶导数描述该量变化率变化的快慢。例如物体位置对时间的二阶导数是物体的瞬时加速度，即该物体速度随时间的变化率：$a=\frac{dv}{dt}=\frac{d^{2}x}{dt^{2}}$。

函数$f$的二阶导数通常记作$f''$、$\frac{d^{2}y}{dx^{2}}$或$\frac{d}{dx}\left(\frac{dy}{dx}\right)$。

#### 二阶导数与函数凹凸的关系

函数的二阶导数描述了函数图像的凹凸方向和程度。若二阶导数在某区间恒为正，则函数在该区间向上弯（也称**下凸函数**，convex）。反之，若二阶导数在某区间恒为负，则函数在该区间向下弯（也称**上凸函数**，concave）。

![img_005](/imgs/math/img_005.png)

若函数的二阶导数在某点左右异号，则图像由向上弯转为向下弯，或反之。这种点称之为**拐点**。若二阶导数连续，则在该点处二阶导数为 0。但反之二阶导数为 0 的点不一定是拐点。如$f(x)=x^{4}$，在$x=0$处有$f''(0)=0$，但$f(x)$在实数系上无拐点。

![img_006](/imgs/math/img_006.png)

二阶导数与凹凸性的关系有助于判断函数的驻点是否为极大值点或极小值点：

- 若$f'(x)=0$，$f''(x)<0$，则$f$在$x$取得极大值。
- 若$f'(x)=0$，$f''(x)>0$，则$f$在$x$取得极小值。
- 若$f'(x)=0$，$f''(x)=0$，则该点可能是拐点，也可能是极大值点或极小值点，需要回到一阶导数的符号变化来判断。

机器学习里的凸优化，说的就是损失函数整体下凸：任意局部极小都是全局极小，优化会更“好做”。

### 观察 $\sin x$ 与它的导数

$(\sin x)'=\cos x$。把两条曲线画在一起，可以看出：正弦到达波峰或波谷时斜率为 0，对应余弦过零；正弦下降最快的位置，对应余弦取到最小值。

```python
import numpy as np
import matplotlib.pyplot as plt

# 在 [0, 6) 上每隔 0.1 取一个点，计算 sin(x) 以及它的导数 cos(x)
x = np.arange(0, 6, 0.1)
y = np.sin(x)
y1 = np.cos(x)

# 画在同一张图上，对照“函数值”和“斜率”
plt.plot(x, y, label="y = sin(x)")
plt.plot(x, y1, label="y' = cos(x)", linestyle="--")
plt.xlabel("x")
plt.ylabel("y")
plt.title("y = sin(x) and its derivative")
plt.legend()
plt.show()
```

![img_011](/imgs/math/img_011.png)

## 偏导与梯度

### 偏导数

如果函数$f$的自变量并非单个元素，而是多个元素，例如：

$$
f(x,y)=x^{2}+xy+y^{2}
$$

![img_007](/imgs/math/img_007.png)

可将其中一个自变量看作常数，此时$f$可看作关于另一个自变量的一元函数。例如把$x$固定为常数$a$，就得到关于$y$的函数：

$$
f(a,y)=a^{2}+ay+y^{2}
$$

它对$y$的导数是：

$$
\frac{d}{dy}f(a,y)=a+2y
$$

这种“只对一个自变量求导、其余自变量视为常数”的导数称为**偏导数**，一般记作：

$$
\frac{\partial f}{\partial y}(x,y)=x+2y
$$

同理：

$$
\frac{\partial f}{\partial x}(x,y)=2x+y
$$

更一般地，一个多元函数$f(x_{1},x_{2},\ldots,x_{n})$在点$(a_{1},a_{2},\ldots,a_{n})$处对$x_{i}$的偏导数定义为：

$$
\frac{\partial f}{\partial x_{i}}(a_{1},a_{2},\ldots,a_{n})=\lim_{\Delta x_{i}\rightarrow 0}{\frac{f(a_{1},\ldots,a_{i}+\Delta x_{i},\ldots,a_{n})-f(a_{1},\ldots,a_{i},\ldots,a_{n})}{\Delta x_{i}}}
$$

### 方向导数

偏导数可以看作是多元函数$f$沿某个坐标轴方向的变化率。

如果我们任意选取一个方向$l$，那么在某个点$(x_{0},y_{0})$处，二元函数$f(x,y)$沿着这个方向的变化率可以用极限定义为：

$$
\frac{\partial f}{\partial l}(x_{0},y_{0})=\lim_{\Delta l \rightarrow 0}{\frac{f(x_{0}+\Delta x,\, y_{0}+\Delta y)-f(x_{0}, y_{0})}{\Delta l}}
$$

这里，$\Delta l$就是沿方向$l$的微小改变量，$\Delta x$和$\Delta y$与$\Delta l$的关系为：

$$
\Delta x=\Delta l\cdot\cos\alpha,\qquad \Delta y=\Delta l\cdot\cos\beta
$$

![img_008](/imgs/math/img_008.png)

根据全微分公式，上式可以表示为：

$$
\frac{\partial f}{\partial l}(x_{0},y_{0})=f_{x}(x_{0},y_{0})\cos\alpha+f_{y}(x_{0},y_{0})\cos\beta
$$

其中$f_{x}(x_{0},y_{0})$、$f_{y}(x_{0},y_{0})$表示点$(x_{0},y_{0})$处$f$对$x$、$y$的偏导数；$\cos\alpha$、$\cos\beta$是方向$l$的方向余弦，即$l$方向的单位方向向量可以表示为$l_{0}=(\cos\alpha,\,\cos\beta)$。

若把梯度写成向量$\nabla f$，把方向写成单位向量$\boldsymbol{u}$，方向导数就是内积：

$$
\frac{\partial f}{\partial l}=\nabla f\cdot \boldsymbol{u}=\|\nabla f\|\,\cos\theta
$$

因此，当$\boldsymbol{u}$与梯度同向时方向导数最大，反向时最小。

这个“沿某个方向的变化率”，就被称为$f(x,y)$沿方向$l$的**方向导数**。

### 梯度

多元函数$f(x_{1},\ldots,x_{n})$关于每个变量$x_{i}$都有偏导数$\frac{\partial f}{\partial x_{i}}$，在点$a=(a_{1},a_{2},\ldots,a_{n})$处，这些偏导数定义出一个向量：

$$
\nabla f(a)=\left[\frac{\partial f}{\partial x_{1}}(a),\frac{\partial f}{\partial x_{2}}(a),\ldots,\frac{\partial f}{\partial x_{n}}(a)\right]
$$

这个向量称为$f$在点$a$的**梯度**，记作$\nabla f(a)$或者$\mathbf{grad}\, f(a)$。

例如：$f(x,y)=x^{2}+xy+y^{2}$在$(1,1)$处的梯度为$[3,3]$。因为

$$
\nabla f(x,y)=[2x+y,\, x+2y],\qquad \nabla f(1,1)=[3,3]
$$

![img_009](/imgs/math/img_009.png)

梯度向量表示的方向，就是函数在这一点处方向导数取最大值的方向。换句话说，梯度的方向就是函数值上升最快的方向；**负梯度方向**则是函数值下降最快的方向。机器学习中的梯度下降，走的就是负梯度。

```python
import numpy as np

# f(x, y) = x^2 + xy + y^2，偏导为 ∂f/∂x = 2x+y，∂f/∂y = x+2y
def f(x, y):
    return x**2 + x * y + y**2

# 在点 (1, 1) 处代入解析梯度，应得 [3, 3]
x, y = 1.0, 1.0
grad = np.array([2 * x + y, x + 2 * y])
print(grad)  # 解析梯度

# 只动 x 或只动 y，用定义分别近似两个偏导
h = 1e-6
gx = (f(x + h, y) - f(x, y)) / h
gy = (f(x, y + h) - f(x, y)) / h
print(np.array([gx, gy]))  # 数值偏导，应接近 [3, 3]

# [3. 3.]
# [3.000001 3.000001]
```

注意：`numpy.gradient`计算的是数组相邻元素的数值差分，和这里“多元函数的梯度向量”不是同一件事。

## 泰勒公式

在一点附近，光滑函数可以用多项式逼近。一阶只用函数值和导数，二阶再补上曲率：

$$
f(x)\approx f(a)+f'(a)(x-a)
$$

$$
f(x)\approx f(a)+f'(a)(x-a)+\frac{1}{2}f''(a)(x-a)^{2}
$$

例如 $f(x)=e^{x}$ 在 $a=0$ 处，$f(0)=f'(0)=f''(0)=1$。取 $x=0.1$：一阶是 $1.1$，二阶是 $1.105$，真实值 $e^{0.1}\approx 1.1052$。在 $a$ 附近，多留一阶就更准；离 $a$ 远了，截断误差会变大。

```python
import numpy as np

x = 0.1
first = 1 + x
second = 1 + x + x**2 / 2  # e^x 在 0 处的二阶泰勒多项式
print(f"{first:.4f} {second:.4f} {np.exp(x):.4f}")

# 1.1000 1.1050 1.1052
```

多元时也一样：梯度是一阶项的系数，黑塞矩阵是二阶项的系数。梯度下降沿负梯度走一步，用的是一阶近似，把损失在当前参数附近看成斜面。牛顿法再带上二阶项，用曲率决定步长。

## 拉格朗日乘子

带等式约束的极值，可以收进一个新函数。要在 $g(x,y)=0$ 下最小化 $f(x,y)$，构造

$$
\mathcal{L}(x,y,\lambda)=f(x,y)+\lambda\, g(x,y)
$$

对 $x$、$y$、$\lambda$ 求偏导并令其为 0。$\lambda$ 称为**拉格朗日乘子**。

例如在 $x+y=1$ 上最小化 $x^{2}+y^{2}$。约束写成 $g=x+y-1=0$，

$$
\mathcal{L}=x^{2}+y^{2}+\lambda(x+y-1)
$$

$$
\frac{\partial\mathcal{L}}{\partial x}=2x+\lambda=0,\qquad
\frac{\partial\mathcal{L}}{\partial y}=2y+\lambda=0,\qquad
x+y=1
$$

得到 $x=y=\frac{1}{2}$，$\lambda=-1$，最小值为 $\frac{1}{2}$。这是原点到直线 $x+y=1$ 的最短距离的平方。

支持向量机的硬间隔带的是不等式约束。等式用上面的乘子；不等式还要求乘子非负，并且约束没起作用时乘子为 0。这组条件叫做 KKT 条件。

## 神经网络中的常用函数

### Sigmoid

$$
\sigma(x)=\frac{1}{1+e^{-x}}
$$

值域是 $(0,1)$，$\sigma(0)=0.5$。逻辑回归用它把线性分数变成概率。

$$
\sigma'(x)=\sigma(x)\bigl(1-\sigma(x)\bigr)
$$

$x=0$ 时导数是 $0.25$；$x=2$ 时 $\sigma(2)\approx 0.8808$，导数约 $0.1050$。$|x|$ 很大时导数接近 0，多层网络里梯度会一层层变小。

### Tanh

$$
\tanh x=\frac{e^{x}-e^{-x}}{e^{x}+e^{-x}},\qquad (\tanh x)'=1-\tanh^{2}x
$$

值域是 $(-1,1)$，关于原点奇对称。$|x|$ 大时导数同样接近 0。

### ReLU

$$
\mathrm{ReLU}(x)=\max(0,x)
$$

$x>0$ 时导数为 1，$x<0$ 时导数为 0。正半轴不会把梯度乘上一个小于 1 的因子。$x=0$ 处不可导，实现里通常把这一点的导数取 0。

### Softmax

多个分数 $z_1,\ldots,z_K$ 要变成类别概率时：

$$
\mathrm{softmax}(\boldsymbol{z})_{k}=\frac{e^{z_{k}}}{\sum_{j=1}^{K}e^{z_{j}}}
$$

各项为正，加起来等于 1。$z=(1,2,3)$ 时结果约为 $(0.0900,0.2447,0.6652)$。

$e^{z}$ 在 $z$ 很大时会溢出。先减去 $\max_j z_j$ 再取指数，概率不变：

$$
\mathrm{softmax}(\boldsymbol{z})_{k}=\frac{e^{z_{k}-m}}{\sum_{j}e^{z_{j}-m}},\qquad m=\max_{j}z_{j}
$$

```python
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

for z in (0.0, 2.0):
    s = sigmoid(z)
    print(f"{z:.1f} {s:.4f} {s * (1 - s):.4f}")  # 函数值，以及 σ(1-σ)

z = np.array([1.0, 2.0, 3.0])
m = z.max()  # 先减最大值，避免 exp 溢出
e = np.exp(z - m)
p = e / e.sum()
print(" ".join(f"{v:.4f}" for v in p))

# 0.0 0.5000 0.2500
# 2.0 0.8808 0.1050
# 0.0900 0.2447 0.6652
```

## 反向传播与链式法则

网络是一层层复合。损失对前面参数的导数，是从后往前把每一层的局部导数乘起来。

看一个两层的例子。输入 $x$，标签 $y$，

$$
z_{1}=w_{1}x,\qquad a_{1}=\sigma(z_{1}),\qquad z_{2}=w_{2}a_{1},\qquad L=(z_{2}-y)^{2}
$$

从输出往回：

$$
\frac{\partial L}{\partial z_{2}}=2(z_{2}-y)
$$

$$
\frac{\partial L}{\partial w_{2}}=\frac{\partial L}{\partial z_{2}}\,a_{1},\qquad
\frac{\partial L}{\partial a_{1}}=\frac{\partial L}{\partial z_{2}}\,w_{2}
$$

$$
\frac{\partial L}{\partial z_{1}}=\frac{\partial L}{\partial a_{1}}\,\sigma'(z_{1})
=\frac{\partial L}{\partial a_{1}}\,a_{1}(1-a_{1})
$$

$$
\frac{\partial L}{\partial w_{1}}=\frac{\partial L}{\partial z_{1}}\,x
$$

取 $x=1$，$y=1$，$w_{1}=0$，$w_{2}=1$。则 $a_{1}=0.5$，$z_{2}=0.5$，$L=0.25$，并且

$$
\frac{\partial L}{\partial w_{2}}=-0.5,\qquad \frac{\partial L}{\partial w_{1}}=-0.25
$$

参数更新仍是 $w\leftarrow w-\alpha\frac{\partial L}{\partial w}$。层数再多也是同一件事：后一层传来的梯度，乘上本层对输入的局部导数，再传给前一层。

```python
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

x, y = 1.0, 1.0
w1, w2 = 0.0, 1.0
z1 = w1 * x
a1 = sigmoid(z1)
z2 = w2 * a1
loss = (z2 - y) ** 2
dL_dz2 = 2 * (z2 - y)
dL_dw2 = dL_dz2 * a1
dL_da1 = dL_dz2 * w2
dL_dz1 = dL_da1 * a1 * (1 - a1)  # 乘上 sigmoid 的局部导数
dL_dw1 = dL_dz1 * x
print(f"{a1:.4f} {z2:.4f} {loss:.4f}")
print(f"{dL_dw2:.4f} {dL_dw1:.4f}")

# 0.5000 0.5000 0.2500
# -0.5000 -0.2500
```

