---
title: 从导数到梯度：函数怎样描述变化
section: 微积分
order: 6
description: 从导数定义和常用求导法则出发，逐步理解偏导数、梯度与链式法则。
published: true
---

> 导数描述一个量怎样随另一个量变化；变量变多以后，偏导数和梯度把这种变化关系继续保留下来。

## 导数在描述局部变化

函数 $f(x)$ 在 $x$ 处的导数定义为：

$$
f'(x)
=
\lim_{\Delta x\to0}
\frac{f(x+\Delta x)-f(x)}{\Delta x}
$$

分子是输出变化量，分母是输入变化量。两者的比值表示平均斜率；当 $\Delta x$ 趋近于 $0$，平均斜率趋近这一点的瞬时斜率。

导数给出局部线性近似：

$$
f(x+\Delta x)
\approx
f(x)+f'(x)\Delta x
$$

例如 $f(x)=x^2$，则 $f'(x)=2x$。在 $x=3$ 处斜率是 $6$。输入从 $3$ 增加到 $3.01$，输出大约增加：

$$
6\times0.01=0.06
$$

真实变化是 $3.01^2-3^2=0.0601$。误差只有 $0.0001$，说明在足够小的邻域内，曲线确实可以用切线近似。

```python
def f(x):
    return x ** 2

x = 3.0
h = 1e-4
numerical = (f(x + h) - f(x)) / h
analytical = 2 * x

print(numerical)
print(analytical)
```

<div class="run-result">
<p>运行结果</p>
<pre><code>6.000100000012054
6.0</code></pre>
</div>

数值差分会受到 $h$ 大小和浮点误差影响，解析导数则是精确公式。训练神经网络使用自动微分计算解析梯度，不是给每个参数都做一次数值差分。

## 常用导数与求导法则

真正要求导的函数，很少刚好是 $x^2$ 这种单一形式。下面这些公式和法则，是为了把常见函数的变化率直接写出来，再把复杂式子拆开计算。常见基本函数的导数包括：

$$
\frac{d}{dx}c=0
$$

$$
\frac{d}{dx}x^n=nx^{n-1}
$$

$$
\frac{d}{dx}e^x=e^x,
\qquad
\frac{d}{dx}\ln x=\frac1x
$$

$$
\frac{d}{dx}\sin x=\cos x,
\qquad
\frac{d}{dx}\cos x=-\sin x
$$

复杂函数由几条规则组合求导。

和差法则：

$$
(f\pm g)'=f'\pm g'
$$

乘积法则：

$$
(fg)'=f'g+fg'
$$

商法则：

$$
\left(\frac{f}{g}\right)'
=
\frac{f'g-fg'}{g^2}
$$

链式法则：

$$
\frac{d}{dx}f(g(x))
=
f'(g(x))g'(x)
$$

例如：

$$
f(x)=\sin(x^2)
$$

外层是 $\sin u$，内层是 $u=x^2$，所以：

$$
f'(x)
=
\cos(x^2)\cdot2x
$$

### 一个组合函数的完整求导

取：

$$
f(x)=x^4+\sin(x^2)-\ln(x)e^x+7
$$

逐项求导：

$$
f'(x)
=
4x^3
+2x\cos(x^2)
-\frac{e^x}{x}
-\ln(x)e^x
$$

在 $x=3$ 处，可以同时用解析公式和数值差分检查：

```python
import numpy as np

def f(x):
    return x**4 + np.sin(x**2) - np.log(x) * np.exp(x) + 7

x = 3.0
h = 1e-6
numerical = (f(x + h) - f(x)) / h
analytical = (
    4 * x**3
    + 2 * x * np.cos(x**2)
    - np.exp(x) / x
    - np.log(x) * np.exp(x)
)

print(numerical)
print(analytical)
```

<div class="run-result">
<p>运行结果</p>
<pre><code>73.77185083612403
73.77182176598502</code></pre>
</div>

两者接近，说明推导和实现互相验证。

## 从一元导数到偏导数

训练时，损失通常同时依赖许多参数。这时要问的是：只改其中一个参数、其余先不动，损失会怎样变。偏导数就是在回答这个问题。多元函数同时依赖多个变量。例如：

$$
f(x,y)=x^2+xy+y^2
$$

对 $x$ 求偏导时，把 $y$ 当作常数：

$$
\frac{\partial f}{\partial x}
=
2x+y
$$

对 $y$ 求偏导时，把 $x$ 当作常数：

$$
\frac{\partial f}{\partial y}
=
x+2y
$$

在点 $(1,1)$：

$$
\frac{\partial f}{\partial x}=3,
\qquad
\frac{\partial f}{\partial y}=3
$$

```python
import numpy as np

def f(x, y):
    return x**2 + x*y + y**2

x, y = 1.0, 1.0
h = 1e-6
analytical = np.array([2*x + y, x + 2*y])
numerical = np.array([
    (f(x + h, y) - f(x, y)) / h,
    (f(x, y + h) - f(x, y)) / h,
])

print(analytical)
print(numerical)
```

<div class="run-result">
<p>运行结果</p>
<pre><code>[3. 3.]
[3.000001 3.000001]</code></pre>
</div>

## 梯度把所有偏导数收集起来

偏导数一次只看一个变量。要把所有参数各自的影响放在一起看，就需要梯度。把标量函数对所有自变量的偏导数组成列向量，得到梯度：

$$
\nabla f
=
\begin{bmatrix}
\frac{\partial f}{\partial x_1}\\
\frac{\partial f}{\partial x_2}\\
\vdots\\
\frac{\partial f}{\partial x_n}
\end{bmatrix}
$$

梯度中的每个位置都对应一个变量。若：

$$
\nabla f(1,1)
=
\begin{bmatrix}3\\3\end{bmatrix}
$$

就表示在 $(1,1)$ 附近，单独增大 $x$ 或单独增大 $y$，函数都大约以 $3$ 倍变化。梯度指向函数局部增大最快的方向，负梯度则指向减小最快的方向。

## 链式法则怎样连接多步计算

模型里的损失很少直接写成某个参数的函数，中间往往隔着好几步计算。链式法则用来回答：最前面的量变一点，最后的损失会怎样变。设：

$$
y=3x,
\qquad
L=y^2
$$

损失 $L$ 并不直接写成 $x$ 的函数，但可以沿中间变量 $y$ 求导：

$$
\frac{dL}{dx}
=
\frac{dL}{dy}
\frac{dy}{dx}
$$

代入：

$$
\frac{dL}{dx}
=(2y)\times3
=6y
=18x
$$

直接把 $L=9x^2$ 求导也得到 $18x$。

链式法则的意思是：一项变化先经过第一步，再经过第二步，总影响就是两步变化率相乘。后续专栏会把这条基础规则应用到更长的计算过程。

## 本文小结

- 导数描述局部变化率，也给出函数的局部线性近似。
- 偏导数一次只改变一个变量，梯度收集所有偏导数。
- 梯度指向上升最快方向，负梯度指向下降最快方向。
- 链式法则把多步计算中的局部变化率乘起来。
