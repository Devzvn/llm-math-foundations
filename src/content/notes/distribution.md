---
title: 概率、期望与常见分布
section: 概率
order: 7
description: 从事件、条件概率和随机变量出发，理解期望、方差以及伯努利分布和正态分布。
published: false
---

> 概率用数字描述不确定性。先理解事件、随机变量和分布，才能看懂数据的平均水平与波动大小。

## 事件与概率

一次随机试验所有可能结果组成样本空间 $\Omega$。例如掷一次骰子：

$$
\Omega=\{1,2,3,4,5,6\}
$$

“掷出偶数”是事件 $A=\{2,4,6\}$。概率满足：

$$
0\le P(A)\le1,\qquad P(\Omega)=1
$$

事件不发生叫补集：

$$
P(\overline A)=1-P(A)
$$

“$A$ 或 $B$ 发生”是并集，“$A$ 和 $B$ 同时发生”是交集：

$$
P(A\cup B)
=P(A)+P(B)-P(A\cap B)
$$

交集被前两项各算一次，所以要减回一次。若两事件互斥，$P(A\cap B)=0$。

## 条件概率：已知信息改变概率

已知 $B$ 发生后，$A$ 的条件概率：

$$
P(A\mid B)
=\frac{P(A\cap B)}{P(B)}
$$

它把观察范围从整个样本空间缩小到 $B$，再看其中有多少结果也属于 $A$。

袋中有 6 个红球、4 个蓝球，不放回抽两个。设 $A$ 表示第一个是红球，$B$ 表示第二个是红球。则：

$$
P(A)=\frac6{10},\qquad
P(B\mid A)=\frac59
$$

两球都红的联合概率：

$$
P(A\cap B)
=P(A)P(B\mid A)
=\frac6{10}\times\frac59
=\frac13
$$

若知道 $B$ 是否发生不改变 $A$ 的概率，称二者独立：

$$
P(A\mid B)=P(A)
$$

此时：

$$
P(A\cap B)=P(A)P(B)
$$

互斥表示不能同时发生，独立表示一件事不提供另一件事的信息。概率都大于 $0$ 的互斥事件一定不独立。

## 随机变量与分布

随机变量把试验结果映射为数值。掷硬币时可规定正面为 $1$、反面为 $0$，随机变量 $X$ 就可能取 $\{0,1\}$。

离散随机变量用概率质量函数描述：

$$
P(X=x)
$$

连续随机变量用概率密度函数 $f(x)$ 描述。密度值本身不是概率，区间概率是面积：

$$
P(a\le X\le b)
=\int_a^b f(x)\,dx
$$

所有可能取值及对应的概率或密度合起来，才是概率分布。

## 期望：长期平均位置

离散随机变量的期望：

$$
E[X]=\sum_x xP(X=x)
$$

它是按概率加权的平均，不要求一定是某个可能取值。公平六面骰的期望：

$$
E[X]
=\frac{1+2+3+4+5+6}{6}
=3.5
$$

虽然永远掷不出 $3.5$，但大量试验的平均值会靠近它。

期望具有线性性质，不要求变量独立：

$$
E[aX+b]=aE[X]+b
$$

$$
E[X+Y]=E[X]+E[Y]
$$

## 方差、协方差与相关系数

方差衡量变量相对均值的分散程度：

$$
\operatorname{Var}(X)
=E[(X-E[X])^2]
$$

也可展开为：

$$
\operatorname{Var}(X)
=E[X^2]-E[X]^2
$$

标准差是方差的平方根，与原变量量纲相同。线性变换后：

$$
\operatorname{Var}(aX+b)
=a^2\operatorname{Var}(X)
$$

协方差衡量两个变量是否一起偏离各自均值：

$$
\operatorname{Cov}(X,Y)
=E[(X-E[X])(Y-E[Y])]
$$

把协方差除以两个标准差，得到无量纲的相关系数：

$$
\rho(X,Y)
=\frac{\operatorname{Cov}(X,Y)}
{\sqrt{\operatorname{Var}(X)}
\sqrt{\operatorname{Var}(Y)}}
$$

它位于 $[-1,1]$，描述线性同向或反向关系。相关系数为 $0$ 不一定代表独立。

多个特征组成向量时，协方差矩阵：

$$
\Sigma_{ij}
=\operatorname{Cov}(X_i,X_j)
$$

对角线是各特征的方差，非对角线是不同特征之间的协方差。

```python
import numpy as np

x = np.array([1.0, 2.0, 3.0])
y = np.array([2.0, 3.0, 5.0])

print(np.round(np.cov(x, y, ddof=1), 4))
print(round(np.corrcoef(x, y)[0, 1], 4))
```

<div class="run-result">
<p>运行结果</p>
<pre><code>[[1.     1.5   ]
 [1.5    2.3333]]
0.982</code></pre>
</div>

## 大数定律：为什么样本平均有意义

当样本独立同分布且期望存在时：

$$
\overline X_n
=\frac1n\sum_{i=1}^{n}X_i
\longrightarrow E[X]
$$

这就是大数定律。训练时用一个批次的平均损失估计总体期望损失，依据正是样本平均会靠近期望。但若样本不代表目标分布，平均值再稳定也会稳定在错误的位置。

```python
import numpy as np

rng = np.random.default_rng(0)
flips = rng.integers(0, 2, size=10000)

print(flips[:10].mean())
print(flips.mean())
```

<div class="run-result">
<p>运行结果</p>
<pre><code>0.4
0.503</code></pre>
</div>

前 10 次波动明显，10000 次的正面比例已靠近理论期望 $0.5$。

## 伯努利分布与二项分布

一次试验只有成功与失败，成功记为 $1$，概率为 $p$：

$$
P(X=1)=p,\qquad P(X=0)=1-p
$$

它的期望和方差：

$$
E[X]=p,\qquad
\operatorname{Var}(X)=p(1-p)
$$

$n$ 次独立伯努利试验中，成功次数 $K$ 服从二项分布：

$$
P(K=k)
=\binom nkp^k(1-p)^{n-k}
$$

## 正态分布

正态分布由均值 $\mu$ 与方差 $\sigma^2$ 决定：

$$
X\sim N(\mu,\sigma^2)
$$

概率密度：

$$
f(x)
=\frac1{\sigma\sqrt{2\pi}}
\exp\left(
-\frac{(x-\mu)^2}{2\sigma^2}
\right)
$$

$\mu$ 决定中心，$\sigma$ 决定宽窄。$N(0,1)$ 叫标准正态分布。若 $Z\sim N(0,1)$，则：

$$
X=\mu+\sigma Z
\sim N(\mu,\sigma^2)
$$

神经网络常从正态分布抽取初始权重，再按输入维数缩放，使各层输出方差不过快放大或缩小。

```python
import numpy as np

rng = np.random.default_rng(42)
bernoulli = rng.binomial(1, 0.3, size=8)
categories = rng.choice(3, size=8, p=[0.2, 0.5, 0.3])
normal = rng.normal(2.0, 0.5, size=5)

print(bernoulli)
print(categories)
print(np.round(normal, 4))
```

<div class="run-result">
<p>运行结果</p>
<pre><code>[1 0 1 0 0 1 1 1]
[0 1 1 2 1 2 1 1]
[2.1844 1.5206 2.4392 1.975  1.9076]</code></pre>
</div>

## 本文小结

- 条件概率描述已知信息后概率如何变化；独立与互斥含义不同。
- 期望描述平均位置，方差描述分散程度，协方差描述共同变化。
- 大数定律解释了为什么能用样本平均估计期望。
- 伯努利分布描述二元结果，正态分布描述常见的连续变量。
