# 4.4 学习率（Learning Rate）

## 学习率是什么

学习率 $\alpha$ 决定**每次更新的幅度**：

$$\theta_{\text{new}} = \theta_{\text{old}} - \alpha \nabla J(\theta)$$

- $\alpha = 0.01$：每次走很小的步
- $\alpha = 0.1$：每次走中等的步
- $\alpha = 1.0$：每次走大步
- $\alpha = 10.0$：每次走非常大的步（危险！）

**性能核心旋钮**：学习率决定了训练速度与稳定性的平衡。

## 典型现象

### 1. 学习率太大（$\alpha$ 过大）

```
Iteration   Loss        状态
──────────────────────────────
0           100.5       
10          500.2       ↑（反向！）
20          2500.8      ↑↑（爆炸！）
30          NaN         💥（数值溢出）
```

**为什么**：每次走的步太大，直接"跳过"最优点，在两边来回弹（振荡），最后飞出去。

**视觉化**：
```
Loss
  |     ✱（NaN）
  |    / \
  |   /   \  ← 在两边振荡
  |  /  •  \
  |_/______\__ w
   起点    最优点
   (每步都往外跳)
```

### 2. 学习率太小（$\alpha$ 过小）

```
Iteration   Loss        进度
──────────────────────────────
0           100.5       
100         95.3        下降很慢
500         50.2        还在下降
1000        25.8        太慢了
5000        2.5         才接近最优
```

**为什么**：每次走的步太小，接近最优点要花很多步，效率低下。

**视觉化**：
```
Loss
  |
  |_____▪▪▪▪▪▪▪▪▪▪▪__ 
      每步都是芝麻粒大小
```

### 3. 学习率合理（$\alpha$ 刚好）

```
Iteration   Loss        状态
──────────────────────────────
0           100.5       
50          20.3        稳定下降
100         5.2         
150         1.8         平滑
200         1.05        逐渐变平
250         1.001       收敛
```

**为什么**：步长既不太大也不太小，平稳下降，后期逐渐变平（因为梯度变小）。

**视觉化**：
```
Loss
  |     
  |  \
  |   \      ← 平滑的下山轨迹
  |    \
  |_____\_____ w
```

## 实战策略（可直接执行）

### 策略 1：先粗后细

**第一步：找数量级**
```python
# 尝试几个候选值
learning_rates = [0.001, 0.01, 0.1, 1.0]

for alpha in learning_rates:
    loss_history = train_model(X, y, alpha=alpha, max_iter=100)
    plot(loss_history, label=f"α={alpha}")
```

观察：哪个不爆炸、哪个下降最快？

**第二步：在最好的附近微调**

如果 $\alpha=0.1$ 效果最好，就试 $[0.05, 0.1, 0.15, 0.2]$。

### 策略 2：特征缩放（**必做！** 特别是线性回归）

#### 问题：特征量纲不同

比如房价模型：
- 特征 1：面积 $\in [10, 500]$，数量级 $\sim 10^2$
- 特征 2：房龄 $\in [1, 100]$，数量级 $\sim 10^1$

**后果**：
```
损失曲面不是圆形的碗，而是"狭长峡谷"
  b
  |
  | ──●──   ← 很窄（房龄方向敏感，步太大就飞出）
  |
  +────────── w（面积方向平缓，需要大步才能动）
```

走一步就撞两边墙，学习率无法同时满足两个方向。

#### 解决：标准化（Standardization）

$$x'_j = \frac{x_j - \mu_j}{\sigma_j}$$

其中 $\mu_j$ 是第 $j$ 个特征的均值，$\sigma_j$ 是标准差。

**效果**：
```python
# 缩放前：feature1 ∈ [10, 500], feature2 ∈ [1, 100]
# 缩放后：所有特征 ∈ [-3, 3]（大约）

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)  # 均值 0，标准差 1
```

**结果**：损失曲面从"峡谷"变成圆形碗，同一个 $\alpha$ 能在所有方向都工作。

### 策略 3：学习率衰减（Learning Rate Decay）

前期走快，后期走稳。常见方式：

| 方式 | 公式 | 特点 |
|------|------|------|
| **Step Decay** | $\alpha_t = \alpha_0 \cdot \gamma^{\lfloor t/T \rfloor}$ | 每 T 步乘以 $\gamma$ |
| **Exponential** | $\alpha_t = \alpha_0 \cdot e^{-\lambda t}$ | 指数衰减 |
| **Cosine Annealing** | $\alpha_t = \frac{\alpha_0}{2}(1 + \cos(\pi t/T))$ | 平滑从大到小 |

**实现例子（Step Decay）**：
```python
initial_lr = 0.1
gamma = 0.9
decay_steps = 100

for iter in range(max_iter):
    # 每 100 步衰减到 90%
    alpha = initial_lr * (gamma ** (iter // decay_steps))
    
    # 训练...
    y_pred = X @ w + b
    loss = mse(y_pred, y)
    grad = X.T @ (y_pred - y) / m
    w = w - alpha * grad
```

### 策略 4：异常兜底（数值保护）

```python
for iter in range(max_iter):
    y_pred = X @ w + b
    loss = mse(y_pred, y)
    
    # 检测数值异常
    if np.isnan(loss) or np.isinf(loss):
        print(f"Divergence detected at iter {iter}!")
        alpha = alpha * 0.1  # 降低学习率
        w = w_backup  # 回到上一步
        continue
    
    # 梯度计算...
    grad = X.T @ (y_pred - y) / m
    w = w - alpha * grad
    w_backup = w.copy()
```

## 调参决策树

```
Loss 曲线分析：
  |
  ├─ 上下振荡甚至爆炸
  |   └─→ α 太大，减小 10 倍，重新试
  |
  ├─ 平稳下降但很慢
  |   └─→ α 太小，增大 2-3 倍
  |
  └─ 平稳快速下降，后期变平
      └─→ α 合理！考虑微调或启用衰减
```

## 核心要点

✓ 学习率 = 每次更新的步长  
✓ 太大 → 振荡爆炸，太小 → 收敛太慢  
✓ **特征缩放是必做项**（否则无法找到通用的 $\alpha$）  
✓ 先粗搜（0.001 ~ 1.0）再细调（微调倍数）  
✓ 学习率衰减：前期快，后期稳  
✓ 监控 loss 曲线，异常立即降低 $\alpha$  

## 代码实现

参见 [code.ipynb](code.ipynb)
