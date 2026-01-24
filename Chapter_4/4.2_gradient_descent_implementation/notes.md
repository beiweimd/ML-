# 4.2 实现梯度下降（Implementation）

## 核心目标

最小化损失函数 $J(\theta)$，通过**迭代更新参数** $\theta$。

## 标准更新式

$$\theta \leftarrow \theta - \alpha \nabla_\theta J(\theta)$$

**符号解释**

| 符号 | 含义 |
|------|------|
| $\theta$ | 参数（权重 w 和偏置 b） |
| $\alpha$ | 学习率（步长），控制每次更新的大小 |
| $\nabla_\theta J(\theta)$ | 梯度，指向"最陡上升"的方向 |
| $-\nabla_\theta J(\theta)$ | 负梯度，指向"最陡下降"的方向 |

## 工程实现要点（落地细节）

### 1. 向量化优先

**错误做法**（低效）
```python
for i in range(m):
    y_pred[i] = X[i] @ w + b
    grad_w[i] = X[i] * (y_pred[i] - y[i])
```

**正确做法**（矩阵运算，快 100+ 倍）
```python
y_pred = X @ w + b
grad_w = X.T @ (y_pred - y) / m
```

**为什么**：
- CPU/GPU 对矩阵运算优化充分
- 代码更简洁，bug 更少
- 吞吐稳定，易于监控

### 2. 梯度计算（别凭感觉）

**必须的流程**：
1. **明确写下损失函数** $J(\theta)$
2. **求偏导** $\frac{\partial J}{\partial \theta}$
3. **写更新式** $\theta \leftarrow \theta - \alpha \nabla J$

> 常见翻车：凭"这样好像对"直接写更新式，结果梯度反向或量级错了，最后 loss 不降还发散。

### 3. 停止条件（至少要有一个）

| 条件 | 说明 |
|------|------|
| **迭代次数上限** | `max_iterations = 1000` |
| **损失变化小** | $\|J_t - J_{t-1}\| < \epsilon$（如 $10^{-6}$） |
| **梯度足够小** | $\|\nabla J\| < \epsilon$（如 $10^{-5}$） |
| **早停（带验证集）** | validation loss 不再下降 |

### 4. 监控指标（黑箱训练等于自杀）

**最小化监控**：
- 每 N 次迭代打印 `loss` 和 `梯度范数`

**推荐监控**：
```python
if iter % 100 == 0:
    print(f"Iter {iter}: loss={J:.6f}, |grad|={np.linalg.norm(grad):.6f}")
```

**可视化（必做）**：
- 绘制 loss 曲线：看是否单调下降、是否震荡
- 若无曲线，就像在黑箱里踩油门

## 极简伪代码

```
initialize θ (e.g., θ = 0 or small random)

for iteration in range(max_iterations):
    # Forward pass
    y_pred = f(X, θ)
    
    # Loss calculation
    J = loss_function(y_pred, y_true)
    
    # Gradient calculation
    g = compute_gradient(X, y_pred, y_true)
    
    # Parameter update
    θ = θ - α * g
    
    # Check stopping criteria
    if J < threshold or |g| < epsilon:
        break
    
    # Log progress (every N iterations)
    if iteration % log_freq == 0:
        print(J, |g|)
```

## 核心要点

✓ 参数更新：$\theta \leftarrow \theta - \alpha \nabla J$  
✓ 向量化计算，避免 for 循环  
✓ 梯度必须先推导，再编码（别猜）  
✓ 至少设一个停止条件（否则无限循环）  
✓ 监控 loss 曲线是唯一的"人工眼睛"  
✓ 每 N 次打印进度，异常立即发现  

## 代码实现

参见 [code.ipynb](code.ipynb)
