# 6.2 梯度下降收敛诊断（Convergence Check）

## 核心问题

**梯度下降在运行，但你不知道它是否正常工作**。可能的情况包括：

1. **正常收敛**：损失稳定下降，趋向最小值
2. **收敛缓慢**：损失在下降但速度很慢（可能是学习率太小）
3. **发散/爆炸**：损失上升、震荡、甚至变成 NaN 或 inf（学习率太大或有其他bug）

**没有诊断方法 = 黑箱训练 = 浪费时间**。

## 诊断方法 1：绘制 $J(\theta)$ vs 迭代次数曲线 ✓ 必做

### 最简单、最有效的方法

每次迭代都记录损失函数值 $J(\theta)$，然后**画一条曲线**。

```python
import matplotlib.pyplot as plt
import numpy as np

# 训练过程中
losses = []
for iteration in range(max_iterations):
    # Forward pass
    y_pred = X @ w + b
    
    # Compute loss
    J = np.mean((y_pred - y)**2)  # MSE
    losses.append(J)
    
    # Update parameters
    grad = X.T @ (y_pred - y) / m
    w = w - alpha * grad
    
# 绘制
plt.plot(losses)
plt.xlabel('Iteration')
plt.ylabel('Cost J(θ)')
plt.title('Training Progress')
plt.grid()
plt.show()
```

### 三种典型曲线模式

| 模式 | 图形特征 | 诊断结论 | 处理方案 |
|------|--------|--------|--------|
| **正常收敛** ✓ | 快速下降，逐渐变平，平滑曲线 | 学习率合适，没问题 | 继续训练或设定停止 |
| **收敛缓慢** | 平缓单调下降，坡度很小 | 学习率太小，或特征未缩放 | 增大 $\alpha$，或检查缩放 |
| **发散/震荡** ✗ | 曲线上升、强烈震荡、NaN/inf | 学习率太大，或梯度计算错误 | 减小 $\alpha$，或检查梯度推导 |

```
正常            缓慢              发散
J ^             J ^               J ^
  |╲          |╲                 |    ╱╲╱╲
  | ╲         |  ╲               |   ╱  ╲
  |  ╲        |   ╲              |  ╱____╲___
  |   ╲       |    ╲             | 
  └────────   └──────────        └────────
```

## 关键诊断细节

### 1. 梯度检查（Gradient Checking）—— 确保梯度计算正确

**背景**：最常见的bug是梯度推导或实现错误，导致梯度方向反向或量级错了。

**方法**：数值梯度 vs 解析梯度的对比

**数值梯度**（用定义计算，速度慢但100%正确）：
$$\frac{\partial J}{\partial \theta_j} \approx \frac{J(\theta_1, \ldots, \theta_j + \epsilon, \ldots) - J(\theta_1, \ldots, \theta_j - \epsilon, \ldots)}{2\epsilon}$$

**解析梯度**（推导公式后代码实现，快但容易错）：
$$\frac{\partial J}{\partial w} = \frac{1}{m} X^T (X w + b - y)$$

**对比过程**（Python）：
```python
def numerical_gradient(X, y, w, b, epsilon=1e-5):
    """数值梯度（重点是算法正确）"""
    grad_w = np.zeros_like(w)
    for j in range(len(w)):
        w_plus = w.copy()
        w_plus[j] += epsilon
        J_plus = mean_squared_error(X, y, w_plus, b)
        
        w_minus = w.copy()
        w_minus[j] -= epsilon
        J_minus = mean_squared_error(X, y, w_minus, b)
        
        grad_w[j] = (J_plus - J_minus) / (2 * epsilon)
    return grad_w

def analytical_gradient(X, y, w, b):
    """解析梯度（推导公式实现）"""
    m = X.shape[0]
    y_pred = X @ w + b
    grad_w = X.T @ (y_pred - y) / m
    return grad_w

# 对比
grad_num = numerical_gradient(X, y, w, b)
grad_ana = analytical_gradient(X, y, w, b)

# 相对误差
diff = np.linalg.norm(grad_num - grad_ana) / np.linalg.norm(grad_num + grad_ana)
assert diff < 1e-7, f"梯度检查失败：相对误差 {diff}"
```

**规则**：
- 相对误差 $< 10^{-7}$：✓ 梯度正确
- 相对误差 $10^{-5} \sim 10^{-7}$：⚠️ 可能有问题，检查代码
- 相对误差 $> 10^{-5}$：✗ 梯度明显错误

> **重要**：梯度检查只在debug时做（因为太慢），训练时不用。

### 2. NaN/Inf 的原因与排查

| 原因 | 症状 | 排查 |
|------|------|------|
| 特征未缩放 + 学习率过大 | 第几次迭代后 loss = nan | 先做特征缩放，再试 |
| 梯度计算错误，方向反向 | loss 快速上升然后 nan | 做梯度检查 |
| 学习率太大 | loss 直接爆炸或 nan | 试试 $\alpha = 0.0001$ |
| 数据有极端值（异常值） | loss 很快 nan | 检查输入数据的最大/最小值 |

### 3. 早停条件（可选，但实用）

如果你设定了迭代次数上限但想更早停止，可以检查损失变化：

```python
for iteration in range(max_iterations):
    # ... 训练代码 ...
    
    # 早停条件 1：损失几乎不下降
    if iteration > 0 and abs(losses[-1] - losses[-2]) < 1e-6:
        print(f"停止：损失不再下降（第 {iteration} 次迭代）")
        break
    
    # 早停条件 2：梯度足够小
    if np.linalg.norm(grad) < 1e-5:
        print(f"停止：梯度足够小（第 {iteration} 次迭代）")
        break
```

## 常见坑

### ❌ 坑1：看"变化"而不是"绝对值"

**错误**：
```python
if losses[-1] < losses[-2]:  # 还在下降，就继续
    continue
```

**问题**：loss 从 1000 降到 999 仍然是"下降"，但可能已经收敛了。

**正确**：
```python
# 要看绝对变化有多小
if abs(losses[-1] - losses[-2]) < 1e-6:
    break
```

### ❌ 坑2：不检查梯度方向

导致：梯度计算错了导致 loss 上升，还想着"再调学习率"。

**要加梯度检查**：
```python
grad_num = numerical_gradient(...)
grad_ana = analytical_gradient(...)
assert np.allclose(grad_num, grad_ana, rtol=1e-5), "梯度有bug"
```

### ❌ 坑3：只看最终 loss，不看演化过程

黑箱训练最大的陷阱。**必须**画图看曲线。

## 核心要点

✓ **诊断方法**：画 $J(\theta)$ vs 迭代次数曲线，识别三种模式  
✓ **梯度检查**：数值梯度 vs 解析梯度，相对误差 $< 10^{-7}$  
✓ **早停条件**：损失变化小于阈值（如 $10^{-6}$）  
✓ **NaN排查**：特征缩放、梯度检查、学习率调小  
✓ **可视化优先**：曲线图是"人工眼睛"，不能省

## 代码实现

参见 [code.ipynb](code.ipynb)
