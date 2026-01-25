# 5.4 多元线性回归的梯度下降法

## 核心目标

**整合所有前置知识，完整实现多特征线性回归的训练流程**，包括：
1. 特征缩放处理量纲差异
2. 向量化梯度下降加速运算
3. 监控与调参确保收敛

这是从"能跑"升级到"生产可用"的一步。

## 完整训练管道

### 第 1 步：数据预处理与特征缩放

**问题**：
- 如果不同特征的量纲不同（如面积 [50~500] vs 房间数 [1~10]）
- 梯度下降的学习率选择会很困难
- 收敛速度可能非常慢

**解决方案**：**标准化（Standardization）**

$$x'_j = \frac{x_j - \mu_j}{\sigma_j}$$

其中：
- $\mu_j = \frac{1}{m} \sum_{i=1}^{m} x^{(i)}_j$：第 $j$ 个特征的均值
- $\sigma_j = \sqrt{\frac{1}{m} \sum_{i=1}^{m} (x^{(i)}_j - \mu_j)^2}$：第 $j$ 个特征的标准差

**代码实现**：

```python
# 计算均值和标准差（**只在训练集上计算**）
X_mean = np.mean(X_train, axis=0)  # shape: (n,)
X_std = np.std(X_train, axis=0)    # shape: (n,)

# 缩放训练集和测试集
X_train_scaled = (X_train - X_mean) / X_std
X_test_scaled = (X_test - X_mean) / X_std  # 用训练集的均值和标差！

# 保存 mean 和 std，供后续预测使用
```

**关键提示**：
- ⚠️ 必须用**训练集**的 mean 和 std 来缩放测试集
- ⚠️ 否则训练集和测试集分布不一致，性能会虚高

### 第 2 步：初始化参数

```python
n = X_train_scaled.shape[1]  # 特征数
w = np.zeros((n,))           # 权重初始化为 0
b = 0.0                       # 偏置初始化为 0
```

也可以用小随机数初始化（神经网络中更重要，但线性回归用 0 也可以）：
```python
w = np.random.randn(n) * 0.01  # 小标准差
```

### 第 3 步：梯度下降训练（向量化）

```python
def train_multivariate_linear_regression(X, y, w, b, alpha, num_iterations):
    """
    多特征线性回归的向量化梯度下降
    
    Parameters:
    -----------
    X : (m, n) 数组，m 个样本，n 个特征（已缩放）
    y : (m,) 数组，目标值
    w : (n,) 数组，权重
    b : 标量，偏置
    alpha : 标量，学习率（关键超参数）
    num_iterations : 整数，迭代次数上限
    
    Returns:
    --------
    w, b : 训练后的参数
    loss_history : 损失函数历史
    """
    m, n = X.shape
    loss_history = []
    
    for iteration in range(num_iterations):
        # 1. 预测（向量化）
        y_pred = X @ w + b
        
        # 2. 计算损失函数
        loss = (1 / (2 * m)) * np.sum((y_pred - y) ** 2)
        loss_history.append(loss)
        
        # 3. 计算梯度（向量化）
        error = y_pred - y
        grad_w = (X.T @ error) / m
        grad_b = np.mean(error)
        
        # 4. 更新参数
        w = w - alpha * grad_w
        b = b - alpha * grad_b
        
        # 5. 每 100 迭代打印一次
        if iteration % 100 == 0:
            print(f"Iteration {iteration:4d}: Loss = {loss:.6f}")
    
    return w, b, loss_history
```

## 超参数调优：学习率 $\alpha$

### 学习率的影响

| 学习率 $\alpha$ | 表现 | 说明 |
|---|---|---|
| 太小（如 $10^{-6}$） | 收敛**极慢** | 需要数十万次迭代，浪费时间 |
| 合适（如 $10^{-3}$ ~ $10^{-1}$） | **正常收敛** | Loss 单调下降，最终稳定 |
| 太大（如 $1, 10$） | **发散** | Loss 跳跃，最后爆炸（NaN/Inf） |

### 学习率扫描（调参技巧）

```python
alphas = [1e-4, 1e-3, 1e-2, 1e-1, 1]
final_losses = []

for alpha in alphas:
    _, _, loss_hist = train_multivariate_linear_regression(
        X_train, y_train, w, b, alpha, num_iterations=1000
    )
    final_losses.append(loss_hist[-1])
    print(f"Alpha = {alpha:.2e}: Final Loss = {final_losses[-1]:.6f}")

# 选择最优的 alpha
best_alpha = alphas[np.argmin(final_losses)]
print(f"\nBest alpha: {best_alpha}")
```

### 可视化 Loss 曲线

```python
plt.figure(figsize=(10, 5))
for alpha in alphas:
    _, _, loss_hist = train_multivariate_linear_regression(...)
    plt.plot(loss_hist, label=f'alpha={alpha:.2e}')

plt.xlabel('Iteration')
plt.ylabel('Loss')
plt.title('Learning Rate Impact')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
```

**正常的曲线应该**：
- ✓ 单调下降（或几乎单调）
- ✓ 逐渐变平缓（收敛）
- ✓ 最后稳定在某个值

**异常信号**：
- ❌ 大幅震荡或上升 → 学习率太大
- ❌ 下降极慢 → 学习率太小
- ❌ 出现 NaN/Inf → 数值溢出

## 监控与诊断

### 1. 损失函数监控

```python
# 绘制 Loss 曲线
plt.plot(loss_history)
plt.xlabel('Iteration')
plt.ylabel('Loss')
plt.title('Training Loss')
plt.grid(True, alpha=0.3)
plt.show()
```

### 2. 权重变化趋势

```python
# 记录每个权重的演变
weights_history = []  # 每次迭代记录所有权重

# 可视化权重
plt.figure(figsize=(12, 4))
for j in range(n):
    weights_over_iter = [w_hist[j] for w_hist in weights_history]
    plt.plot(weights_over_iter, label=f'w_{j}')

plt.xlabel('Iteration')
plt.ylabel('Weight Value')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
```

**正常现象**：
- ✓ 权重逐渐稳定（不再大幅变化）
- ✓ 有些权重可能为负（表示反相关）

**异常信号**：
- ❌ 权重持续增长/减小 → 可能无法收敛
- ❌ 权重振荡 → 学习率太大

### 3. 验证集性能监控（早停）

```python
# 分离训练集和验证集
from sklearn.model_selection import train_test_split

X_train, X_val, y_train, y_val = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

best_val_loss = float('inf')
patience = 20  # 验证 loss 连续 20 个迭代不改进就停止
patience_counter = 0

for iteration in range(num_iterations):
    # 训练
    y_pred_train = X_train @ w + b
    grad_w = (X_train.T @ (y_pred_train - y_train)) / m_train
    grad_b = np.mean(y_pred_train - y_train)
    w = w - alpha * grad_w
    b = b - alpha * grad_b
    
    # 验证
    y_pred_val = X_val @ w + b
    val_loss = np.mean((y_pred_val - y_val) ** 2)
    
    # 早停逻辑
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        best_w, best_b = w.copy(), b  # 保存最优模型
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f"Early stopping at iteration {iteration}")
            w, b = best_w, best_b
            break
```

## 关键要点

✓ **特征缩放**是必要的，避免学习率选择困难  
✓ **用训练集的 mean/std 来缩放测试集**，否则性能虚高  
✓ **向量化梯度下降**比循环快 50~200 倍  
✓ **学习率是关键超参数**，需要扫描和可视化  
✓ **监控 Loss 曲线**判断是否正常收敛  
✓ **验证集早停**防止过拟合（如果数据充足）  
✓ 这套方法直接迁移到**逻辑回归和神经网络**  

## 代码实现

参见 [code.ipynb](code.ipynb)

---

## 总结：第 5 章的意义

| 章节 | 核心升级 |
|------|---------|
| 5.1 多类特征 | 从 1D 升级到 nD 的模型 |
| 5.2/5.3 向量化 | 从循环升级到矩阵运算（性能 50~200 倍） |
| 5.4 完整流程 | 从"能跑"升级到"生产可用"（特征缩放、监控、调参） |

下一章的逻辑回归和神经网络，本质是在这个**向量化矩阵框架**上的延伸，没有"新原理"，只是激活函数、损失函数不同。
