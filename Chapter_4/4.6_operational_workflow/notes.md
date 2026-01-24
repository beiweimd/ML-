# 4.6 运行梯度下降（Operational Workflow）

## 总体流程

把梯度下降当作一个**可交付的训练流水线**来跑，而不是随便试试。

```
┌──────────────────────────────────────────────────────┐
│                    1. 数据准备                         │
│  ├─ 加载数据                                           │
│  ├─ 拆分 train/val                                    │
│  ├─ 处理缺失值/异常值                                 │
│  └─ 特征缩放（标准化）                                │
└────────────────┬─────────────────────────────────────┘
                 │
┌────────────────▼─────────────────────────────────────┐
│                  2. 模型初始化                         │
│  ├─ 初始化参数 w, b                                  │
│  ├─ 设置学习率 α                                     │
│  └─ 设置训练配置（max_iter, batch_size 等）          │
└────────────────┬─────────────────────────────────────┘
                 │
┌────────────────▼─────────────────────────────────────┐
│               3. 训练主循环（核心）                     │
│  For each iteration:                                 │
│  ├─ 前向传播：y_pred = X @ w + b                    │
│  ├─ 计算损失：J = MSE(y_pred, y_true)               │
│  ├─ 计算梯度：grad_w, grad_b                        │
│  ├─ 参数更新：w, b ← w, b - α * grad              │
│  ├─ 监控日志：loss, grad_norm                       │
│  └─ 检查停止条件                                     │
└────────────────┬─────────────────────────────────────┘
                 │
┌────────────────▼─────────────────────────────────────┐
│              4. 验收与调参                             │
│  ├─ 绘制 loss 曲线（必做）                           │
│  ├─ 检验：是否单调下降                                │
│  ├─ 检验：是否震荡                                    │
│  ├─ 学习率微调                                        │
│  └─ 考虑：衰减、早停、mini-batch                    │
└────────────────┬─────────────────────────────────────┘
                 │
┌────────────────▼─────────────────────────────────────┐
│              5. 最终模型评估                           │
│  ├─ 在测试集上评估                                    │
│  └─ 保存模型                                          │
└──────────────────────────────────────────────────────┘
```

---

## 1. 数据准备（Data Preparation）

### 1.1 加载与拆分

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 加载数据
X, y = load_data()

# 拆分 train/val（比例通常 7:3 或 8:2）
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Train size: {X_train.shape[0]}, Val size: {X_val.shape[0]}")
```

### 1.2 缺失值与异常值处理

```python
# 检查缺失值
print(f"Missing values: {X.isnull().sum().sum()}")

# 简单处理：删除或填充
X = X.dropna()  # 删除
# 或
X = X.fillna(X.mean())  # 均值填充

# 异常值检测（简单方法）
Q1, Q3 = X.quantile([0.25, 0.75])
IQR = Q3 - Q1
mask = (X > Q1 - 1.5*IQR) & (X < Q3 + 1.5*IQR)
X = X[mask]
```

### 1.3 特征缩放（**必做！**）

```python
scaler = StandardScaler()

# 在 train 上拟合，然后转换 train/val
scaler.fit(X_train)
X_train_scaled = scaler.transform(X_train)
X_val_scaled = scaler.transform(X_val)

# 特征缩放后应该接近标准正态分布
print(f"X_train mean: {X_train_scaled.mean(axis=0)}")  # ≈ 0
print(f"X_train std: {X_train_scaled.std(axis=0)}")    # ≈ 1
```

---

## 2. 模型初始化（Initialization）

```python
import numpy as np

# 数据维度
m, n = X_train_scaled.shape

# 初始化参数（几种方法）
# 方法 1：零初始化（对线性回归足够好）
w = np.zeros(n)
b = 0

# 方法 2：小随机初始化（有时更稳）
w = np.random.randn(n) * 0.01
b = 0

# 方法 3：正态分布
w = np.random.normal(0, 0.01, n)
b = np.random.normal(0, 0.01)

# 配置训练参数
alpha = 0.01  # 学习率（先粗搜，再微调）
max_iterations = 1000
tolerance = 1e-6  # 停止条件阈值

print(f"Initial: w shape={w.shape}, b={b}")
```

---

## 3. 训练主循环（Training Loop）

### 3.1 核心循环结构

```python
loss_history = []
grad_history = []

for iteration in range(max_iterations):
    # ===== 前向传播 =====
    y_pred = X_train_scaled @ w + b
    
    # ===== 损失计算 =====
    m_train = X_train_scaled.shape[0]
    J = (1 / (2 * m_train)) * np.sum((y_pred - y_train) ** 2)
    
    # ===== 梯度计算 =====
    grad_w = (1 / m_train) * X_train_scaled.T @ (y_pred - y_train)
    grad_b = (1 / m_train) * np.sum(y_pred - y_train)
    
    # ===== 参数更新 =====
    w = w - alpha * grad_w
    b = b - alpha * grad_b
    
    # ===== 记录与监控 =====
    loss_history.append(J)
    grad_norm = np.linalg.norm(grad_w)
    grad_history.append(grad_norm)
    
    # 每 100 次打印进度
    if iteration % 100 == 0:
        print(f"Iter {iteration:4d}: loss={J:.6f}, |grad|={grad_norm:.6f}")
    
    # ===== 停止条件 =====
    if grad_norm < tolerance:
        print(f"Converged at iteration {iteration}")
        break
```

### 3.2 监控指标说明

| 指标 | 计算方法 | 说明 |
|------|--------|------|
| **loss** | $\frac{1}{2m}\sum(\hat{y}-y)^2$ | 越小越好，应单调下降 |
| **|grad|** | $\sqrt{\sum_j (\frac{\partial J}{\partial w_j})^2}$ | 接近 0 表示接近最优 |
| **参数范数** | $\|w\|_2$ | 可选，监控参数是否爆炸 |

---

## 4. 验收与调参（Validation & Tuning）

### 4.1 loss 曲线分析

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(14, 4))

# 子图 1：Loss 曲线
axes[0].plot(loss_history)
axes[0].set_xlabel("Iteration")
axes[0].set_ylabel("Loss")
axes[0].set_title("Training Loss vs Iteration")
axes[0].grid(True, alpha=0.3)

# 子图 2：梯度范数
axes[1].plot(grad_history)
axes[1].set_xlabel("Iteration")
axes[1].set_ylabel("|Gradient|")
axes[1].set_title("Gradient Norm vs Iteration")
axes[1].set_yscale("log")  # 对数尺度，看下降趋势
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
```

**观察点**：
- ✅ Loss 单调下降 → 学习率合理
- ⚠️ Loss 振荡 → 学习率太大，降低 50%
- ⚠️ Loss 下降缓慢 → 学习率太小，增大 2-3 倍
- ❌ Loss 上升 → 梯度可能有错，检查推导

### 4.2 验证集评估

```python
# 在验证集上评估
y_pred_val = X_val_scaled @ w + b
loss_val = (1 / (2 * len(y_val))) * np.sum((y_pred_val - y_val) ** 2)

print(f"Train loss: {loss_history[-1]:.6f}")
print(f"Val loss: {loss_val:.6f}")

# 如果 val loss >> train loss，可能过拟合
if loss_val > loss_history[-1] * 1.5:
    print("Warning: Possible overfitting!")
```

### 4.3 学习率微调

如果 loss 曲线不理想：

```python
# 方案 1：学习率搜索
candidate_alphas = [0.001, 0.005, 0.01, 0.05, 0.1]
best_alpha = None
best_loss = float('inf')

for alpha_candidate in candidate_alphas:
    w_temp = w.copy()
    for _ in range(100):
        y_pred = X_train_scaled @ w_temp + b
        grad_w = (1/m) * X_train_scaled.T @ (y_pred - y_train)
        w_temp = w_temp - alpha_candidate * grad_w
    
    final_loss = (1/(2*m)) * np.sum((y_pred - y_train)**2)
    if final_loss < best_loss:
        best_loss = final_loss
        best_alpha = alpha_candidate

print(f"Best alpha: {best_alpha}")
```

### 4.4 高级优化（可选）

#### 学习率衰减

```python
# Step decay
initial_alpha = 0.1
decay_factor = 0.9
decay_steps = 200

for iteration in range(max_iterations):
    # 每 200 步衰减到 90%
    alpha = initial_alpha * (decay_factor ** (iteration // decay_steps))
    
    y_pred = X_train_scaled @ w + b
    grad_w = (1/m) * X_train_scaled.T @ (y_pred - y_train)
    w = w - alpha * grad_w
```

#### Mini-batch 梯度下降

```python
batch_size = 32

for epoch in range(num_epochs):
    for batch_start in range(0, m, batch_size):
        batch_end = min(batch_start + batch_size, m)
        X_batch = X_train_scaled[batch_start:batch_end]
        y_batch = y_train[batch_start:batch_end]
        
        y_pred = X_batch @ w + b
        grad_w = (1 / len(y_batch)) * X_batch.T @ (y_pred - y_batch)
        w = w - alpha * grad_w
```

#### 早停（Early Stopping）

```python
patience = 20
best_val_loss = float('inf')
patience_counter = 0

for iteration in range(max_iterations):
    # 训练...
    y_pred = X_train_scaled @ w + b
    grad_w = (1/m) * X_train_scaled.T @ (y_pred - y_train)
    w = w - alpha * grad_w
    
    # 验证
    y_pred_val = X_val_scaled @ w + b
    val_loss = (1/(2*len(y_val))) * np.sum((y_pred_val - y_val)**2)
    
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        w_best = w.copy()  # 保存最好的权重
    else:
        patience_counter += 1
    
    if patience_counter >= patience:
        print(f"Early stopping at iteration {iteration}")
        w = w_best
        break
```

---

## 5. 常见故障清单（排障优先级）

### 问题 1：Loss 不降

| 原因 | 诊断方法 | 解决方案 |
|------|--------|--------|
| 学习率太小 | 梯度大但 loss 降慢 | 增大 $\alpha$（2-3 倍） |
| 特征未缩放 | X 的列范围差异大 | 标准化特征 |
| 梯度写错 | Loss 上升而非下降 | 检查 $\nabla J$ 推导 |
| 数据问题 | 存在 NaN/Inf | 清洗数据，处理异常值 |

**排查代码**：
```python
# 检查梯度是否合理
y_pred = X_train_scaled @ w + b
grad_w = (1/m) * X_train_scaled.T @ (y_pred - y_train)

if np.isnan(grad_w).any() or np.isinf(grad_w).any():
    print("ERROR: Gradient contains NaN/Inf!")
else:
    print(f"Gradient norm: {np.linalg.norm(grad_w):.6f}")  # 应该是正数
```

### 问题 2：Loss 震荡

| 原因 | 诊断方法 | 解决方案 |
|------|--------|--------|
| 学习率太大 | Loss 在两个值间振荡 | 降低 $\alpha$（减半） |
| 特征量纲差异大 | 不同特征导数差异大 | **必做：标准化特征** |
| 数据噪声大 | 本身就不平稳 | 检查数据质量 |

### 问题 3：NaN 或 Inf

| 原因 | 诊断方法 | 解决方案 |
|------|--------|--------|
| 学习率过大 | 参数值飞升 | 降低 $\alpha$ 到 1/10 |
| 数据数值范围大 | 特征值很大 | 缩放特征，或除以 max |
| 梯度爆炸 | 梯度值很大 | 加梯度剪裁（clip） |

**防护代码**：
```python
# 梯度剪裁
grad_norm = np.linalg.norm(grad_w)
if grad_norm > 10:  # 阈值
    grad_w = grad_w / grad_norm * 10  # 缩放到 10

# 数值检查
if np.isnan(loss) or np.isinf(loss):
    alpha = alpha * 0.1
    print(f"Divergence! Reducing alpha to {alpha}")
```

---

## 核心要点

✓ **数据准备**：拆分、清洗、**缩放**（必做）  
✓ **初始化**：零初始化或小随机都可以  
✓ **循环**：pred → loss → grad → update  
✓ **监控**：每 N 次打印 loss，画曲线看趋势  
✓ **调参**：先缩放 → 再调 $\alpha$ → 再谈花活  
✓ **早停**：验证集 loss 不降就停  
✓ **故障排查**：loss 不降 → 学习率/缩放，loss 震荡 → 学习率，NaN → 保护  

## 代码实现

参见 [code.ipynb](code.ipynb)
