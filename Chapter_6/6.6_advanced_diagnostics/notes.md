# 6.6 高级诊断与完整工程流程（Advanced Diagnostics & Workflow）

## 概述

前五个小节分别讲了"单个问题"：特征缩放、收敛检查、学习率、特征工程、多项式。本节把它们**连在一起**，形成**一套完整的、可诊断的梯度下降工程流程**。

**核心口号**：让梯度下降从"黑箱"变成"可观测、可调、可诊断"。

## 完整工作流

```
┌────────────────────────────────────────────────────────────┐
│ 1. 数据加载与初步探索                                       │
│    ├─ 检查数据形状、类型、缺失值                           │
│    ├─ 可视化特征与目标的关系                               │
│    └─ 识别异常值                                         │
├────────────────────────────────────────────────────────────┤
│ 2. 特征工程与关键特征选择                                   │
│    ├─ 初步显微（哪些特征对 y 有影响）                     │
│    ├─ 构造潜在特征（交互项、变换等）                     │
│    └─ 保留最重要的 3-10 个特征                            │
├────────────────────────────────────────────────────────────┤
│ 3. 数据拆分与缩放（关键！）                                │
│    ├─ 分割：train (60%)、val (20%)、test (20%)            │
│    ├─ 缩放：StandardScaler 在训练集上 fit，然后 transform  │
│    └─ 验证：检查 train/val/test 的分布                   │
├────────────────────────────────────────────────────────────┤
│ 4. 初建模型与超参数搜索                                     │
│    ├─ 选择模型复杂度（线性 vs 多项式）                     │
│    ├─ 学习率对数扫描（$10^{-4}$ 到 $10^{0}$)              │
│    ├─ 迭代次数设定（1000-5000）                          │
│    └─ 梯度检查（确保梯度正确）                           │
├────────────────────────────────────────────────────────────┤
│ 5. 训练与监控                                             │
│    ├─ 每 N 次迭代记录 train loss、val loss、梯度范数      │
│    ├─ 实时绘制曲线                                       │
│    ├─ 异常立即停止（NaN、大幅上升等）                    │
│    └─ 早停：val loss 不降，提前结束                      │
├────────────────────────────────────────────────────────────┤
│ 6. 诊断与调整（如果出问题）                                │
│    ├─ 曲线分析                                          │
│    │  ├─ 缓慢 → 学习率太小，或特征未缩放                 │
│    │  ├─ 发散 → 学习率太大                             │
│    │  └─ 震荡 → 学习率太大或梯度有问题                 │
│    ├─ 偏差 vs 方差诊断                                  │
│    │  ├─ train loss 很大 → 欠拟合（加特征或提高复杂度） │
│    │  └─ val loss 远 > train loss → 过拟合（减特征）   │
│    └─ 回到第 4 步，调整超参数重试                        │
├────────────────────────────────────────────────────────────┤
│ 7. 最终评估与测试                                         │
│    ├─ 在测试集上评估（用最好的模型）                      │
│    ├─ 对比 train/val/test 三个误差                      │
│    └─ 报告最终性能                                      │
└────────────────────────────────────────────────────────────┘
```

## 关键诊断方法

### 诊断 1：曲线分析（Loss Curve Analysis）

**绘制内容**：
```python
# 需要同时追踪这三条曲线
train_losses = []
val_losses = []
grad_norms = []

for iteration in range(max_iterations):
    # Training step
    y_pred_train = X_train @ w + b
    J_train = np.mean((y_pred_train - y_train)**2)
    train_losses.append(J_train)
    
    grad = X_train.T @ (y_pred_train - y_train) / m_train
    grad_norms.append(np.linalg.norm(grad))
    w = w - alpha * grad
    
    # Validation evaluation (不更新参数)
    y_pred_val = X_val @ w + b
    J_val = np.mean((y_pred_val - y_val)**2)
    val_losses.append(J_val)
    
    # Log & plot (every 100 iterations)
    if iteration % 100 == 0:
        print(f"Iter {iteration}: train_loss={J_train:.4f}, "
              f"val_loss={J_val:.4f}, |grad|={grad_norms[-1]:.4f}")

# 绘制三条曲线
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(train_losses, label='Train Loss')
ax1.plot(val_losses, label='Val Loss')
ax1.set_xlabel('Iteration')
ax1.set_ylabel('Loss')
ax1.legend()
ax1.grid()

ax2.semilogy(grad_norms)
ax2.set_xlabel('Iteration')
ax2.set_ylabel('|Gradient| (log scale)')
ax2.grid()

plt.show()
```

**三条曲线的含义**：

| 曲线 | 诊断 |
|------|------|
| **Train Loss** | 下降但不要过小（否则过拟合）|
| **Val Loss** | 最重要的指标，应该随 train 一起下降 |
| **Gradient Norm** | 应该单调下降，最终接近 0 |

**五种典型情况**：

| 情况 | Train | Val | Grad | 诊断 | 处理 |
|------|-------|-----|------|------|------|
| 正常 | ↓↓ 平 | ↓↓ 平 | ↓ | 收敛，两条曲线贴近 | 继续或早停 |
| 过拟合 | ↓ 很小 | ↑ 回升 | ↓ | train 已脱离 val | 减特征或正则化 |
| 欠拟合 | ↓ 缓慢，最终仍大 | ↓ 缓慢，仍大 | ↓ 缓慢 | 都不够好 | 加特征或提高复杂度 |
| 学习率太小 | ↓ 很慢 | ↓ 很慢 | ↓ 很慢 | 斜率小 | 增大 $\alpha$ |
| 学习率太大 | ↑ 或 NaN | ↑ 或 NaN | 可能 NaN | 曲线吵闹或爆炸 | 减小 $\alpha$ |

### 诊断 2：偏差与方差分析（Bias-Variance Tradeoff）

**定义**：
- **偏差（Bias）**：算法对真实函数的系统偏离（欠拟合）
- **方差（Variance）**：算法对数据变化的敏感度（过拟合）

**通过三个误差判断**：

```
Train Error ————————— 这条线由"偏差"控制
           ╲
            ╲ 这个间隌 = 过拟合（过高方差）
             ╲
              ———— Validation/Test Error
```

**判断规则**：
```
├─ 如果 Train Error 很大（如 10）
│  └─ 问题：偏差大（欠拟合）
│     处理：加特征、升高复杂度（d=1→d=2）、更多迭代
│
└─ 如果 Train Error 很小但 Val Error 很大（如 train=0.1，val=5）
   └─ 问题：方差大（过拟合）
      处理：减特征、降低复杂度、正则化（后续章）、增加数据
```

**检查代码**：
```python
# 训练
w, b = train_linear_regression(X_train, y_train, alpha=0.01, iterations=1000)

# 三个误差
train_pred = X_train @ w + b
val_pred = X_val @ w + b
test_pred = X_test @ w + b

train_mse = np.mean((train_pred - y_train)**2)
val_mse = np.mean((val_pred - y_val)**2)
test_mse = np.mean((test_pred - y_test)**2)

print(f"Train MSE: {train_mse:.4f}")
print(f"Val MSE: {val_mse:.4f}")
print(f"Test MSE: {test_mse:.4f}")

# 诊断
ratio = val_mse / train_mse
print(f"Val/Train 比例: {ratio:.2f}x")

if train_mse > 1.0:
    print("→ 欠拟合：特征未充分")
elif ratio > 10:
    print("→ 过拟合：特征过多或复杂度过高")
else:
    print("→ 合理")
```

### 诊断 3：梯度检查（Gradient Checking）重温

这不只是"看看对不对"的工作，而是**必须的工程检查**。

当出现以下情况时，必做梯度检查：
- Loss 不下降或上升
- Loss 变成 NaN
- Train/Val 曲线明显不对劲

```python
def check_gradient(X, y, w, b, epsilon=1e-5):
    """对比数值梯度和解析梯度"""
    # 数值梯度（缓慢但准确）
    grad_num_w = np.zeros_like(w)
    for j in range(len(w)):
        w_plus = w.copy()
        w_plus[j] += epsilon
        J_plus = np.mean((X @ w_plus + b - y)**2)
        
        w_minus = w.copy()
        w_minus[j] -= epsilon
        J_minus = np.mean((X @ w_minus + b - y)**2)
        
        grad_num_w[j] = (J_plus - J_minus) / (2 * epsilon)
    
    # 解析梯度
    y_pred = X @ w + b
    grad_ana_w = X.T @ (y_pred - y) / len(y)
    
    # 对比
    error = np.linalg.norm(grad_num_w - grad_ana_w) / (np.linalg.norm(grad_num_w) + np.linalg.norm(grad_ana_w))
    
    print(f"Gradient check error: {error:.2e}")
    if error < 1e-7:
        print("✓ 梯度正确")
    elif error < 1e-5:
        print("⚠ 梯度可能有问题，检查推导")
    else:
        print("✗ 梯度明显错误！")
    
    return error

# 在训练之前做一次
check_gradient(X_train, y_train, w, b)
```

## 一个完整的诊断案例

假设你的梯度下降表现很差。按这个顺序诊断：

### Step 1：画曲线

```python
if np.isnan(train_losses[-1]):
    → 梯度下降爆炸 → 检查步 2
elif train_losses[-1] > train_losses[0]:
    → Loss 在上升 → 检查步 2
elif train_losses[-1] > train_losses[0] * 0.1:
    → Loss 下降但仍慢 → 检查步 3
else:
    → 看起来正常，检查偏差方差
```

### Step 2：梯度检查

```python
error = check_gradient(X_train, y_train, w, b)
# 如果 error > 1e-5，问题在梯度推导或代码
# 否则，问题在学习率或特征
```

### Step 3：特征缩放

```python
# 检查缩放
print("特征统计：")
print(f"  最大值：{np.max(X_train, axis=0)}")
print(f"  最小值：{np.min(X_train, axis=0)}")
print(f"  均值：{np.mean(X_train, axis=0)}")
print(f"  标准差：{np.std(X_train, axis=0)}")

# 如果范围不在 [-3, 3]，说明未缩放 → 缩放！
```

### Step 4：学习率扫描

```python
# 对数扫描
alphas = [10**i for i in np.arange(-4, 1, 0.5)]
for alpha in alphas:
    # 训练 100 次迭代，记录最终 loss
    w, losses = train(X_train, y_train, alpha=alpha, iterations=100)
    if np.isnan(losses[-1]):
        print(f"α={alpha}: NaN")
    elif losses[-1] > losses[0]:
        print(f"α={alpha}: 上升")
    else:
        print(f"α={alpha}: loss={losses[-1]:.4f} ✓")

# 选择既快又稳的 α
```

## 最佳实践总结

### ✓ 必做（非常重要）

1. **特征缩放**：Z-score 或 均值归一化，用训练集拟合
2. **曲线可视化**：train loss、val loss、grad norm 三条线
3. **梯度检查**：数值梯度 vs 解析梯度，相对误差 < 1e-7
4. **学习率扫描**：对数尺度，不要凭感觉

### ✓ 强烈推荐

5. **早停**：val loss 不再下降就停
6. **偏差方差分析**：判断欠拟合还是过拟合
7. **监控打印**：每 N 次迭代记录进度
8. **数据拆分**：train/val/test，严格分离

### ✗ 避免

- ❌ 不缩放直接训练（特别是多项式或多特征）
- ❌ 调整参数时没有损失曲线（黑箱）
- ❌ 在整个数据集上做 fit（泄露信息）
- ❌ 用测试集调参（污染测试集）
- ❌ 没有梯度检查就相信代码

## 核心要点

✓ **工作流**：数据 → 特征工程 → 缩放 → 搜索超参 → 训练 → 监控 → 诊断 → 调整  
✓ **三条曲线**：train loss、val loss、grad norm  
✓ **五种情况**：正常、过拟合、欠拟合、学习率太小、学习率太大  
✓ **两个指标**：偏差（train error）、方差（train-val gap）  
✓ **梯度检查**：每个新模型都要做，相对误差 < 1e-7  
✓ **学习率**：对数扫描，不要单点调  

## 代码实现

参见 [code.ipynb](code.ipynb)
