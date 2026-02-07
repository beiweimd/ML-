# 6.5 多项式回归（Polynomial Regression）

## 核心观念

**问题**：有些关系根本不是直线，例如：
- 抛物线：$y = ax^2 + bx + c$
- 立方：$y = ax^3 + bx^2 + cx + d$
- 正弦波：$y = a\sin(x) + b$

**多项式回归的思路**：
1. 把 $x$ 扩展成 $[x, x^2, x^3, \ldots, x^d]$
2. 把所有这些看做**新特征**
3. **继续用线性回归模型**求解

**结果**：虽然是线性模型（参数化形式），但能**拟合非线性曲线**。

## 数学形式

### 一维多项式回归（$d$ 阶）

**模型**：
$$\hat{y} = \theta_0 + \theta_1 x + \theta_2 x^2 + \cdots + \theta_d x^d$$

这可以看做**特征变换 + 线性回归**：

**原始特征**：$x$

**变换后特征**：$\mathbf{x}' = [1, x, x^2, x^3, \ldots, x^d]$

**参数向量**：$\boldsymbol{\theta} = [\theta_0, \theta_1, \theta_2, \ldots, \theta_d]^T$

**模型**：
$$\hat{y} = \mathbf{x}'^T \boldsymbol{\theta}$$

从这个角度看，**多项式回归就是特征工程 + 线性回归**，没有什么新花样。

### 多维情况

如果有多个原始特征 $\mathbf{x} = [x_1, x_2]$，可能想要：
$$\hat{y} = \theta_0 + \theta_1 x_1 + \theta_2 x_2 + \theta_3 x_1^2 + \theta_4 x_2^2 + \theta_5 x_1 x_2 + \cdots$$

特征向量变成：$\mathbf{x}' = [1, x_1, x_2, x_1^2, x_2^2, x_1 x_2, \ldots]$

**特征爆炸**：如果原始有 $n$ 个特征，$d$ 阶多项式会产生 $O(n^d)$ 个特征！

- $n=2, d=2$：$(1+2)(1+1) = 6$ 个特征 ✓
- $n=2, d=3$：10 个特征
- $n=10, d=3$：$\binom{10+3}{3} \approx 286$ 个特征 ✗

## 关键性质

### 优点 1：拟合非线性关系

**拟合曲线而非直线**：
- 二阶（$d=2$）可以拟合抛物线（弯曲）
- 三阶（$d=3$）可以拟合更复杂的曲线
- 高阶可以拟合任意光滑曲线（给足样本数据）

**直观 vs 直线**：
```
直线（d=1）       二阶（d=2）        三阶（d=3）
   y ^            y ^                 y ^
     |  /           |   ∩               |  ∿  
     | /            |  / \              | ∿  ∿
     |/______       |/______          |/______
     └─────→ x      └─────→ x         └─────→ x
```

### 潜在问题 1：过拟合（Overfitting）

**症状**：
- 训练误差很小（模型紧贴训练样本）
- 验证/测试误差很大（新数据上表现差）

**原因**：
- 高阶多项式有很多参数
- 参数多于样本 → 模型可以死记硬背

**例子**：
```
n=100 个样本，用 d=99 阶多项式（100 个参数）
→ 模型可以通过每个样本，但对新数据毫无用处
```

**曲线对比**：
```
欠拟合（d=1）    合适（d=2）      过拟合（d=5）
  y ^            y ^              y ^
   /\|          ∩ | ∩             ╱╲╱╲╱╲╱╲∿
  / | \        / |  \            / │  ││  │
 /  |  \      /  |   \          /  │  ││  │
/___|___\____/____|____\________/____|__||__|___
 x data points ↓
```

在同样的数据上：
- 左图：直线过于简单，该弯而不弯（欠拟合）
- 中图：合适的弯曲，通过大部分点，也通过验证集（好）
- 右图：过度拟合训练点，验证集表现差（过拟合）

### 潜在问题 2：特征尺度爆炸

当原始特征范围较大时（如 $x \in [0, 100]$），高次项会变成天文数字：

**例子**：
```
x = 50
x^1 = 50
x^2 = 2500
x^3 = 125000
x^4 = 6250000
```

**后果**：
- 高次项的权重 $\theta_4$ 需要非常小（来平衡大的 $x^4$）
- 梯度下降的数值不稳定
- 学习率难以调整

**解决方案**：**必须更重视特征缩放**

```python
# 1. 先标准化原始特征
x_scaled = (x - mu) / sigma  # 现在 x_scaled ∈ [-3, 3]

# 2. 再生成多项式特征
x_scaled_squared = x_scaled**2  # 范围更小
x_scaled_cubed = x_scaled**3

# 3. 如果还要进一步缩放（推荐）
X_poly = np.column_stack([x_scaled, x_scaled_squared, x_scaled_cubed])
X_poly_scaled = (X_poly - np.mean(X_poly, axis=0)) / np.std(X_poly, axis=0)
```

## 实践指导

### 选择阶数 $d$ 的原则

| 阶数 $d$ | 应用场景 | 风险 |
|---------|--------|------|
| $d=1$ | 两个量明显线性相关 | 欠拟合 |
| $d=2$ | 有一个弯曲趋势（最常用） | 低 |
| $d=3$ | 两个弯曲点（S 形曲线） | 中等 |
| $d \geq 4$ | 非常规则的曲线 | **高**（过拟合） |

**建议**：从 $d=2$ 开始，逐步增加，用验证集检查。

### 完整流程

#### Step 1：标准化原始特征

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_train)
```

#### Step 2：生成多项式特征

```python
from sklearn.preprocessing import PolynomialFeatures

poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly.fit_transform(X_scaled)
# X_poly 包含：[x, x^2]
```

或手工构造：
```python
X_poly = np.column_stack([
    X_scaled,
    X_scaled**2
    # X_scaled**3  # 如果需要
])
```

#### Step 3：再次标准化多项式特征

```python
scaler_poly = StandardScaler()
X_poly_scaled = scaler_poly.fit_transform(X_poly)
```

#### Step 4：训练线性回归

```python
# 现在用缩放后的多项式特征训练
w, b = train_linear_regression(X_poly_scaled, y_train, alpha=0.01)
```

#### Step 5：在验证集上评估

```python
# 对验证集应用同样的变换
X_val_scaled = scaler.transform(X_val)
X_val_poly = poly.transform(X_val_scaled)
X_val_poly_scaled = scaler_poly.transform(X_val_poly)

y_val_pred = X_val_poly_scaled @ w + b
val_error = np.mean((y_val_pred - y_val)**2)
```

**关键**：用**同一套 scaler 和 poly** 处理 train/val/test。

#### Step 6：对比不同阶数

```python
degrees = [1, 2, 3, 4]
train_errors = []
val_errors = []

for d in degrees:
    # ... 按上面的流程训练 d 阶多项式 ...
    train_errors.append(train_mse)
    val_errors.append(val_mse)

# 绘制曲线
plt.plot(degrees, train_errors, label='Train Error')
plt.plot(degrees, val_errors, label='Val Error')
plt.xlabel('Polynomial Degree')
plt.ylabel('MSE')
plt.legend()
plt.show()

# 选择 val_error 最小的阶数（左侧"肩膀"处）
```

**典型曲线**：
```
error ^
      |     train (单调下降)
      |   /—————————————
      |  /
      | /  val (下降后上升 → 过拟合)
      |/\
      └─────────────→ degree
        最优点 ↑ 
```

## 常见坑

### ❌ 坑1：没有标准化，直接做多项式

```python
# ❌ 错误
X_poly = np.column_stack([X, X**2, X**3])
w = train_linear_regression(X_poly, y)
```

**问题**：高次项尺度爆炸，梯度下降不稳定。

**修复**：必须缩放！

```python
# ✓ 正确
X_scaled = StandardScaler().fit_transform(X)
X_poly = np.column_stack([X_scaled, X_scaled**2, X_scaled**3])
X_poly_scaled = StandardScaler().fit_transform(X_poly)
```

### ❌ 坑2：用训练集的统计量处理测试集

```python
# ❌ 错误
scaler = StandardScaler().fit(X_train + X_test)
```

**修复**：
```python
# ✓ 正确
scaler = StandardScaler().fit(X_train)
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

### ❌ 坑3：忽视过拟合，盲目增加阶数

```python
# ❌ 坏习惯：因为训练误差小就加高阶
if train_error > 0.1:
    degree += 1  # 一直加到过拟合为止
```

**正确态度**：用验证集把关，选择 val_error 最小的。

```python
# ✓ 正确
best_degree = np.argmin(val_errors)
```

## 核心要点

✓ **思想**：把 $x$ 扩展成 $[x, x^2, \ldots, x^d]$，继续做线性回归  
✓ **能做什么**：拟合非线性曲线（抛物线、S 形等）  
✓ **风险**：阶数太高容易过拟合  
✓ **必须**：先缩放原始特征，再生成多项式，再缩放多项式特征  
✓ **选择阶数**：从 $d=2$ 开始，用验证集对比，不轻易超过 $d=3$  
✓ **从始至终**：用同一套 scaler 处理 train/val/test  

## 代码实现

参见 [code.ipynb](code.ipynb)
