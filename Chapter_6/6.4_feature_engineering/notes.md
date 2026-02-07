# 6.4 特征工程（Feature Engineering）

## 核心观念

**问题**：你有原始数据，但原始特征之间的关系可能不是线性的。例如：
- 房价可能与面积的**平方根**线性相关（而不是面积本身）
- 利息与贷款期限的**倒数**成正比
- 商品销量可能随价格和广告支出的**交互作用**变化

**特征工程的目标**：通过构造、组合、变换原始特征，**把非线性关系"变成"线性关系**。

**关键**：**模型仍然是线性的**（参数求解仍用梯度下降），但输入特征已经经过精心设计。

## 特征工程的常见方法

### 方法 1：数值变换（Numerical Transformations）

#### 开方变换
如果 $y$ 与 $\sqrt{x}$ 线性相关（而不是与 $x$）：

**原始模型**（拟合效果差）：
$$\hat{y} = w_1 x + b$$

**变换后**（拟合效果好）：
```python
x_new = np.sqrt(x)  # 特征工程步
# 现在 y ≈ w_1 * x_new + b（线性）
```

**实际例子**：房价可能与房屋面积的平方根成正比（因为面积的增加作用递减）。

#### 对数变换
当 $y$ 与 $\log(x)$ 线性相关：

```python
x_new = np.log(x)  # 用 log(x) 代替 x
# 现在 y ≈ w * log(x) + b
```

**实际例子**：
- 人口增长与时间的对数线性相关
- 放射性衰减与时间成对数关系

#### 倒数变换
当 $y$ 与 $1/x$ 线性相关：

```python
x_new = 1 / x  # 倒数
# y ≈ w / x + b
```

**实际例子**：工作效率与工作时间成反比（太疲劳效率下降）。

### 方法 2：特征组合与交互项（Feature Interactions）

#### 乘积（Product term）
两个特征的乘积可能与目标变量线性相关：

**例子**：房价预测
$$\hat{y} = w_1 \cdot \text{面积} + w_2 \cdot \text{位置评级} + w_3 \cdot (\text{面积} \times \text{位置评级}) + b$$

最后一项 $(\text{面积} \times \text{位置评级})$ 是**交互项**：
- 在好位置，面积对房价的影响更大
- 在差位置，面积的作用有限

**实现**：
```python
# 原始特征：面积、位置评级
area = X[:, 0]
location = X[:, 1]

# 构造交互项
interaction = area * location

# 加入特征矩阵
X_new = np.column_stack([area, location, interaction])
```

#### 比值（Ratio）
两个特征的比值有时更有意义：

**例子**：
- 债务/收入比（衡量还款能力）
- 点击率 = 点击数 / 展示数
- 用户粘性 = 活跃用户 / 总用户

```python
debt = X[:, 0]
income = X[:, 1]
debt_to_income = debt / income
```

### 方法 3：分箱与离散化（Binning）

把连续变量分成若干**箱子（categories）**，然后用 one-hot 编码：

**例子**：年龄与购买概率

原始：年龄是 [18, 19, ..., 80]（连续）

分箱：
- 箱 0：18-30 岁
- 箱 1：31-45 岁
- 箱 2：46-60 岁
- 箱 3：60+ 岁

One-hot 编码：
```python
# 原始：年龄 = 35
# 编码为：[0, 1, 0, 0]（属于箱 1）

age_bins = [18, 31, 46, 61, 81]
age_categories = np.digitize(age, age_bins)  # 返回箱索引

# One-hot 编码
from sklearn.preprocessing import OneHotEncoder
age_onehot = OneHotEncoder().fit_transform(age_categories.reshape(-1, 1))
```

**为什么有用**：
- 捕捉非线性阈值效应（如"30 岁是购买的分界点"）
- 对异常值更稳健

### 方法 4：多项式特征（已在 6.5详解，这里简单提）

```python
# 原始特征：x
# 多项式：[x, x^2, x^3, ...]
x_squared = x**2
x_cubed = x**3
X_poly = np.column_stack([x, x_squared, x_cubed])
```

## 特征工程的工程指导

### 原则 1：从**业务直觉**出发

不要盲目尝试所有组合（特征爆炸）。先想：

- **这个特征对预测有意义吗？**
- **从领域知识看，哪些组合最有用？**

**例子**：
- ✓ 房价 = $w_1 \cdot$ 面积 $+ w_2 \cdot$ 楼层 $+ w_3 \cdot$ 距地铁距离
- ✓ 添加交互项：$w_4 \cdot$ (面积 $\times$ 位置好坏度)——有逻辑
- ✗ 添加：$w_5 \cdot$ (卧室数 $\times$ 建筑年代)——无逻辑联系

### 原则 2：特征数量要控制

**特征爆炸的代价**：
- 参数数量增加 → 过拟合风险大
- 训练时间增加
- 模型解释性降低

**建议**：
- 从 3-5 个最重要的原始特征开始
- 每次增加 1-2 个新特征（工程或交互项）
- 用**验证集**检查效果，没有边际改进就停

### 原则 3：别忘了再做一遍特征缩放

当你添加了新特征后（特别是交互项或多项式），**尺度可能激增**：

**例子**：
```python
area = [100, 200, 300]  # 范围 [100, 300]
area_squared = [10000, 40000, 90000]  # 范围 [10000, 90000]
```

必须**重新缩放**：
```python
scaler = StandardScaler()
X_engineered_scaled = scaler.fit_transform(X_engineered)
```

## 实践流程

### Step 1：可视化原始特征与目标的关系

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# 原始特征
axes[0].scatter(X[:, 0], y)
axes[0].set_title("y vs x")

# 对数变换
axes[1].scatter(np.log(X[:, 0]), y)
axes[1].set_title("y vs log(x)")

# 平方根变换
axes[2].scatter(np.sqrt(X[:, 0]), y)
axes[2].set_title("y vs sqrt(x)")

plt.show()
```

选择**看起来最线性**的。

### Step 2：构造候选特征

```python
# 基础特征
x1 = X[:, 0]
x2 = X[:, 1]

# 候选工程特征
x1_sqrt = np.sqrt(x1)
x1_log = np.log(x1)
x1_x2 = x1 * x2  # 交互项
x1_squared = x1**2

# 选择最有用的几个
X_engineered = np.column_stack([x1, x2, x1_x2, x1_sqrt])
```

### Step 3：特征缩放

```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_engineered)
```

### Step 4：训练和评估

```python
# 分割数据
X_train, X_val = X_scaled[:800], X_scaled[800:]
y_train, y_val = y[:800], y[800:]

# 训练
w, b = train_linear_regression(X_train, y_train, alpha=0.01, iterations=1000)

# 评估
train_error = mean_squared_error(X_train @ w + b, y_train)
val_error = mean_squared_error(X_val @ w + b, y_val)

print(f"Train MSE: {train_error:.4f}")
print(f"Val MSE: {val_error:.4f}")

# 如果 val_error 比之前的特征组合更小 → 保留这些特征
```

## 常见坑

### ❌ 坑1：特征爆炸而过拟合

**症状**：训练误差很小，验证误差很大。

**原因**：添加了太多特征（如 100 阶多项式），模型死记硬背训练集。

**修复**：
- 减少特征数
- 使用正则化（之后章节的话题）

### ❌ 坑2：忘记再缩放新特征

添加交互项或高次项后，尺度可能爆炸，导致梯度下降不稳定。

**修复**：
```python
X_new = scaler.fit_transform(X_engineered)
```

### ❌ 坑3：在测试集上做特征工程

**错误**：
```python
# ❌ 在整个数据集（包括测试）上做变换
X_log = np.log(X_total)  # X_total = X_train + X_test
```

**后果**：测试集信息泄露。

**正确**：
```python
# ✓ 在训练集上学习变换，然后应用到test
scaler = StandardScaler()
scaler.fit(X_train)  # 只学习
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)  # 用同一套参数
```

## 核心要点

✓ **目标**：通过构造特征，把非线性关系变成线性  
✓ **方法**：数值变换（sqrt, log）、交互项、分箱、多项式  
✓ **指导**：从业务直觉出发，别盲目爆炸特征  
✓ **缩放**：每次工程后都要重新缩放  
✓ **验证**：用验证集检查，有改进才保留  

## 代码实现

参见 [code.ipynb](code.ipynb)
