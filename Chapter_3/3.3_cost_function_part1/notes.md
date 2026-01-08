# 3.3 Cost Function Part 1

## 定义"错得多离谱"的标准

训练模型的第一步是定义一个**衡量标准**，用来评价参数有多"糟糕"。这就是 **Cost Function** 或 **Loss Function**。

### Mean Squared Error (MSE)

对于线性回归，最经典的 Cost Function 是基于 **MSE** 的：

$$J(\mathbf{w}, b) = \frac{1}{2m}\sum_{i=1}^{m}(\hat{y}^{(i)} - y^{(i)})^2$$

### 符号解释

| 符号 | 含义 |
|------|------|
| $J(\mathbf{w}, b)$ | Cost Function，关于参数 w 和 b 的函数 |
| $m$ | 样本总数 |
| $i$ | 第 i 个样本的索引 |
| $\hat{y}^{(i)}$ | 模型对第 i 个样本的**预测值** |
| $y^{(i)}$ | 第 i 个样本的**真实值** |
| $(\hat{y}^{(i)} - y^{(i)})^2$ | 预测误差的平方 |
| $\frac{1}{2m}$ | 平均化处理（$\frac{1}{2}$ 是为了后续求导方便） |

### 为什么用平方？

1. **惩罚大误差**：误差越大，平方会更大
   - 误差 0.1 → 0.01
   - 误差 1.0 → 1.0
   - 误差 10.0 → 100.0

2. **数学性质好**：平方函数是凸函数（Convex），容易优化

3. **消除符号**：无论正误差还是负误差，平方后都是正数

### 训练目标

训练的核心就是：

$$\text{minimize } J(\mathbf{w}, b)$$

> 简单说：我们要找到参数 w 和 b，使得 Cost Function 最小。

## 核心要点

✓ Cost Function 衡量模型的"坏程度"  
✓ MSE 是线性回归最常用的 Cost Function  
✓ 平方的作用：大误差受更重的惩罚  
✓ 训练 = 最小化 Cost Function  
✓ $\frac{1}{2m}$ 的 $\frac{1}{2}$ 只是为了数学方便  

## 代码实现

参见 [code.py](code.py)