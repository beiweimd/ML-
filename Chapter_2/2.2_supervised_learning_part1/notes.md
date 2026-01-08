# 2.2 Supervised Learning Part 1

## 核心概念

**Supervised Learning** 是指：拥有标记数据集，每个样本都包含：
- **Features（X）**：输入数据
- **Label（y）**：标准答案

目标是训练一个 **Model** 或 **Hypothesis**，能够将 X 正确映射到 y。

> 简单理解：给定"题目 + 标准答案"，学会做题，之后能正确处理新题目。

## 两大任务类型

### 1. Regression（回归）
预测连续数值型的结果
- 房价预测
- 温度预测
- 股票价格预测

### 2. Classification（分类）
预测离散类别的结果
- 垃圾邮件分类
- 图像识别
- 是否着火预测

## 训练流程

### 核心思路
训练本质是通过最小化 **Loss Function**（成本函数）来优化模型参数。

### 标准步骤

```
1. 选择 Model（线性模型、树模型、神经网络等）
2. 定义 Loss Function（衡量预测与标签的差异）
3. 使用 Optimization 方法调整参数
   └─ 常见方法：Gradient Descent（梯度下降）
4. 迭代优化直到收敛
```

## 关键公式

### 常见 Loss Functions

- **Mean Squared Error (MSE)**：用于 Regression
  $$L = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2$$

- **Cross-Entropy Loss**：用于 Classification
  $$L = -\frac{1}{n}\sum_{i=1}^{n}[y_i\log(\hat{y}_i) + (1-y_i)\log(1-\hat{y}_i)]$$

## 核心要点

✓ Supervised Learning 需要有标签数据  
✓ 通过最小化 Loss Function 来优化模型  
✓ 区分 Regression（连续）和 Classification（离散）很重要  
✓ Gradient Descent 是最常见的优化方法  

## 代码实现

参见 [code.py](code.py)
