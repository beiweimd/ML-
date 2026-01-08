# 3.2 Linear Regression Part 2

## 多特征版本（现实场景）

现实中的问题通常不是只有一个 Feature。比如：
- 房价预测：面积、地段、楼层、装修程度 ...
- 学生成绩预测：上课时间、作业完成度、基础程度 ...
- 股票价格：历史价格、交易量、经济指标 ...

### 多特征的线性模型

对于 n 个特征的情况：

$$\hat{y} = w_1 x_1 + w_2 x_2 + \cdots + w_n x_n + b$$

### 向量形式（ML 标准写法）

为了方便计算和理解，用向量表示：

$$\hat{y} = \mathbf{w}^\top \mathbf{x} + b$$

其中：
- $\mathbf{x} = [x_1, x_2, \ldots, x_n]^\top$ 是 **Feature Vector**（特征向量）
- $\mathbf{w} = [w_1, w_2, \ldots, w_n]^\top$ 是 **Parameter Vector**（参数向量）
- $\mathbf{w}^\top \mathbf{x}$ 是两个向量的**点积**（Dot Product）

### 矩阵形式（批量数据）

处理 m 个样本时，用矩阵表示：

$$\hat{\mathbf{y}} = \mathbf{X} \mathbf{w} + b$$

其中：
- $\mathbf{X}$ 是 $m \times n$ 的设计矩阵（Design Matrix）
  - 每行是一个样本
  - 每列是一个特征
- $\mathbf{w}$ 是 $n \times 1$ 的参数向量
- $\hat{\mathbf{y}}$ 是 $m \times 1$ 的预测向量

### 核心要点

✓ 多特征模型是加权求和 + 偏置  
✓ 向量形式更简洁：$\hat{y} = \mathbf{w}^\top \mathbf{x} + b$  
✓ 矩阵形式支持批量计算：$\hat{\mathbf{y}} = \mathbf{X} \mathbf{w} + b$  
✓ 无论多少特征，核心思想不变  

## 代码实现

参见 [code.py](code.py)