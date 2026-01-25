# 5.3 向量化 Part 2（Vectorization Part 2）

## 核心目标

**把梯度计算从循环形式转换成矩阵形式**，实现完整的向量化梯度下降。

这一步是向量化最重要、最"有灵气"的部分——从逐参数、逐样本的嵌套循环，一跃到矩阵运算。

## 回顾：MSE 损失函数的梯度

### 损失函数

$$J(\mathbf{w}, b) = \frac{1}{m} \sum_{i=1}^{m} (y^{(i)} - \hat{y}^{(i)})^2 = \frac{1}{m} \|\mathbf{y} - \hat{\mathbf{y}}\|^2$$

其中 $\hat{y}^{(i)} = \mathbf{w}^T \mathbf{x}^{(i)} + b$。

### 梯度公式（推导过程见数学附录）

对参数 $\mathbf{w}$ 的偏导：

$$\nabla_\mathbf{w} J = \frac{1}{m} X^T (\hat{\mathbf{y}} - \mathbf{y}) = \frac{1}{m} X^T (X\mathbf{w} + b - \mathbf{y})$$

对偏置 $b$ 的偏导：

$$\nabla_b J = \frac{1}{m} \sum_{i=1}^{m} (\hat{y}^{(i)} - y^{(i)}) = \frac{1}{m} \mathbb{1}^T (\hat{\mathbf{y}} - \mathbf{y})$$

其中 $\mathbb{1}$ 是全 1 向量。

## 非向量化实现（循环版本）

### 预测阶段
```python
y_pred = np.zeros(m)
for i in range(m):
    y_pred[i] = np.dot(w, X[i]) + b
```

### 梯度计算（双重循环）

```python
# 计算对 w 的梯度（坏做法）
grad_w = np.zeros(n)
for j in range(n):              # 遍历每个特征
    for i in range(m):          # 遍历每个样本
        error = y_pred[i] - y[i]
        grad_w[j] += X[i, j] * error
grad_w /= m

# 计算对 b 的梯度
grad_b = 0
for i in range(m):
    grad_b += y_pred[i] - y[i]
grad_b /= m
```

**问题**：
- 复杂度 $O(n \times m)$，当 $n, m$ 很大时，非常慢
- 容易出现索引错误
- 难以调试

## 向量化实现（矩阵版本）

### 一次计算所有预测

```python
y_pred = X @ w + b
```

### 一次计算所有梯度

```python
# 误差向量（向量化）
error = y_pred - y  # shape: (m,)

# 对 w 的梯度
grad_w = (X.T @ error) / m  # shape: (n,)

# 对 b 的梯度
grad_b = np.sum(error) / m  # or: np.mean(error)
```

**维度检查**：

| 运算 | 维度 | 说明 |
|------|------|------|
| `error = y_pred - y` | $(m,)$ | 预测误差 |
| `X.T @ error` | $(n,) @$ $(m,) \to (n,)$ | 每个参数的梯度 |
| `np.sum(error)` | 标量 | 所有误差的和 |

## 性能对比

```
非向量化（循环）：
  for j in range(n):
      for i in range(m):
          ...
  时间复杂度：O(n*m) 的显式循环

向量化（矩阵）：
  grad_w = X.T @ error / m
  时间复杂度：O(n*m)（但由高度优化的矩阵库实现）
  
实际加速：50~200 倍（取决于 n, m 大小和硬件）
```

## 完整的向量化梯度下降流程

```python
def train_vectorized(X, y, w, b, alpha, num_iterations):
    """向量化的梯度下降（标准实现）"""
    m, n = X.shape
    loss_history = []
    
    for iteration in range(num_iterations):
        # 1. 预测（向量化）
        y_pred = X @ w + b
        
        # 2. 计算损失
        loss = np.mean((y_pred - y) ** 2)
        loss_history.append(loss)
        
        # 3. 计算梯度（向量化）
        error = y_pred - y
        grad_w = (X.T @ error) / m
        grad_b = np.mean(error)
        
        # 4. 更新参数
        w = w - alpha * grad_w
        b = b - alpha * grad_b
        
        # 5. 可视化进度
        if iteration % 100 == 0:
            print(f"Iteration {iteration}: Loss = {loss:.6f}")
    
    return w, b, loss_history
```

## 为什么这样做比循环快？

### 1. 缓存局部性
- 矩阵乘法 `X.T @ error` 是一个**连续的内存访问模式**
- CPU 缓存能充分预加载数据
- 循环形式则是随机访问（跳跃），缓存命中率低

### 2. 指令级并行
- 现代 CPU 支持 SIMD 指令（如 AVX）
- 一条指令同时处理多个数据
- NumPy 会自动利用这些指令

### 3. 库层面优化
- NumPy 底层是 BLAS（Basic Linear Algebra Subprograms）
- BLAS 是 Fortran/C 编写，经过数十年优化
- NumPy 的矩阵乘法 = 直接调用最优化的 BLAS 库

## 常见错误与陷阱

### ❌ 错误 1：梯度方向反了
```python
# 错误：加而不是减
w = w + alpha * grad_w
# 正确：
w = w - alpha * grad_w
```

### ❌ 错误 2：忘记除以 $m$
```python
# 错误：没有平均
grad_w = X.T @ error
# 正确：
grad_w = (X.T @ error) / m
```

### ❌ 错误 3：特征缩放不一致
```python
# 错误：缩放训练集，但预测时用原始特征
X_train_scaled = (X_train - mean) / std
X_test_not_scaled = X_test
pred = X_test_not_scaled @ w  # 维度一致，但数值错！

# 正确：保存 mean 和 std，用同样的缩放
X_test_scaled = (X_test - mean) / std
pred = X_test_scaled @ w
```

## 关键要点

✓ 梯度的向量化：$\nabla_\mathbf{w} J = \frac{1}{m} X^T (\hat{\mathbf{y}} - \mathbf{y})$  
✓ 一定要检查维度：$(n,) @ (m,) \to (n,)$  
✓ 向量化快 50~200 倍，代码更简洁  
✓ 这个思维方式是神经网络反向传播的基础  
✓ 下一步：在多特征、特征缩放场景下用梯度下降（5.4）  

## 代码实现

参见 [code.ipynb](code.ipynb)
