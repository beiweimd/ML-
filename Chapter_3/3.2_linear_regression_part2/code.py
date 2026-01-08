# 3.2 Linear Regression Part 2 - Code

import numpy as np
import pandas as pd
from sklearn.datasets import make_regression

# ===== 多特征线性回归示例 =====

print("=" * 60)
print("Multi-Feature Linear Regression Example")
print("=" * 60)

# 生成模拟数据：3 个特征
n_samples = 100
n_features = 3

X, y = make_regression(
    n_samples=n_samples,
    n_features=n_features,
    noise=10,
    random_state=42
)

print(f"\n数据形状：")
print(f"  X shape: {X.shape}  (100 个样本，3 个特征)")
print(f"  y shape: {y.shape}  (100 个目标值)")

# 真实的权重参数（用于生成数据）
true_weights = np.array([50, 30, 20])  # 三个特征对应的权重
true_bias = 5

# ===== 模型定义 =====

def linear_model_vector(x_sample, w, b):
    """向量形式的线性回归
    
    Args:
        x_sample: 单个样本特征向量，形状 (n_features,)
        w: 权重向量，形状 (n_features,)
        b: 偏置标量
    
    Returns:
        预测值（标量）
    """
    return np.dot(w, x_sample) + b


def linear_model_batch(X_batch, w, b):
    """矩阵形式的线性回归（支持批量数据）
    
    Args:
        X_batch: 批量样本，形状 (m, n_features)
        w: 权重向量，形状 (n_features,)
        b: 偏置标量
    
    Returns:
        预测值向量，形状 (m,)
    """
    return X_batch @ w + b


# ===== 测试模型 =====

# 初始化参数
w = np.array([25, 15, 10])  # 随意初始化的权重
b = 0

# 单个样本的预测
sample_0 = X[0]  # 第一个样本
pred_single = linear_model_vector(sample_0, w, b)
true_value = y[0]

print(f"\n单个样本预测示例（向量形式）：")
print(f"  样本特征: {sample_0}")
print(f"  权重: {w}")
print(f"  偏置: {b}")
print(f"  预测值: {pred_single:.2f}")
print(f"  真实值: {true_value:.2f}")
print(f"  误差: {abs(pred_single - true_value):.2f}")

# 批量预测
y_pred = linear_model_batch(X, w, b)

print(f"\n批量预测（矩阵形式）：")
print(f"  前 5 个预测值: {y_pred[:5]}")
print(f"  前 5 个真实值: {y[:5]}")
print(f"  平均误差: {np.mean(np.abs(y_pred - y)):.2f}")

# ===== 用好参数重新预测 =====

print(f"\n用较好的参数重新预测：")
w_better = np.array([50, 30, 20])  # 更接近真实的权重
b_better = 5

y_pred_better = linear_model_batch(X, w_better, b_better)
error_better = np.mean(np.abs(y_pred_better - y))

print(f"  权重: {w_better}")
print(f"  偏置: {b_better}")
print(f"  平均误差: {error_better:.2f}")

# 对比两组参数
error_init = np.mean(np.abs(y_pred - y))
print(f"\n参数对比：")
print(f"  初始权重的平均误差: {error_init:.2f}")
print(f"  更好权重的平均误差: {error_better:.2f}")
print(f"  改进: {(error_init - error_better):.2f}")

# ===== 向量形式的详细解释 =====

print(f"\n" + "=" * 60)
print("向量形式详解：ŷ = w^T * x + b")
print("=" * 60)

x_example = X[0]
w_example = np.array([50, 30, 20])
b_example = 5

print(f"样本特征向量 x: {x_example}")
print(f"权重向量 w: {w_example}")
print(f"偏置 b: {b_example}")
print(f"\n计算过程：")
print(f"  w^T * x = w[0]*x[0] + w[1]*x[1] + w[2]*x[2]")
print(f"          = {w_example[0]}*{x_example[0]:.2f} + {w_example[1]}*{x_example[1]:.2f} + {w_example[2]}*{x_example[2]:.2f}")
print(f"          = {np.dot(w_example, x_example):.2f}")
print(f"  ŷ = w^T*x + b = {np.dot(w_example, x_example):.2f} + {b_example}")
print(f"    = {linear_model_vector(x_example, w_example, b_example):.2f}")
