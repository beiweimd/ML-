# 3.1 Linear Regression Part 1 - Code

import numpy as np
import matplotlib.pyplot as plt

# ===== 示例 1：一维线性回归的直观展示 =====

# 生成一些示例数据
np.random.seed(42)
X = np.linspace(1, 10, 20)  # 20 个 feature 值
noise = np.random.normal(0, 1, 20)  # 加入一些噪声
y = 2.5 * X + 5 + noise  # 真实关系：y = 2.5x + 5 + 噪声

# 定义模型：ŷ = wx + b
def linear_model(x, w, b):
    """简单的线性模型"""
    return w * x + b

# 测试不同的 w 和 b 组合
w1, b1 = 2.5, 5  # 这是"接近真实"的参数
w2, b2 = 1.0, 5  # w 太小（斜率太平缓）
w3, b3 = 4.0, 5  # w 太大（斜率太陡）

y_pred1 = linear_model(X, w1, b1)
y_pred2 = linear_model(X, w2, b2)
y_pred3 = linear_model(X, w3, b3)

# 可视化三种不同的模型
plt.figure(figsize=(12, 5))

# 第一个子图：w 接近
plt.subplot(1, 3, 1)
plt.scatter(X, y, label='Real Data', alpha=0.6)
plt.plot(X, y_pred1, 'r-', linewidth=2, label=f'Model: w={w1}, b={b1}')
plt.xlabel('Feature (x)')
plt.ylabel('Target (y)')
plt.title('Good fit: w=2.5, b=5')
plt.legend()
plt.grid(True, alpha=0.3)

# 第二个子图：w 太小
plt.subplot(1, 3, 2)
plt.scatter(X, y, label='Real Data', alpha=0.6)
plt.plot(X, y_pred2, 'g-', linewidth=2, label=f'Model: w={w2}, b={b2}')
plt.xlabel('Feature (x)')
plt.ylabel('Target (y)')
plt.title('Bad fit: w=1.0 (too small)')
plt.legend()
plt.grid(True, alpha=0.3)

# 第三个子图：w 太大
plt.subplot(1, 3, 3)
plt.scatter(X, y, label='Real Data', alpha=0.6)
plt.plot(X, y_pred3, 'b-', linewidth=2, label=f'Model: w={w3}, b={b3}')
plt.xlabel('Feature (x)')
plt.ylabel('Target (y)')
plt.title('Bad fit: w=4.0 (too large)')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('3.1_parameter_effect.png', dpi=100, bbox_inches='tight')
plt.show()

print("=" * 50)
print("Linear Regression Part 1: Parameter Effect Visualization")
print("=" * 50)
print(f"Data shape: {X.shape}")
print(f"w 控制斜率，b 控制截距")
print(f"左图：w={w1}, b={b1} - 好的拟合")
print(f"中图：w={w2}, b={b2} - w 太小，直线太平缓")
print(f"右图：w={w3}, b={b3} - w 太大，直线太陡")
