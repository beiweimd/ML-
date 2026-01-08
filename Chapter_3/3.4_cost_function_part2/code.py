# 3.4 Cost Function Part 2 - Code

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# ===== 生成数据 =====

np.random.seed(42)
X = np.linspace(1, 10, 30).reshape(-1, 1)
noise = np.random.normal(0, 1.5, 30)
y_true = 2.5 * X.flatten() + 5 + noise

# ===== Cost Function 定义 =====

def cost_function_mse(y_true, y_pred):
    """MSE Cost Function"""
    m = len(y_true)
    return (1 / (2 * m)) * np.sum((y_pred - y_true) ** 2)


def linear_model(X, w, b):
    """线性回归预测"""
    if isinstance(w, (int, float)):
        w = np.array([w])
    return X @ w + b

# ===== 1. 一维 Cost Function：J(w) 当固定 b 时 =====

print("=" * 60)
print("Cost Function Visualization: Convexity")
print("=" * 60)

b_fixed = 5
w_range = np.linspace(0, 5, 100)
costs_1d = []

for w in w_range:
    y_pred = linear_model(X, w, b_fixed)
    cost = cost_function_mse(y_true, y_pred)
    costs_1d.append(cost)

costs_1d = np.array(costs_1d)

# 找最小值
min_idx = np.argmin(costs_1d)
w_min = w_range[min_idx]
cost_min = costs_1d[min_idx]

# ===== 2. 二维 Cost Function：J(w, b) =====

# 创建参数网格
w_range_2d = np.linspace(1, 4, 50)
b_range = np.linspace(0, 10, 50)
W_mesh, B_mesh = np.meshgrid(w_range_2d, b_range)
J_mesh = np.zeros_like(W_mesh)

for i in range(len(w_range_2d)):
    for j in range(len(b_range)):
        w = W_mesh[j, i]
        b = B_mesh[j, i]
        y_pred = linear_model(X, w, b)
        J_mesh[j, i] = cost_function_mse(y_true, y_pred)

# 找二维最小值
min_idx_2d = np.unravel_index(np.argmin(J_mesh), J_mesh.shape)
w_min_2d = W_mesh[min_idx_2d]
b_min_2d = B_mesh[min_idx_2d]
cost_min_2d = J_mesh[min_idx_2d]

# ===== 绘图 1：一维 Cost Function =====

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 子图 1：一维 J(w) 曲线
ax = axes[0, 0]
ax.plot(w_range, costs_1d, 'b-', linewidth=2, label='J(w)')
ax.scatter([w_min], [cost_min], color='red', s=100, zorder=5, label=f'Minimum at w={w_min:.2f}')
ax.set_xlabel('Weight (w)', fontsize=11)
ax.set_ylabel('Cost J(w)', fontsize=11)
ax.set_title('1D Cost Function: J(w) when b=5\n(Parabola Shape)', fontsize=12)
ax.grid(True, alpha=0.3)
ax.legend()

# 子图 2：对应的模型拟合
ax = axes[0, 1]
X_plot = X.flatten()
y_pred_min = linear_model(X, w_min, b_fixed)

ax.scatter(X_plot, y_true, alpha=0.5, s=30, label='Real data')
ax.plot(X_plot, y_pred_min, 'r-', linewidth=2, label=f'Best fit: w={w_min:.2f}, b={b_fixed}')

# 绘制对比
w_bad_1 = 1.0
y_pred_bad_1 = linear_model(X, w_bad_1, b_fixed)
ax.plot(X_plot, y_pred_bad_1, 'g--', linewidth=1.5, alpha=0.7, label=f'Bad fit: w={w_bad_1}')

w_bad_2 = 4.0
y_pred_bad_2 = linear_model(X, w_bad_2, b_fixed)
ax.plot(X_plot, y_pred_bad_2, 'orange', linestyle='--', linewidth=1.5, alpha=0.7, label=f'Bad fit: w={w_bad_2}')

ax.set_xlabel('Feature (x)', fontsize=11)
ax.set_ylabel('Target (y)', fontsize=11)
ax.set_title('Model Fit at Different w Values\n(best is red)', fontsize=12)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

# 子图 3：二维等高线图
ax = axes[1, 0]
contour = ax.contour(W_mesh, B_mesh, J_mesh, levels=15, cmap='viridis')
ax.clabel(contour, inline=True, fontsize=8)
ax.scatter([w_min_2d], [b_min_2d], color='red', s=200, marker='*', zorder=5, 
           label=f'Global minimum\nw={w_min_2d:.2f}, b={b_min_2d:.2f}')

ax.set_xlabel('Weight (w)', fontsize=11)
ax.set_ylabel('Bias (b)', fontsize=11)
ax.set_title('Contour Plot: 2D Cost Function\n(Bowl viewed from above)', fontsize=12)
ax.legend()
ax.grid(True, alpha=0.3)

# 子图 4：三维曲面
ax = axes[1, 1] = fig.add_subplot(2, 2, 4, projection='3d')
ax.plot_surface(W_mesh, B_mesh, J_mesh, cmap='viridis', alpha=0.8, edgecolor='none')
ax.scatter([w_min_2d], [b_min_2d], [cost_min_2d], color='red', s=100, marker='*', zorder=5)

ax.set_xlabel('Weight (w)', fontsize=10)
ax.set_ylabel('Bias (b)', fontsize=10)
ax.set_zlabel('Cost J(w,b)', fontsize=10)
ax.set_title('3D Cost Function Surface\n(Bowl Shape)', fontsize=12)

plt.tight_layout()
plt.savefig('3.4_cost_convexity.png', dpi=100, bbox_inches='tight')
plt.show()

# ===== 打印信息 =====

print(f"\n一维分析（固定 b={b_fixed}）：")
print(f"  最优权重：w = {w_min:.4f}")
print(f"  最小 Cost：J = {cost_min:.4f}")

print(f"\n二维分析：")
print(f"  最优权重：w = {w_min_2d:.4f}")
print(f"  最优偏置：b = {b_min_2d:.4f}")
print(f"  最小 Cost：J = {cost_min_2d:.4f}")

print(f"\nConvexity（凸性）的关键性质：")
print(f"  ✓ Cost Function 是凸函数（碗形）")
print(f"  ✓ 只有一个全局最小值，没有多个局部坑")
print(f"  ✓ 从任何起点出发，沿着下山方向走，都能到达最小值")
print(f"  ✓ 这就是为什么线性回归容易训练的原因")

# ===== 验证凸性：任意两点间的连线 =====

print(f"\n验证凸性：")
w1, b1 = 1.0, 2.0
w2, b2 = 3.5, 8.0

y_pred1 = linear_model(X, w1, b1)
y_pred2 = linear_model(X, w2, b2)
cost1 = cost_function_mse(y_true, y_pred1)
cost2 = cost_function_mse(y_true, y_pred2)

# 中点
w_mid = (w1 + w2) / 2
b_mid = (b1 + b2) / 2
y_pred_mid = linear_model(X, w_mid, b_mid)
cost_mid = cost_function_mse(y_true, y_pred_mid)

# 凸性验证：f((x1+x2)/2) ≤ (f(x1) + f(x2))/2
cost_mid_avg = (cost1 + cost2) / 2

print(f"  点 1：(w={w1}, b={b1}) → Cost={cost1:.4f}")
print(f"  点 2：(w={w2}, b={b2}) → Cost={cost2:.4f}")
print(f"  中点：(w={w_mid}, b={b_mid})")
print(f"    实际 Cost：{cost_mid:.4f}")
print(f"    两端平均：{cost_mid_avg:.4f}")
print(f"    验证凸性：{cost_mid:.4f} ≤ {cost_mid_avg:.4f}？ {cost_mid <= cost_mid_avg + 1e-6}")
