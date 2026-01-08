# 3.5 Visualizing Cost Function - Code

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# ===== 生成数据 =====

np.random.seed(42)
n_samples = 20
X = np.linspace(1, 10, n_samples).reshape(-1, 1)
noise = np.random.normal(0, 1, n_samples)
y_true = 2.5 * X.flatten() + 5 + noise

print("=" * 60)
print("Visualizing Cost Function")
print("=" * 60)

# ===== Cost Function =====

def cost_function_mse(y_true, y_pred):
    """MSE Cost Function"""
    m = len(y_true)
    return (1 / (2 * m)) * np.sum((y_pred - y_true) ** 2)


def linear_model(X, w, b):
    """线性回归预测"""
    if isinstance(w, (int, float)):
        w = np.array([w])
    return X @ w + b

# ===== 创建大图表 =====

fig = plt.figure(figsize=(16, 12))

# ===== 第一行：一维分析 =====

# 左上：J(w) 当 b=5 时
ax1 = plt.subplot(3, 3, 1)
b_fixed = 5
w_range = np.linspace(0, 5, 100)
costs_w = [cost_function_mse(y_true, linear_model(X, w, b_fixed)) for w in w_range]
costs_w = np.array(costs_w)

ax1.plot(w_range, costs_w, 'b-', linewidth=2)
w_min = w_range[np.argmin(costs_w)]
ax1.scatter([w_min], [np.min(costs_w)], color='red', s=100, zorder=5)
ax1.set_xlabel('Weight (w)', fontsize=10)
ax1.set_ylabel('Cost J(w)', fontsize=10)
ax1.set_title('1D: J(w) when b=5\n(Parabola)', fontsize=11, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.annotate(f'Min at w={w_min:.2f}', xy=(w_min, np.min(costs_w)), 
             xytext=(w_min+0.5, np.min(costs_w)+5),
             arrowprops=dict(arrowstyle='->', color='red'), fontsize=9)

# 中上：J(b) 当 w=2.5 时
ax2 = plt.subplot(3, 3, 2)
w_fixed = 2.5
b_range = np.linspace(0, 10, 100)
costs_b = [cost_function_mse(y_true, linear_model(X, w_fixed, b)) for b in b_range]
costs_b = np.array(costs_b)

ax2.plot(b_range, costs_b, 'g-', linewidth=2)
b_min = b_range[np.argmin(costs_b)]
ax2.scatter([b_min], [np.min(costs_b)], color='red', s=100, zorder=5)
ax2.set_xlabel('Bias (b)', fontsize=10)
ax2.set_ylabel('Cost J(b)', fontsize=10)
ax2.set_title('1D: J(b) when w=2.5\n(Parabola)', fontsize=11, fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.annotate(f'Min at b={b_min:.2f}', xy=(b_min, np.min(costs_b)), 
             xytext=(b_min+0.5, np.min(costs_b)+5),
             arrowprops=dict(arrowstyle='->', color='red'), fontsize=9)

# 右上：两条曲线对比
ax3 = plt.subplot(3, 3, 3)
ax3.plot(w_range, costs_w, 'b-', linewidth=2, label='J(w)')
ax3_twin = ax3.twinx()
ax3_twin.plot(b_range, costs_b, 'g-', linewidth=2, label='J(b)')

ax3.set_xlabel('w or b', fontsize=10)
ax3.set_ylabel('Cost J', fontsize=10)
ax3.set_title('Comparing 1D Curves\n(Both parabolic)', fontsize=11, fontweight='bold')
ax3.grid(True, alpha=0.3)
ax3.legend(loc='upper left')
ax3_twin.legend(loc='upper right')

# ===== 第二行：二维分析 =====

# 创建二维参数网格
w_range_2d = np.linspace(1, 4, 40)
b_range_2d = np.linspace(0, 10, 40)
W_mesh, B_mesh = np.meshgrid(w_range_2d, b_range_2d)
J_mesh = np.zeros_like(W_mesh)

for i in range(len(w_range_2d)):
    for j in range(len(b_range_2d)):
        y_pred = linear_model(X, W_mesh[j, i], B_mesh[j, i])
        J_mesh[j, i] = cost_function_mse(y_true, y_pred)

# 左中：等高线图
ax4 = plt.subplot(3, 3, 4)
contour = ax4.contour(W_mesh, B_mesh, J_mesh, levels=20, cmap='viridis')
ax4.clabel(contour, inline=True, fontsize=7)
w_opt, b_opt = w_range_2d[np.argmin(J_mesh.min(axis=0))], b_range_2d[np.argmin(J_mesh.min(axis=1))]
min_idx = np.unravel_index(np.argmin(J_mesh), J_mesh.shape)
w_opt = W_mesh[min_idx]
b_opt = B_mesh[min_idx]
ax4.scatter([w_opt], [b_opt], color='red', s=200, marker='*', zorder=5)
ax4.set_xlabel('Weight (w)', fontsize=10)
ax4.set_ylabel('Bias (b)', fontsize=10)
ax4.set_title('2D: Contour Plot\n(Bowl from above)', fontsize=11, fontweight='bold')

# 中中：等高线图（加填充）
ax5 = plt.subplot(3, 3, 5)
contourf = ax5.contourf(W_mesh, B_mesh, J_mesh, levels=15, cmap='viridis')
ax5.contour(W_mesh, B_mesh, J_mesh, levels=10, colors='white', alpha=0.3, linewidths=0.5)
ax5.scatter([w_opt], [b_opt], color='red', s=200, marker='*', zorder=5, label='Optimal point')
plt.colorbar(contourf, ax=ax5, label='Cost')
ax5.set_xlabel('Weight (w)', fontsize=10)
ax5.set_ylabel('Bias (b)', fontsize=10)
ax5.set_title('2D: Filled Contour\n(Color = Cost value)', fontsize=11, fontweight='bold')
ax5.legend()

# 右中：带搜索轨迹的等高线
ax6 = plt.subplot(3, 3, 6)
contour = ax6.contour(W_mesh, B_mesh, J_mesh, levels=15, cmap='viridis', alpha=0.6)
ax6.clabel(contour, inline=True, fontsize=7)

# 模拟梯度下降轨迹（暂时简化）
trajectory_w = np.array([1.5, 2.0, 2.3, 2.45, w_opt])
trajectory_b = np.array([2.0, 3.5, 4.8, 5.3, b_opt])
trajectory_cost = []
for w, b in zip(trajectory_w, trajectory_b):
    y_pred = linear_model(X, w, b)
    trajectory_cost.append(cost_function_mse(y_true, y_pred))

ax6.plot(trajectory_w, trajectory_b, 'r-o', linewidth=2, markersize=6, 
         label='Optimization path', zorder=4)
ax6.scatter([trajectory_w[0]], [trajectory_b[0]], color='green', s=150, marker='s', 
            zorder=5, label='Start')
ax6.scatter([w_opt], [b_opt], color='red', s=200, marker='*', zorder=5, label='End')
ax6.set_xlabel('Weight (w)', fontsize=10)
ax6.set_ylabel('Bias (b)', fontsize=10)
ax6.set_title('2D: Optimization Path\n("Rolling down")', fontsize=11, fontweight='bold')
ax6.legend(fontsize=9)

# ===== 第三行：三维分析 =====

# 左下：3D 曲面
ax7 = fig.add_subplot(3, 3, 7, projection='3d')
surf = ax7.plot_surface(W_mesh, B_mesh, J_mesh, cmap='viridis', alpha=0.8, edgecolor='none')
ax7.scatter([w_opt], [b_opt], [J_mesh[min_idx]], color='red', s=100, marker='*', zorder=5)
ax7.set_xlabel('w', fontsize=9)
ax7.set_ylabel('b', fontsize=9)
ax7.set_zlabel('Cost', fontsize=9)
ax7.set_title('3D: Bowl Shape\n(Complete view)', fontsize=11, fontweight='bold')
plt.colorbar(surf, ax=ax7, label='Cost', shrink=0.5)

# 中下：3D 曲面（不同角度）
ax8 = fig.add_subplot(3, 3, 8, projection='3d')
surf2 = ax8.plot_surface(W_mesh, B_mesh, J_mesh, cmap='plasma', alpha=0.8, edgecolor='none')
ax8.scatter([w_opt], [b_opt], [J_mesh[min_idx]], color='red', s=100, marker='*', zorder=5)
ax8.view_init(elev=20, azim=45)  # 改变视角
ax8.set_xlabel('w', fontsize=9)
ax8.set_ylabel('b', fontsize=9)
ax8.set_zlabel('Cost', fontsize=9)
ax8.set_title('3D: Different Angle\n(Side view)', fontsize=11, fontweight='bold')

# 右下：线性模型对比
ax9 = plt.subplot(3, 3, 9)
X_plot = X.flatten()

# 最优模型
y_opt = linear_model(X, w_opt, b_opt)
ax9.scatter(X_plot, y_true, alpha=0.5, s=30, label='Real data', color='gray')
ax9.plot(X_plot, y_opt, 'r-', linewidth=2.5, label=f'Optimal: w={w_opt:.2f}, b={b_opt:.2f}')

# 几个非最优的模型
for w, b, color, label in [(1.5, 2, 'green', 'Start point'), 
                             (3.0, 8, 'blue', 'Bad fit 1'),
                             (1.0, 3, 'orange', 'Bad fit 2')]:
    y_pred = linear_model(X, w, b)
    ax9.plot(X_plot, y_pred, '--', color=color, alpha=0.6, linewidth=1.5, label=label)

ax9.set_xlabel('Feature (x)', fontsize=10)
ax9.set_ylabel('Target (y)', fontsize=10)
ax9.set_title('Fitted Lines at Different Points\n(Red = optimal)', fontsize=11, fontweight='bold')
ax9.legend(fontsize=8)
ax9.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('3.5_visualization_complete.png', dpi=100, bbox_inches='tight')
plt.show()

# ===== 打印总结 =====

print(f"\n可视化总结：")
print(f"-" * 60)
print(f"一维分析：")
print(f"  • 固定 b={b_fixed}，改变 w")
print(f"  • J(w) 是抛物线形，最低点在 w={w_min:.4f}")

print(f"\n  • 固定 w={w_fixed}，改变 b")
print(f"  • J(b) 也是抛物线形，最低点在 b={b_min:.4f}")

print(f"\n二维分析：")
print(f"  • 等高线图：从上往下看"碗"")
print(f"  • 最优点：w={w_opt:.4f}, b={b_opt:.4f}")
print(f"  • 最小 Cost：{J_mesh[min_idx]:.4f}")

print(f"\n关键洞察：")
print(f"  • 无论从哪个角度看，都是"碗形"（凸）")
print(f"  • 这保证了只有一个全局最小值")
print(f"  • 优化就是在这个碗里"滚"到底部")
