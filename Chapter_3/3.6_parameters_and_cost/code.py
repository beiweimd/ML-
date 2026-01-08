# 3.6 Parameters and Cost - Code

import numpy as np
import matplotlib.pyplot as plt

# ===== 生成数据 =====

np.random.seed(42)
X = np.linspace(1, 10, 25).reshape(-1, 1)
noise = np.random.normal(0, 1.2, 25)
y_true = 2.5 * X.flatten() + 5 + noise

print("=" * 60)
print("Parameters and Cost: Complete Understanding")
print("=" * 60)

# ===== 工具函数 =====

def linear_model(X, w, b):
    """线性回归"""
    if isinstance(w, (int, float)):
        w = np.array([w])
    return X @ w + b


def cost_function(y_true, y_pred):
    """MSE Cost Function"""
    m = len(y_true)
    return (1 / (2 * m)) * np.sum((y_pred - y_true) ** 2)

# ===== 场景 1：固定 b=5，只动 w =====

print("\n场景 1：固定 b=5，只改变 w")
print("-" * 60)

b_fixed = 5
w_values = [0.5, 1.5, 2.5, 3.5, 4.5]
costs_scenario1 = []
lines = []

for w in w_values:
    y_pred = linear_model(X, w, b_fixed)
    cost = cost_function(y_true, y_pred)
    costs_scenario1.append(cost)
    lines.append(y_pred)
    print(f"  w={w:.1f}, b={b_fixed:.1f} → Cost={cost:.4f}")

# ===== 场景 2：固定 w=2.5，只动 b =====

print("\n场景 2：固定 w=2.5，只改变 b")
print("-" * 60)

w_fixed = 2.5
b_values = [-5, 0, 5, 10, 15]
costs_scenario2 = []
lines2 = []

for b in b_values:
    y_pred = linear_model(X, w_fixed, b)
    cost = cost_function(y_true, y_pred)
    costs_scenario2.append(cost)
    lines2.append(y_pred)
    print(f"  w={w_fixed:.1f}, b={b:.1f} → Cost={cost:.4f}")

# ===== 绘图 =====

fig = plt.figure(figsize=(16, 10))

X_plot = X.flatten()

# ===== 第一行：场景 1 =====

# 场景 1 左图：不同 w 值的直线拟合
ax1 = plt.subplot(2, 3, 1)
ax1.scatter(X_plot, y_true, s=40, alpha=0.6, label='Real data', color='black', zorder=3)

colors = ['blue', 'green', 'red', 'orange', 'purple']
for i, (w, y_pred, color) in enumerate(zip(w_values, lines, colors)):
    if w == 2.5:
        ax1.plot(X_plot, y_pred, '-', color=color, linewidth=3, label=f'w={w} ← BEST', zorder=2)
    else:
        ax1.plot(X_plot, y_pred, '--', color=color, linewidth=1.5, alpha=0.7, label=f'w={w}', zorder=2)

ax1.set_xlabel('Feature (x)', fontsize=11)
ax1.set_ylabel('Target (y)', fontsize=11)
ax1.set_title('Scenario 1: Varying w (b=5 fixed)\nDifferent lines and fits', fontsize=12, fontweight='bold')
ax1.legend(fontsize=9)
ax1.grid(True, alpha=0.3)

# 场景 1 中图：Cost vs w
ax2 = plt.subplot(2, 3, 2)
w_range_fine = np.linspace(0.5, 4.5, 50)
costs_fine = [cost_function(y_true, linear_model(X, w, b_fixed)) for w in w_range_fine]
ax2.plot(w_range_fine, costs_fine, 'b-', linewidth=2, label='J(w)')
ax2.scatter(w_values, costs_scenario1, color=colors, s=100, zorder=5)
ax2.scatter([2.5], [costs_scenario1[2]], color='red', s=200, marker='*', zorder=6, label='Optimal')
ax2.set_xlabel('Weight (w)', fontsize=11)
ax2.set_ylabel('Cost J(w)', fontsize=11)
ax2.set_title('Scenario 1: J(w) Curve\nParabola shape', fontsize=12, fontweight='bold')
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)

# 场景 1 右图：参数-Cost 表格
ax3 = plt.subplot(2, 3, 3)
ax3.axis('off')
table_data = []
for w, cost in zip(w_values, costs_scenario1):
    marker = '← BEST' if w == 2.5 else ''
    table_data.append([f'{w:.1f}', f'{cost:.4f}', marker])

table = ax3.table(cellText=table_data, 
                   colLabels=['w', 'Cost J(w)', 'Note'],
                   cellLoc='center',
                   loc='center',
                   colWidths=[0.2, 0.35, 0.35])
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 2)

# 高亮最优行
for i in range(3):
    table[(3, i)].set_facecolor('#FFD700')

ax3.set_title('Scenario 1: Summary Table\n(w varies, b fixed)', fontsize=12, fontweight='bold', pad=20)

# ===== 第二行：场景 2 =====

# 场景 2 左图：不同 b 值的直线拟合
ax4 = plt.subplot(2, 3, 4)
ax4.scatter(X_plot, y_true, s=40, alpha=0.6, label='Real data', color='black', zorder=3)

colors2 = ['purple', 'blue', 'red', 'orange', 'green']
for b, y_pred, color in zip(b_values, lines2, colors2):
    if b == 5:
        ax4.plot(X_plot, y_pred, '-', color=color, linewidth=3, label=f'b={b} ← BEST', zorder=2)
    else:
        ax4.plot(X_plot, y_pred, '--', color=color, linewidth=1.5, alpha=0.7, label=f'b={b}', zorder=2)

ax4.set_xlabel('Feature (x)', fontsize=11)
ax4.set_ylabel('Target (y)', fontsize=11)
ax4.set_title('Scenario 2: Varying b (w=2.5 fixed)\nDifferent intercepts', fontsize=12, fontweight='bold')
ax4.legend(fontsize=9)
ax4.grid(True, alpha=0.3)

# 场景 2 中图：Cost vs b
ax5 = plt.subplot(2, 3, 5)
b_range_fine = np.linspace(-5, 15, 50)
costs_fine_b = [cost_function(y_true, linear_model(X, w_fixed, b)) for b in b_range_fine]
ax5.plot(b_range_fine, costs_fine_b, 'g-', linewidth=2, label='J(b)')
ax5.scatter(b_values, costs_scenario2, color=colors2, s=100, zorder=5)
ax5.scatter([5], [costs_scenario2[2]], color='red', s=200, marker='*', zorder=6, label='Optimal')
ax5.set_xlabel('Bias (b)', fontsize=11)
ax5.set_ylabel('Cost J(b)', fontsize=11)
ax5.set_title('Scenario 2: J(b) Curve\nAlso parabola', fontsize=12, fontweight='bold')
ax5.legend(fontsize=9)
ax5.grid(True, alpha=0.3)

# 场景 2 右图：参数-Cost 表格
ax6 = plt.subplot(2, 3, 6)
ax6.axis('off')
table_data2 = []
for b, cost in zip(b_values, costs_scenario2):
    marker = '← BEST' if b == 5 else ''
    table_data2.append([f'{b:.0f}', f'{cost:.4f}', marker])

table2 = ax6.table(cellText=table_data2,
                    colLabels=['b', 'Cost J(b)', 'Note'],
                    cellLoc='center',
                    loc='center',
                    colWidths=[0.2, 0.35, 0.35])
table2.auto_set_font_size(False)
table2.set_fontsize(10)
table2.scale(1, 2)

# 高亮最优行
for i in range(3):
    table2[(3, i)].set_facecolor('#FFD700')

ax6.set_title('Scenario 2: Summary Table\n(b varies, w fixed)', fontsize=12, fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig('3.6_parameters_effects.png', dpi=100, bbox_inches='tight')
plt.show()

# ===== 打印关键洞察 =====

print("\n" + "=" * 60)
print("关键洞察")
print("=" * 60)

print("\n1. 参数如何影响直线：")
print("   • w（权重）控制斜率")
print("   • b（偏置）控制截距（纵轴交点）")

print("\n2. 直线如何影响 Cost：")
print("   • 直线贴近数据 → Cost 小")
print("   • 直线偏离数据 → Cost 大")

print("\n3. Cost Function 的形状：")
print("   • 固定 b，J(w) 是抛物线（U 型）")
print("   • 固定 w，J(b) 也是抛物线（U 型）")
print("   • 同时看两个参数是三维碗形")

print("\n4. 最优参数的含义：")
print(f"   • w=2.5, b=5 时，Cost 最小")
print(f"   • 此时的直线\"最贴近\"所有数据点")
print(f"   • 最优 Cost 值：{cost_function(y_true, linear_model(X, 2.5, 5)):.4f}")

print("\n5. 联系三件事：")
print("   参数 (w,b) → 直线位置 → Cost 值")
print("   •改变参数 → 改变直线 → 改变 Cost")
print("   •找最优直线 = 最小化 Cost Function")
print("   •这正是机器学习训练的本质！")

# ===== 第三章总结 =====

print("\n" + "=" * 60)
print("第三章完整脉络（3.1-3.6）")
print("=" * 60)
print("\n✓ 3.1 ~ 3.2：定义模型")
print("   ŷ = wx + b （一维或多维都一样）")
print("\n✓ 3.3 ~ 3.4：定义 Cost Function 和优化目标")
print("   J(w,b) = (1/2m) Σ(ŷ-y)²")
print("   目标：最小化 J(w,b)")
print("\n✓ 3.5：可视化 Cost Function")
print("   一维曲线、二维等高线、三维碗形")
print("\n✓ 3.6：综合理解")
print("   参数变化 → 直线改变 → Cost 改变")
print("   找最优直线 ≈ 最小化 Cost")
print("\n下一章：Gradient Descent —— 自动找最低点的算法！")
