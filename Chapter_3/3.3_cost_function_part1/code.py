# 3.3 Cost Function Part 1 - Code

import numpy as np
import matplotlib.pyplot as plt

# ===== Cost Function 定义 =====

def cost_function_mse(y_true, y_pred):
    """计算 Mean Squared Error (MSE) Cost Function
    
    J = (1/2m) * Σ(ŷ - y)²
    
    Args:
        y_true: 真实值向量，shape (m,)
        y_pred: 预测值向量，shape (m,)
    
    Returns:
        cost: 标量，MSE 值
    """
    m = len(y_true)
    cost = (1 / (2 * m)) * np.sum((y_pred - y_true) ** 2)
    return cost


def linear_model(X, w, b):
    """线性回归模型
    
    Args:
        X: 特征矩阵，shape (m, n)
        w: 权重向量，shape (n,)
        b: 偏置标量
    
    Returns:
        y_pred: 预测值，shape (m,)
    """
    return X @ w + b


# ===== 生成示例数据 =====

np.random.seed(42)
X = np.linspace(1, 10, 50).reshape(-1, 1)  # 50 个样本，1 个特征
noise = np.random.normal(0, 1.5, 50)
y_true = 2.5 * X.flatten() + 5 + noise

print("=" * 60)
print("Cost Function Part 1: Understanding MSE")
print("=" * 60)

# ===== 尝试不同的参数组合 =====

param_configs = [
    {"w": np.array([2.5]), "b": 5, "label": "Good fit"},
    {"w": np.array([1.0]), "b": 5, "label": "w too small"},
    {"w": np.array([4.0]), "b": 5, "label": "w too large"},
    {"w": np.array([2.5]), "b": 0, "label": "b wrong (too small)"},
    {"w": np.array([2.5]), "b": 10, "label": "b wrong (too large)"},
]

print("\n不同参数组合的 Cost：")
print("-" * 60)

costs = []
predictions = []

for config in param_configs:
    w = config["w"]
    b = config["b"]
    y_pred = linear_model(X, w, b)
    cost = cost_function_mse(y_true, y_pred)
    
    costs.append(cost)
    predictions.append(y_pred)
    
    print(f"w={w[0]:5.2f}, b={b:5.2f} | Cost = {cost:8.4f} | {config['label']}")

# ===== 可视化：参数与 Cost 的关系 =====

fig, axes = plt.subplots(2, 3, figsize=(15, 10))

for idx, config in enumerate(param_configs):
    ax = axes[idx // 3, idx % 3]
    
    w = config["w"]
    b = config["b"]
    y_pred = predictions[idx]
    cost = costs[idx]
    
    # 散点图：真实数据
    ax.scatter(X, y_true, alpha=0.5, label="Real data", s=30)
    
    # 直线：预测
    ax.plot(X, y_pred, 'r-', linewidth=2, label=f"Model prediction")
    
    # 绘制误差线
    for i in range(0, len(X), 5):
        ax.plot([X[i], X[i]], [y_true[i], y_pred[i]], 'g--', alpha=0.3, linewidth=1)
    
    ax.set_xlabel("Feature (x)")
    ax.set_ylabel("Target (y)")
    ax.set_title(f"w={w[0]:.1f}, b={b:.1f}\nCost={cost:.2f}")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

# 最后一个子图：留作后用
axes[1, 2].text(0.5, 0.5, "Reserved for\nfuture use", 
                ha='center', va='center', fontsize=12,
                transform=axes[1, 2].transAxes)
axes[1, 2].set_xticks([])
axes[1, 2].set_yticks([])

plt.tight_layout()
plt.savefig('3.3_cost_function_comparison.png', dpi=100, bbox_inches='tight')
plt.show()

# ===== 深入理解 Cost Function =====

print("\n" + "=" * 60)
print("深入理解 Cost Function 的含义")
print("=" * 60)

w_good = np.array([2.5])
b_good = 5
y_pred_good = linear_model(X, w_good, b_good)

print(f"\n最好的参数：w={w_good[0]}, b={b_good}")
print(f"前 10 个样本的误差分析：")
print("-" * 60)
print(f"{'样本':<5} {'真实值':<10} {'预测值':<10} {'误差':<10} {'误差²':<10}")
print("-" * 60)

errors = y_true[:10] - y_pred_good[:10]
squared_errors = errors ** 2

for i in range(10):
    print(f"{i:<5} {y_true[i]:<10.2f} {y_pred_good[i]:<10.2f} {errors[i]:<10.2f} {squared_errors[i]:<10.2f}")

print("-" * 60)
print(f"总平方误差和: {np.sum(squared_errors[:10]):.2f}")
print(f"样本数: 10")
print(f"平均平方误差 (MSE for 10 samples): {np.mean(squared_errors):.2f}")

# ===== Cost Function 的性质 =====

print(f"\n" + "=" * 60)
print("Cost Function 的关键性质")
print("=" * 60)
print(f"\n1. Cost 总是非负的（≥ 0）")
print(f"   因为 (ŷ - y)² 总是非负")

print(f"\n2. Cost = 0 当且仅当所有预测都完全正确")
print(f"   即：ŷ^(i) = y^(i) for all i")

print(f"\n3. 大误差被重更地惩罚")
print(f"   误差 ±1.0 → 贡献 1.0 到 MSE")
print(f"   误差 ±2.0 → 贡献 4.0 到 MSE（增加 4 倍）")
print(f"   误差 ±3.0 → 贡献 9.0 到 MSE（增加 9 倍）")

print(f"\n4. 线性回归 + MSE 的 Cost Function 是凸的")
print(f"   → 只有一个全局最小值，没有多个局部坑")
print(f"   → 易于优化")
