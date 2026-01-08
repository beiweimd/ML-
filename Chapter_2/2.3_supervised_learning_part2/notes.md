# 2.3 Supervised Learning Part 2

## 核心问题：模型评估与过拟合

### 最常见的陷阱：Overfitting（过拟合）

**过拟合** 的表现：
- 在 **Training Set** 上表现很好
- 在 **Test Set** 上表现很差
- 模型实际上是"背"了训练数据而非学到泛化规律

**欠拟合** 的表现：
- 训练集和测试集都表现不好
- 模型太简单，学习能力不足

| 情况 | 训练表现 | 测试表现 |
|------|---------|----------|
| 正常 | 好 | 好 |
| **Overfitting** | **好** | **差** |
| **Underfitting** | **差** | **差** |

## 数据划分策略

### 标准做法

```
原始数据集
  ├─ Training Set（60-70%）→ 用来训练模型
  ├─ Validation Set（15-20%）→ 用来调参、选模型
  └─ Test Set（15-20%）→ 最后一次性评估（不可重复查看）
```

### 小样本情况

使用 **Cross-Validation**（交叉验证）：
- **k-fold Cross-Validation**：常用 k=5 或 k=10
- 每次用不同的折作为验证集，最后取平均
- 更稳定的性能估计

## 分类评估指标

### Confusion Matrix（混淆矩阵）

```
                 预测为正  预测为负
实际为正  TP(真正类)  FN(假负类)
实际为负  FP(假正类)  TN(真负类)
```

### 常用指标

- **Accuracy**：准确率 = $\frac{TP+TN}{TP+TN+FP+FN}$
  - 问题：类别不平衡时误导性强

- **Precision**：精确率 = $\frac{TP}{TP+FP}$
  - 你说"是正类"的里面，有多少是真的

- **Recall**：召回率 = $\frac{TP}{TP+FN}$
  - 所有真"正类"里，你找到了多少

- **F1-Score**：精确率和召回率的调和平均
  - $F1 = 2 \times \frac{Precision \times Recall}{Precision + Recall}$

- **ROC-AUC**：在各种阈值下模型的区分能力

### 回归评估指标

- **MAE（Mean Absolute Error）**：平均绝对误差 = $\frac{1}{n}\sum|y_i - \hat{y}_i|$

- **MSE（Mean Squared Error）**：均方误差 = $\frac{1}{n}\sum(y_i - \hat{y}_i)^2$

- **RMSE（Root MSE）**：$\sqrt{MSE}$，与原数据同量纲

- **R² Score**：解释方差比例，范围 [0,1]，越大越好

## 防止 Overfitting 的方法

| 方法 | 说明 |
|------|------|
| 增加数据 | 更多样本有助于学到通用规律 |
| 数据增强 | 特别是图像：旋转、裁剪、亮度变化等 |
| 限制模型复杂度 | 选择更简单的模型 |
| **Regularization** | L1/L2 正则化，惩罚大参数 |
| **Early Stopping** | 验证集性能不再改进就停止训练 |
| 树模型约束 | 限制树深度、最小叶子数等 |
| **Dropout**（神经网络） | 随机关闭部分神经元 |

## 核心要点

✓ 训练好 ≠ 真的好，必须在测试集验证  
✓ 分类用 Precision/Recall/F1，不要只看 Accuracy  
✓ 区分 Overfitting 和 Underfitting  
✓ 使用 Validation Set 来调参和选模型  
✓ 防 Overfitting 的核心是 Regularization 和 Early Stopping  

## 代码实现

参见 [code.py](code.py)
