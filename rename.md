# ML- 机器学习学习笔记

这是一个从零开始学习机器学习的完整项目，涵盖监督学习、非监督学习、线性回归等核心概念。

## 📚 项目结构

```
ML-/
├── Chapter_2/              # 机器学习基础概念
│   ├── 2.2_supervised_learning_part1/        # 监督学习 Part 1
│   ├── 2.3_supervised_learning_part2/        # 监督学习 Part 2
│   ├── 2.4_unsupervised_learning_part1/      # 非监督学习 Part 1
│   └── 2.5_unsupervised_learning_part2/      # 非监督学习 Part 2
├── Chapter_3/              # 线性回归与成本函数
│   ├── 3.1_linear_regression_part1/          # 线性回归模型基础
│   ├── 3.2_linear_regression_part2/          # 多特征线性回归
│   ├── 3.3_cost_function_part1/              # 成本函数定义
│   ├── 3.4_cost_function_part2/              # 凸性与优化
│   ├── 3.5_visualizing_cost_function/        # 可视化成本函数
│   └── 3.6_parameters_and_cost/              # 参数与成本关系
├── Chapter_4/              # 梯度下降实现与诊断
│   ├── 4.2_gradient_descent_implementation/  # 梯度下降的实现细节
│   ├── 4.3_gradient_descent_intuition/       # 梯度下降的直观理解
│   ├── 4.4_learning_rate/                    # 学习率的影响
│   ├── 4.5_linear_regression_gradient_descent/ # 完整的梯度下降流程
│   └── 4.6_operational_workflow/             # 工程化工作流
├── Chapter_5/              # 多特征与向量化
│   ├── 5.1_multiple_features/                # 多特征线性回归
│   ├── 5.2_vectorization_part1/              # 向量化基础
│   ├── 5.3_vectorization_part2/              # 向量化梯度计算
│   └── 5.4_multivariate_linear_regression/   # 完整多特征流程
├── Chapter_6/              # 梯度下降工程化与非线性特征
│   ├── 6.1_feature_scaling/                  # 特征缩放
│   ├── 6.2_convergence_check/                # 梯度下降诊断
│   ├── 6.3_learning_rate_tuning/             # 学习率调优
│   ├── 6.4_feature_engineering/              # 特征工程
│   ├── 6.5_polynomial_regression/            # 多项式回归
│   └── 6.6_advanced_diagnostics/             # 高级诊断与完整工程流程
├── README.md              # 项目说明
└── requirements.txt       # Python 依赖
```

## 📖 各章节内容

### Chapter 2：机器学习基础

| 小节 | 主题 | 核心内容 |
|------|------|--------|
| **2.2** | Supervised Learning Part 1 | Features、Labels、Model 的基本概念 |
| **2.3** | Supervised Learning Part 2 | Overfitting、数据划分、评估指标（Precision/Recall/F1） |
| **2.4** | Unsupervised Learning Part 1 | Clustering、Dimensionality Reduction、Anomaly Detection |
| **2.5** | Unsupervised Learning Part 2 | 聚类评估、K 值选择、数据预处理的重要性 |

**核心要点：**
- Supervised Learning 有标签，Unsupervised 无标签
- 区分 Overfitting 和 Underfitting
- Unsupervised 方法对数据预处理敏感

### Chapter 3：线性回归与成本函数

| 小节 | 主题 | 核心内容 |
|------|------|--------|
| **3.1** | Linear Regression Part 1 | 一维模型：$\hat{y} = wx + b$ |
| **3.2** | Linear Regression Part 2 | 多维模型、向量表示、矩阵形式 |
| **3.3** | Cost Function Part 1 | MSE 定义、Loss Function 的作用 |
| **3.4** | Cost Function Part 2 | 凸函数、全局最小值、可优化性 |
| **3.5** | Visualizing Cost Function | 一维曲线、二维等高线、三维曲面 |
| **3.6** | Parameters and Cost | 参数变化如何影响直线与 Cost |

**核心要点：**
- 训练 = 最小化 Cost Function
- Linear Regression + MSE 的 Cost 是凸函数
- 参数 → 直线 → Cost 的完整链条

### Chapter 6：梯度下降工程化与非线性特征变换（核心章节！）

| 小节 | 主题 | 核心内容 |
|------|------|--------|
| **6.1** | Feature Scaling | Mean Normalization、Z-score 标准化、缩放前后等高线对比 |
| **6.2** | Convergence Check | 绘制 J(θ) vs 迭代曲线、梯度检查、早停条件 |
| **6.3** | Learning Rate Tuning | 学习率对数扫描、太小/太大/适中的现象、选择最优 α |
| **6.4** | Feature Engineering | 数值变换（log/sqrt）、交互项、分箱、特征组合 |
| **6.5** | Polynomial Regression | 高阶多项式 x²/x³、拟合非线性曲线、过拟合风险、阶数选择 |
| **6.6** | Advanced Diagnostics | Train/Val/Test 三条曲线、偏差方差分析、五种诊断场景、完整工程流程 |

**核心要点：**
- 特征缩放**必须做**：缩放前等高线椭圆化，缩放后接近圆形，收敛快 10-100 倍
- 收敛诊断三部曲：画损失曲线 → 梯度检查 → 学习率调整
- 学习率调优用**对数尺度**：$10^{-4}$ 到 $10^{0}$，不要单点试
- 特征工程与多项式的核心：把**非线性关系变成线性**
- 过拟合与欠拟合通过 **Train/Val 间隌** 诊断
- 完整流程：缩放 → 搜索超参 → 训练 → 监控 → 诊断 → 调整 → 评估

## 🛠️ 文件说明

每个小节都包含：
- **notes.md**：详细的学习笔记
  - 中文讲解 + 英文专业术语
  - 公式、表格、关键要点
  
- **code.ipynb**：可交互的 Jupyter Notebook
  - 完整的示例代码
  - 可视化图表
  - 实验与验证

## 📊 可视化资源

Chapter 3 包含多个可视化图表帮助理解：

- `3.1_parameter_effect.png` - 参数对直线的影响
- `3.3_cost_function_comparison.png` - 不同参数的 Cost 对比
- `3.4_cost_convexity.png` - Cost Function 的凸性（等高线 + 3D）
- `3.5_visualization_complete.png` - 完整的可视化分析（9 个子图）

## 🚀 快速开始

### 1. 克隆或下载项目
```bash
git clone https://github.com/beiweimd/ML-.git
cd ML-
```

### 2. 安装依赖
```bash
pip install -r requirements.txt
```

### 3. 打开 Jupyter Notebook
```bash
jupyter notebook
```

然后打开任意 `code.ipynb` 文件进行交互学习。

### 4. 阅读笔记
每个小节的 `notes.md` 都包含详细讲解和核心要点总结。

## 📝 学习路径推荐

1. **第一步**：阅读各小节的 `notes.md`，理解概念
2. **第二步**：在 Jupyter Notebook 中运行代码，观察输出
3. **第三步**：修改参数，实验不同的效果
4. **第四步**：查看可视化图表，加深理解
5. **第五步**：在自己的数据上实践这些方法

## 💡 关键概念速记

### Chapter 2
- **Supervised**：有标签 → Classification/Regression
- **Unsupervised**：无标签 → Clustering/Dimensionality Reduction/Anomaly Detection
- **Overfitting**：训练好但测试差
- **Evaluation**：Precision/Recall/F1（分类）、MAE/MSE/R²（回归）

### Chapter 3
- **Model**：$\hat{y} = \mathbf{w}^\top \mathbf{x} + b$
- **Cost**：$J(\mathbf{w},b) = \frac{1}{2m}\sum(\hat{y} - y)^2$
- **Training** = minimize Cost Function
- **Convexity**：保证唯一的全局最小值

## 📚 后续章节预告

- **Chapter 4**：Gradient Descent —— 如何自动找最低点
- **Chapter 5**：多项式回归与过拟合控制
- **Chapter 6**：Logistic Regression —— 分类任务
- **Chapter 7**：神经网络基础

## 📖 学习资源推荐

- 课程：Andrew Ng 的 Machine Learning Specialization（Coursera）
- 书籍：《统计学习方法》李航
- 工具：scikit-learn、NumPy、Matplotlib、Jupyter

## ✅ 完成进度

- [x] Chapter 2：机器学习基础概念（2.2 ~ 2.5）
- [x] Chapter 3：线性回归与成本函数（3.1 ~ 3.6）
- [x] Chapter 4：梯度下降实现（4.2 ~ 4.6）
- [x] Chapter 5：多特征与向量化（5.1 ~ 5.4）
- [x] **Chapter 6：梯度下降工程化与非线性特征** ✨ 新增
  - [x] 6.1 特征缩放（Feature Scaling）
  - [x] 6.2 梯度下降诊断（Convergence Check）
  - [x] 6.3 学习率调优（Learning Rate Tuning）
  - [x] 6.4 特征工程（Feature Engineering）
  - [x] 6.5 多项式回归（Polynomial Regression）
  - [x] 6.6 高级诊断（Advanced Diagnostics）
- [ ] Chapter 7+：后续高级内容（正则化、分类等）

## 🤝 贡献与反馈

如有改进建议或发现错误，欢迎通过 GitHub Issues 提出。

---

**最后更新**：2026 年 2 月 7 日

**总文件数**：30+ 个 Jupyter Notebooks + 30+ 个详细笔记（Chapter 2-6 完成）

祝学习愉快！🎓
