# 📑 第 5 章内容导航索引

快速找到你需要的内容！

---

## 🔍 按学习阶段查找

### 初学者（刚开始）
- **"我什么都不知道，从哪开始？"**
  → 打开 [QUICK_START.md](QUICK_START.md) 的"推荐学习路线"部分

- **"我想快速体验一下"**
  → 直接运行 [5.2_vectorization_part1/code.ipynb](5.2_vectorization_part1/code.ipynb)
  → 看循环 vs 向量化的性能对比

- **"我想了解多特征是什么"**
  → 阅读 [5.1_multiple_features/notes.md](5.1_multiple_features/notes.md)
  → 然后运行 [5.1_multiple_features/code.ipynb](5.1_multiple_features/code.ipynb)

### 中级学员（已有基础）
- **"我想系统学习整个第 5 章"**
  → 按照 [README.md](README.md) 的"学习路线建议"依次完成

- **"我想深入理解向量化"**
  → 阅读 [5.2_vectorization_part1/notes.md](5.2_vectorization_part1/notes.md)
  → 然后 [5.3_vectorization_part2/notes.md](5.3_vectorization_part2/notes.md)
  → 运行对应的 code.ipynb

- **"我想学完整的训练流程"**
  → 阅读 [5.4_multivariate_linear_regression/notes.md](5.4_multivariate_linear_regression/notes.md)
  → 运行 [5.4_multivariate_linear_regression/code.ipynb](5.4_multivariate_linear_regression/code.ipynb)

### 高级学员（深度掌握）
- **"我想验证自己的理解"**
  → 完成 [QUICK_START.md](QUICK_START.md) 中的学习成果检验清单

- **"我想看所有公式和推导"**
  → 参考 [GENERATION_LOG.md](GENERATION_LOG.md) 的"核心公式速查表"

- **"我想对标行业标准"**
  → 参考 [README.md](README.md) 的"为什么第 5 章很重要"部分

---

## 🎯 按内容主题查找

### 📐 多特征模型
| 主题 | 理论讲义 | 代码实现 |
|------|--------|--------|
| 多特征线性回归模型 | [5.1 notes](5.1_multiple_features/notes.md) | [5.1 code](5.1_multiple_features/code.ipynb) |
| 数学形式 | [5.1 notes](5.1_multiple_features/notes.md) L14-30 | - |
| 特征量纲差异的影响 | [5.1 notes](5.1_multiple_features/notes.md) L75-110 | [5.1 code](5.1_multiple_features/code.ipynb) |

### ⚡ 向量化
| 主题 | 理论讲义 | 代码实现 |
|------|--------|--------|
| 向量化预测 | [5.2 notes](5.2_vectorization_part1/notes.md) | [5.2 code](5.2_vectorization_part1/code.ipynb) |
| 性能对比 | [5.2 notes](5.2_vectorization_part1/notes.md) L60-80 | [5.2 code](5.2_vectorization_part1/code.ipynb) |
| 维度检查 | [5.2 notes](5.2_vectorization_part1/notes.md) L90-120 | [5.2 code](5.2_vectorization_part1/code.ipynb) |
| 向量化梯度 | [5.3 notes](5.3_vectorization_part2/notes.md) | [5.3 code](5.3_vectorization_part2/code.ipynb) |

### 🔢 梯度计算
| 主题 | 理论讲义 | 代码实现 |
|------|--------|--------|
| 梯度公式推导 | [5.3 notes](5.3_vectorization_part2/notes.md) L20-50 | - |
| 非向量化梯度 | [5.3 notes](5.3_vectorization_part2/notes.md) L70-110 | [5.3 code](5.3_vectorization_part2/code.ipynb) |
| 向量化梯度 | [5.3 notes](5.3_vectorization_part2/notes.md) L120-150 | [5.3 code](5.3_vectorization_part2/code.ipynb) |
| 常见错误 | [5.3 notes](5.3_vectorization_part2/notes.md) L200-240 | - |

### 🎛️ 超参数调优
| 主题 | 理论讲义 | 代码实现 |
|------|--------|--------|
| 特征缩放 | [5.4 notes](5.4_multivariate_linear_regression/notes.md) L35-80 | [5.4 code](5.4_multivariate_linear_regression/code.ipynb) Step 2 |
| 学习率选择 | [5.4 notes](5.4_multivariate_linear_regression/notes.md) L150-200 | [5.4 code](5.4_multivariate_linear_regression/code.ipynb) Step 5 |
| 损失监控 | [5.4 notes](5.4_multivariate_linear_regression/notes.md) L220-280 | [5.4 code](5.4_multivariate_linear_regression/code.ipynb) Step 8 |

### 💻 完整流程
| 主题 | 资源 |
|------|------|
| 9 步完整训练流程 | [5.4 notes](5.4_multivariate_linear_regression/notes.md) |
| 端到端代码示例 | [5.4 code](5.4_multivariate_linear_regression/code.ipynb) |
| 快速参考 | [QUICK_START.md](QUICK_START.md) 的"最重要的 3 个代码片段" |

---

## ❓ 按常见问题查找

### "为什么...?" 系列问题

**为什么要缩放特征？**
- 理论: [5.1 notes](5.1_multiple_features/notes.md) L75-110
- 案例: [5.4 code](5.4_multivariate_linear_regression/code.ipynb) Step 2
- 快速答: [QUICK_START.md](QUICK_START.md) 的 FAQ Q1

**为什么向量化快？**
- 理论: [5.2 notes](5.2_vectorization_part1/notes.md) L130-180
- 实证: [5.2 code](5.2_vectorization_part1/code.ipynb) 性能对比
- 快速答: [QUICK_START.md](QUICK_START.md) 的 FAQ Q2

**为什么梯度方向有时反？**
- 理论: [5.3 notes](5.3_vectorization_part2/notes.md) L200-210
- 实例: [5.3 notes](5.3_vectorization_part2/notes.md) L210-220
- 快速答: [README.md](README.md) 的 FAQ

**为什么学习率那么重要？**
- 理论: [5.4 notes](5.4_multivariate_linear_regression/notes.md) L140-180
- 实证: [5.4 code](5.4_multivariate_linear_regression/code.ipynb) Step 5
- 快速答: [QUICK_START.md](QUICK_START.md) 的 FAQ Q3

---

## 📊 按数据类型查找

### 🔢 数学公式
所有公式都在各章的 notes.md 中，LaTeX 格式。

| 公式名称 | 位置 |
|---------|------|
| 多特征预测 | [5.1 notes](5.1_multiple_features/notes.md) L30-35 |
| 标准化 | [5.1 notes](5.1_multiple_features/notes.md) L95-102 |
| 向量化预测 | [5.2 notes](5.2_vectorization_part1/notes.md) L50-60 |
| MSE 损失 | [5.3 notes](5.3_vectorization_part2/notes.md) L15-20 |
| 权重梯度 | [5.3 notes](5.3_vectorization_part2/notes.md) L25-30 |
| 偏置梯度 | [5.3 notes](5.3_vectorization_part2/notes.md) L32-35 |

**快速查所有公式** → [GENERATION_LOG.md](GENERATION_LOG.md) 的"核心公式速查表"

### 💻 代码片段
所有关键代码都在 code.ipynb 中，有中文注释。

| 代码功能 | 位置 |
|---------|------|
| 向量化预测 | [5.2 code](5.2_vectorization_part1/code.ipynb) 或 [QUICK_START.md](QUICK_START.md) L90-92 |
| 向量化梯度 | [5.3 code](5.3_vectorization_part2/code.ipynb) 或 [QUICK_START.md](QUICK_START.md) L104-108 |
| 完整训练 | [5.4 code](5.4_multivariate_linear_regression/code.ipynb) 或 [QUICK_START.md](QUICK_START.md) L120-140 |

**快速查所有代码** → [QUICK_START.md](QUICK_START.md) 的"最重要的 3 个代码片段"

### 📈 图表与可视化
| 可视化 | 文件 | 说明 |
|-------|------|------|
| 3D 回归平面 | [5.1 code](5.1_multiple_features/code.ipynb) | 二维特征的三维拟合 |
| 性能对比曲线 | [5.2 code](5.2_vectorization_part1/code.ipynb) | 向量化的加速效果 |
| Loss 收敛曲线 | [5.3 code](5.3_vectorization_part2/code.ipynb) | 梯度下降的收敛过程 |
| 学习率对比 | [5.4 code](5.4_multivariate_linear_regression/code.ipynb) | 不同 alpha 的效果 |
| 参数演变 | [5.4 code](5.4_multivariate_linear_regression/code.ipynb) | 权重随迭代变化 |

---

## 📚 按难度等级查找

### ⭐ 入门级（理解基本概念）
1. 阅读 [QUICK_START.md](QUICK_START.md) 的"5 分钟快速概览"
2. 运行 [5.1 code](5.1_multiple_features/code.ipynb)
3. 阅读 [5.1 notes](5.1_multiple_features/notes.md)

**预计时间：30 分钟**

### ⭐⭐ 中级（掌握核心技能）
1. 完成入门级
2. 运行 [5.2 code](5.2_vectorization_part1/code.ipynb) + 阅读 notes
3. 运行 [5.4 code](5.4_multivariate_linear_regression/code.ipynb) + 阅读 notes

**预计时间：1.5 小时**

### ⭐⭐⭐ 高级（深入理解原理）
1. 完成中级
2. 阅读 [5.3 notes](5.3_vectorization_part2/notes.md) 的推导部分
3. 运行 [5.3 code](5.3_vectorization_part2/code.ipynb) 的所有单元
4. 完成 [QUICK_START.md](QUICK_START.md) 的学习检验清单

**预计时间：3 小时**

### ⭐⭐⭐⭐ 专家级（掌握工程细节）
1. 完成高级
2. 手推所有公式，对照代码验证
3. 用自己的数据运行完整的 5.4 流程
4. 修改代码，进行各种实验

**预计时间：5+ 小时**

---

## 🚀 按使用场景查找

### 场景 1：准备考试或面试
- 必读: [README.md](README.md) 的 FAQ 部分
- 必读: [GENERATION_LOG.md](GENERATION_LOG.md) 的"核心公式速查表"
- 可选: 所有 notes.md 的推导部分
- 推荐: [QUICK_START.md](QUICK_START.md) 的检验清单

### 场景 2：进行项目开发
- 必读: [5.4 notes](5.4_multivariate_linear_regression/notes.md) 的 9 步流程
- 直接用: [5.4 code](5.4_multivariate_linear_regression/code.ipynb) 的代码模板
- 参考: [QUICK_START.md](QUICK_START.md) 的 3 个关键代码片段

### 场景 3：教别人
- 推荐: [QUICK_START.md](QUICK_START.md) 的学习路线
- 展示: [5.2 code](5.2_vectorization_part1/code.ipynb) 的性能对比（最震撼！）
- 讲解: [5.1 notes](5.1_multiple_features/notes.md) + [5.1 code](5.1_multiple_features/code.ipynb)
- 深化: [5.4 notes](5.4_multivariate_linear_regression/notes.md) 的完整流程

### 场景 4：自己学习
- 跟随: [README.md](README.md) 的学习路线
- 动手: 依次运行 4 个 code.ipynb
- 巩固: 完成 [QUICK_START.md](QUICK_START.md) 的检验清单

---

## 📖 按学习资源类型查找

### 理论讲义（notes.md）
- [5.1 多类特征](5.1_multiple_features/notes.md)
- [5.2 向量化 Part 1](5.2_vectorization_part1/notes.md)
- [5.3 向量化 Part 2](5.3_vectorization_part2/notes.md)
- [5.4 多元线性回归](5.4_multivariate_linear_regression/notes.md)

### 代码实现（code.ipynb）
- [5.1 多特征预测](5.1_multiple_features/code.ipynb)
- [5.2 向量化性能对比](5.2_vectorization_part1/code.ipynb)
- [5.3 向量化梯度完整演示](5.3_vectorization_part2/code.ipynb)
- [5.4 完整训练流程](5.4_multivariate_linear_regression/code.ipynb)

### 导航文档
- [README.md](README.md) - 全章概览 + 学习路线
- [QUICK_START.md](QUICK_START.md) - 快速入门 + 常见问题
- [GENERATION_LOG.md](GENERATION_LOG.md) - 详细索引 + 公式速查
- [COMPLETION_REPORT.md](COMPLETION_REPORT.md) - 生成报告 + 统计信息

---

## ⚡ 5 秒快速链接

- **我很忙，给我最关键的 3 个代码片段**
  → [QUICK_START.md](QUICK_START.md) L70-140

- **给我所有的公式**
  → [GENERATION_LOG.md](GENERATION_LOG.md) L180-200

- **我想看哪个文件最重要**
  → [COMPLETION_REPORT.md](COMPLETION_REPORT.md) L40-60

- **我想知道怎么学最高效**
  → [README.md](README.md) L70-120

- **我想看完整的训练代码**
  → [5.4_multivariate_linear_regression/code.ipynb](5.4_multivariate_linear_regression/code.ipynb)

---

**提示：** 用 Ctrl+F 搜索关键词，快速定位内容！
