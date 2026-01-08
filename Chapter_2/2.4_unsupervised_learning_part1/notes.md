# 2.4 Unsupervised Learning Part 1

## 核心概念

**Unsupervised Learning** 是指：只有 **Features（X）**，没有 **Label（y）**。

目标不是"答题"，而是从数据中发现隐藏的结构、规律和模式。

> 简单理解：没有"标准答案"，需要从数据本身挖掘信息。

## 三大主要任务类型

### 1. Clustering（聚类）

把相似的样本分组到一起。

#### K-Means
- 最经典的聚类算法
- 适合"圆团状"的簇
- 需要预先定义 k（簇个数）
- 计算速度快

#### Hierarchical Clustering
- 产生树状聚类结构
- 可以在不同粒度观察结果

#### DBSCAN
- 能识别任意形状的簇
- 能将离群点识别为噪声
- 不需要预先指定簇个数

#### 应用场景
- 用户画像分群
- 商品分类
- 文本主题初步分组
- 客户分层

### 2. Dimensionality Reduction（降维）

将高维数据压缩到低维，保留主要信息。

#### PCA（Principal Component Analysis）
- 线性降维方法
- 计算快，结果可解释
- 寻找方差最大的方向

#### t-SNE / UMAP
- 非线性降维
- 适合可视化（降到 2D/3D）
- 保留局部结构
- 注意：不要用它做严格的"定量分析"

#### 应用场景
- 将 100+ 维特征压到 2 维可视化
- 加速后续机器学习
- 探索数据内部结构

### 3. Anomaly Detection（异常检测）

找出"很不像其他点"的样本。

#### 常见方法
- **基于距离/密度**：IsolationForest、LOF
- **基于重构误差**：Autoencoder 等深度学习方法
- **统计方法**：基于正态分布假设

#### 应用场景
- 设备故障预警
- 交易欺诈检测
- 网络入侵检测
- 质量控制

## 核心对比：Supervised vs Unsupervised

| 维度 | Supervised | Unsupervised |
|------|-----------|--------------|
| 数据 | 有 Label | 无 Label |
| 目标 | 学习映射 X→y | 发现结构 |
| 评估 | 直接对比 Label | 通常用指标或业务解释 |
| 常见任务 | Classification / Regression | Clustering / Dimensionality Reduction / Anomaly Detection |

## 核心要点

✓ Unsupervised 没有标签数据  
✓ 三大任务：Clustering、Dimensionality Reduction、Anomaly Detection  
✓ Clustering 最常见的是 K-Means  
✓ PCA 是经典的降维方法  
✓ 数据预处理对 Unsupervised 影响更大  

## 代码实现

参见 [code.py](code.py)
