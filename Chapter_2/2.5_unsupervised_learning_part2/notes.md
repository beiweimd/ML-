# 2.5 Unsupervised Learning Part 2

## 为什么 Unsupervised 更"玄学"？

因为没有 **Label**，无法像 Supervised Learning 那样直接计算准确率。

Unsupervised 的评估方式多样且主观性强，需要结合多个角度。

## 评估方法

### 1. 业务解释
- 分出来的群体有没有实际意义？
- 能不能用于决策？
- 是否符合领域知识？

### 2. 结构指标

#### Silhouette Score（轮廓系数）
$$s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}$$
- $a(i)$：样本与同簇其他点的平均距离
- $b(i)$：样本与最近簇的平均距离
- 范围 [-1, 1]，越接近 1 越好
- 评估聚类紧凑性和分离度

#### Inertia（惯性）
- 所有点到其最近簇心的距离平方和
- 值越小越好，但需要与簇数平衡
- 不能单独用，要对比

### 3. 稳定性检验
- 换一批数据或改变随机种子，结果是否大体一致？
- 稳定的结果更可信

## Clustering 常见问题

### 问题 1：k 怎么定？

K-Means 需要提前指定簇个数 k，这是最大的挑战。

#### Elbow Method（肘部法则）
1. 尝试不同的 k 值（如 1-10）
2. 计算每个 k 对应的 Inertia
3. 画图观察曲线
4. 在"拐点"处选择 k（曲线变化变缓的位置）

```
      |
      |\___
Inertia|     \___
      |         \___
      |___________\___k
           ^
        拐点在这里
```

#### Silhouette Score 法
- 对各个 k 值计算平均 Silhouette Score
- 选择最大的那个 k
- 比 Elbow 更客观

#### 业务驱动
- 根据具体需求：需要几类用户、几档商品等
- 往往比纯算法指标更重要

### 问题 2：Clustering 结果不好？

常见原因和解决方案：

| 问题 | 原因 | 解决方案 |
|------|------|----------|
| 簇边界模糊 | 相似度不够明显 | 增加相关特征、改进特征工程 |
| 有噪声或异常值 | 极端值干扰聚类 | 异常检测与处理、鲁棒性方法 |
| 不同尺度特征 | 未做标准化 | **Standardization** |
| 簇形状不对 | 算法与数据不匹配 | 尝试 DBSCAN 等其他方法 |

## 数据预处理的重要性

### 为什么预处理对 Unsupervised 更关键？

Unsupervised 方法（尤其是基于距离的）对数据尺度、分布非常敏感。

### 必做的预处理步骤

#### 1. 处理缺失值
```
删除、均值填充、中位数填充、前向/后向填充
```

#### 2. 编码类别特征
```
独热编码（One-Hot Encoding）
目标编码（Target Encoding）
```

#### 3. **Standardization**（标准化）
$$x_{scaled} = \frac{x - \mu}{\sigma}$$
- 均值为 0，标准差为 1
- 对所有距离型算法（K-Means、KNN 等）至关重要

或 **Normalization**（归一化）
$$x_{scaled} = \frac{x - x_{min}}{x_{max} - x_{min}}$$
- 结果在 [0, 1]
- 保留相对差异

#### 4. 处理异常值
- 识别：箱线图、3-sigma 规则
- 处理：删除、上下限裁剪、Robust Scaling

#### 5. 特征选择
- 移除无关或冗余特征
- 使用方差、相关性分析

## 推荐工作流

### 从无到有的标准流程

```
1. 明确目标
   └─ Clustering / Dimensionality Reduction / Anomaly Detection？

2. 数据预处理
   └─ 缺失值 → 编码 → Standardization → 异常值处理

3. Baseline 方案（用最经典的）
   └─ Clustering：K-Means + PCA 可视化
   └─ Dimensionality Reduction：PCA
   └─ Anomaly Detection：Isolation Forest

4. 评估（多个角度）
   └─ 结构指标（Silhouette Score 等）
   └─ 可视化（PCA/t-SNE 投影）
   └─ 业务解释（结果有意义吗？）

5. 优化迭代
   └─ 尝试更强方法：DBSCAN、UMAP、Autoencoder
   └─ 特征工程改进
   └─ 超参数调优

6. 最终部署
   └─ 固定超参、保存模型
   └─ 监控实时表现
```

## 核心要点

✓ Unsupervised 没有标签，评估更主观  
✓ Silhouette Score 是常用的聚类质量指标  
✓ K-Means 的 k 值用 Elbow / Silhouette 法确定  
✓ **Standardization** 对 Unsupervised 很关键  
✓ 异常值、缺失值处理会显著影响聚类效果  
✓ 结合业务解释和数据指标进行最终判断  

## 代码实现

参见 [code.py](code.py)
