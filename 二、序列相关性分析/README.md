# 二、序列相关性分析

本实验用仿真数据比较锋电位序列的相似性，以及通道间的相关性与影响方向。

## 环境与运行

使用 `bci-practice` 环境，安装方法见[环境配置](../README.md#环境配置)。

在 Notebook 编辑器中选择已安装依赖的 Python 环境，工作目录设为本目录，按以下顺序运行各文件的全部单元：

1. [第一步-锋电位相关性分析.ipynb](第一步-锋电位相关性分析.ipynb)：比较不同锋电位序列的相似性。
2. [第二步-场电位相关性分析.ipynb](第二步-场电位相关性分析.ipynb)：比较相关性与方向性分析结果。

运行生成的图片保存在 `generated_figures/` 中。

## 实验目标与数据

实验关注两个问题：发放数量和时间变化会怎样影响相似度；已知通道间的连接关系时，不同分析方法会检出什么、漏掉什么。

数据均由 Notebook 生成，无需下载。锋电位部分先生成一段 1 s 的参考序列，再构造时间抖动、整体平移、随机删去部分脉冲和独立生成的序列。场电位部分使用五变量仿真系统，每个通道保留 2000 个采样点，预设线性、非线性和双向连接。

## 方法说明

### 锋电位序列相似性

计数核比较脉冲总数；分箱核将时间划分为小区间，比较各区间的脉冲数量。线性泛函核根据脉冲之间的时间差计算相似度，Schoenberg 核则在此基础上将距离转换为相似度。锋电位序列的核表示见文献 [1]。

### 通道间的相关与方向性

Pearson 相关系数描述两个通道的线性相关程度。Granger 分析 [2] 考察加入另一通道的历史信息后，能否改善对当前通道的预测；本例的 RNN-Granger 用 LSTM [3] 分别训练这两种预测模型，以留出数据上的误差比计算预测增益。传递熵 [4] 衡量另一通道的历史信息能提供多少额外预测信息。

RNN-Granger 按时间顺序使用前 80% 的窗口训练、后 20% 留出评估，标准化参数只由训练段计算。

## 主要结果与解释

### 发放总数相同，时间结构仍可能不同

| 计数核 | 线性分箱核 |
| --- | --- |
| ![计数核相似度矩阵](generated_figures/step1_spike/计数核_similarity_matrix.png) | ![线性分箱核相似度矩阵](generated_figures/step1_spike/线性分箱核_similarity_matrix.png) |

本次运行中，参考序列整体平移 5 ms 后，计数核给出的相似度仍为 1，线性分箱核的相似度降为 0.64。计数核没有反映出这次时间变化，分箱核则能反映脉冲在时间区间中的重新分布。因此，分析时需要先明确关注发放数量还是时间结构。

### 用预设连接检查结果

![仿真系统的预设连接关系](generated_figures/step2_field/ground_truth_connectivity.png)

矩阵的行表示源通道，列表示目标通道。系统预设了 5 条连接：x1→x2、x1→x3、x1→x4，以及 x4 与 x5 之间的双向连接。其中 x1→x2 和 x1→x4 包含非线性关系。检测结果可以与这张图对照，区分正确检出、误报和漏报。

### 检出更多连接，也可能增加误报

![不同分析方法的检测结果比较](generated_figures/step2_field/method_performance_comparison.png)

精确率表示检出的连接中有多少正确，召回率表示预设连接中有多少被检出，F1 综合这两项指标。本次运行中，线性 Granger 检出 3 条真实连接，误报 3 条、漏报 2 条；RNN-Granger 检出 4 条真实连接，误报 4 条、漏报 1 条。后者减少了漏报，同时也增加了误报。

Pearson 相关矩阵是对称的；Granger、RNN-Granger 和传递熵的结果区分源通道与目标通道。

以上数值和图片来自默认参数运行。

## 参考文献

1. Paiva, A. R. C., Park, I. M., & Príncipe, J. C. (2009). [A reproducing kernel Hilbert space framework for spike train signal processing](https://doi.org/10.1162/neco.2008.09-07-614). *Neural Computation*.
2. Granger, C. W. J. (1969). [Investigating Causal Relations by Econometric Models and Cross-spectral Methods](https://doi.org/10.2307/1912791). *Econometrica*.
3. Hochreiter, S., & Schmidhuber, J. (1997). [Long Short-Term Memory](https://doi.org/10.1162/neco.1997.9.8.1735). *Neural Computation*.
4. Schreiber, T. (2000). [Measuring Information Transfer](https://doi.org/10.1103/PhysRevLett.85.461). *Physical Review Letters*.
