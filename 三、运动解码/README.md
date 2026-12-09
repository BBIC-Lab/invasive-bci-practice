# 三、运动解码

本实验使用神经活动预测光标速度，完成数据预处理、模型训练和结果比较。

## 环境与运行

使用 `bci-practice` 环境，安装方法见[环境配置](../README.md#环境配置)。

在 Notebook 编辑器中选择已安装依赖的 Python 环境，工作目录设为本目录。各文件按单元顺序运行：

1. [数据预处理](第一步：预处理Sabes数据集.ipynb)：读取原始记录，生成神经特征和运动数据。
2. 训练六种模型：[KF](第二步：运行KF解码器.ipynb)、[DyEnsemble](第三步：运行DyEnsemble解码器.ipynb)、[RNN](第四步：运行RNN解码器.ipynb)、[Transformer](第五步：运行Transformer解码器.ipynb)、[RWKV](第六步：运行RWKV解码器.ipynb)、[StateMoE](第七步：运行StateMoE解码器.ipynb)。
3. [比较模型性能](第八步：比较不同模型的性能.ipynb)：读取六种模型的预测结果，生成指标和比较图。

预处理生成 `data/sabes_data/indy_20170124_01.pkl`，各模型的参数和预测结果保存在 `results/` 下。第八步将比较指标写入 `results/comparison.json`，图片保存到 `figures/`。

## 实验目标与数据

实验目标是学习神经信号与运动数据的对齐，掌握解码器的训练与使用，并比较预测效果。

数据来自 [Sabes Lab 公开数据集](https://zenodo.org/records/3854034) [7]，使用 `indy_20170124_01.mat` 会话。受试猴执行随机目标追踪任务，数据同步记录神经发放与光标位置。

本仓库未附带第三章的 MAT 和 PKL 数据。请从上述公开数据集下载 `indy_20170124_01.mat`，在本章目录下创建 `data/sabes_data/` 并将文件放入，然后运行第一步预处理 Notebook，生成 `indy_20170124_01.pkl`。原始数据采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，使用时需保留署名和许可；PKL 为本项目分箱、计算运动特征后的版本。

预处理按 100 ms 分箱计算神经发放率，并由光标位置计算运动特征，用于预测 X、Y 两个方向的速度。

## 方法说明

| 方法 | 基本思路 |
| --- | --- |
| KF [1] | 用线性状态空间模型描述运动状态及其与神经活动的关系，逐步预测并更新状态 |
| DyEnsemble [2] | 建立多个候选观测模型，随观测更新模型权重，并结合粒子滤波估计运动状态 |
| RNN [3] | 通过循环隐藏状态汇集近期神经活动，预测当前速度 |
| Transformer [4] | 用注意力机制组合时间窗内不同位置的神经特征 |
| RWKV [5] | 通过时间混合与通道混合提取序列特征，再预测速度 |
| StateMoE [6] | 先编码神经活动，再由门控选择部分专家，组合各专家的预测 |

评估采用 MSE、R² 和 CC：MSE 越小，预测误差越小；R² 越接近 1，拟合越好；CC 表示预测与真实速度的线性相关程度。

## 参考结果与解释

### 速度预测

第八步生成 `figures/velocity_predictions.png`，展示 X 方向速度，深灰实线为真实值，蓝色虚线为预测值。

![真实速度与六种模型的预测](figures/velocity_predictions.png)

曲线越贴近真实速度，说明模型越能跟随运动变化；速度峰值和转向附近可用于观察预测偏差。

### 六种模型的指标比较

第八步生成 `figures/decoder_comparison.png`，比较 MSE、R² 和 CC。

![六种模型的指标比较](figures/decoder_comparison.png)

| 模型 | MSE | R² | CC |
| --- | ---: | ---: | ---: |
| KF | 1681.28 | 0.5034 | 0.7217 |
| DyEnsemble | 1543.03 | 0.5520 | 0.7404 |
| RNN | 761.73 | 0.7688 | 0.8787 |
| Transformer | 1029.02 | 0.6934 | 0.8376 |
| RWKV | 564.16 | 0.8299 | 0.9131 |
| StateMoE | 572.63 | 0.8269 | 0.9115 |

这组参考结果中，RWKV 的 MSE 最低，R² 和 CC 最高，StateMoE 和 RNN 次之。

## 参考文献

1. Kalman, R. E. (1960). [A New Approach to Linear Filtering and Prediction Problems](https://doi.org/10.1115/1.3662552). *Journal of Basic Engineering*.
2. Qi, Y., Liu, B., Wang, Y., & Pan, G. (2019). [Dynamic Ensemble Modeling Approach to Nonstationary Neural Decoding in Brain-Computer Interfaces](https://papers.nips.cc/paper_files/paper/2019/hash/3f7bcd0b3ea822683bba8fc530f151bd-Abstract.html). *NeurIPS*.
3. Glaser, J. I., et al. (2020). [Machine Learning for Neural Decoding](https://doi.org/10.1523/ENEURO.0506-19.2020). *eNeuro*.
4. Vaswani, A., et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762). *NeurIPS*.
5. Peng, B., et al. (2023). [RWKV: Reinventing RNNs for the Transformer Era](https://aclanthology.org/2023.findings-emnlp.936/). *Findings of EMNLP*.
6. Wang, L., et al. (2026). [State-Dependent Neural Decoding of Complex Handwriting via Mixture of Experts With Recurrent Routing](https://doi.org/10.1109/TCDS.2025.3642409). *IEEE Transactions on Cognitive and Developmental Systems*.
7. O'Doherty, J. E., Cardoso, M. M. B., Makin, J. G., & Sabes, P. N. (2020). [Nonhuman Primate Reaching with Multichannel Sensorimotor Cortex Electrophysiology](https://doi.org/10.5281/zenodo.3854034) [数据集，2020-05-26版本]. Zenodo.
