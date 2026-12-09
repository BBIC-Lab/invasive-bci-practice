# 四、跨天稳定解码

使用Mihili真实数据比较CycleGAN、NoMAD、PDA和FDA。

## 问题与实验目标

跨天记录中，神经活动的分布会变化，源日训练的解码器在目标日可能出现预测偏差。本实验用少量目标日trial适配模型，学习跨天对齐的训练流程，并比较四种方法预测光标速度的效果。

## 运行

使用[`bci-practice`环境](../README.md#环境配置)，依次运行：

1. [CycleGAN](Cycle-GAN/Cycle_GAN_demo.ipynb)
2. [NoMAD](NoMAD/NoMAD_demo.ipynb)
3. [PDA](PDA/PDA_demo.ipynb)
4. [FDA](FDA/FDA_demo.ipynb)
5. [比较四种方法](第五步：比较四种方法.ipynb)：汇总成绩并绘图。

前四份Notebook分别完成对应方法的源模型或预对齐训练、适配训练及预测保存，检测到可用的 CUDA GPU 时自动使用 GPU，否则使用 CPU。运行时会打印所选设备，CPU 训练耗时通常更长。

## 数据

源日为2014-02-03，目标日为2014-03-04。四种方法共用三个各含5条trial的适配子集，以及相同的41条测试trial。

本项目所需的预处理数据已随仓库提供：[20140203.npz](data/20140203.npz) 和 [20140304.npz](data/20140304.npz)，克隆仓库后即可使用。原始记录来自Ma等发布的 [Dryad数据集](https://doi.org/10.5061/dryad.cvdncjt7n) [5] 中的`Mihili_CO_2014.7z`。

本项目按50 ms分箱、100 ms平滑，并按`gocue_time`截取trial，以固定96个单元补齐通道。两份npz文件包含神经活动、速度、trial长度和80%/20%划分编号。

训练参数见[experiment.json](configs/experiment.json)，数据处理参数见[preprocessing.json](data/preprocessing.json)。各方法按配置训练，结束后保存最终权重并计算测试R²。

## 方法说明

| 方法 | 基本思路 |
| --- | --- |
| CycleGAN [1] | 学习源日与目标日神经活动之间的双向映射，用对抗损失和循环一致性约束完成对齐，再由源日解码器预测速度 |
| NoMAD [2] | 在源日训练LFADS潜在动力学模型，适配时固定主模型，更新输入对齐网络，使目标日活动符合已学到的动力学 |
| PDA [3] | 先用CycleGAN预对齐神经活动，再将潜变量划分为行为相关和域特异部分，联合训练速度预测、重建与域对齐目标 |
| FDA [4] | 在源日训练条件flow模型，适配时固定主模型并更新条件网络，通过MMD缩小源日与目标日潜变量的分布差异 |

## 主要结果与解释

模型和预测保存在`outputs/experiment/`的各方法子目录，汇总成绩写入`comparison.json`，图片保存到该实验目录的`figures/`。

以下为当前默认配置完整训练后的参考结果，R²取三个适配子集的均值和标准差；R²越接近1，速度预测越准确。

| 方法 | 平均R² | 标准差 |
| --- | ---: | ---: |
| CycleGAN | 0.1872 | 0.0412 |
| NoMAD | 0.2108 | 0.1746 |
| PDA | 0.4229 | 0.0235 |
| FDA | 0.4992 | 0.0234 |

![四种方法的R²比较](figures/method_comparison.png)

柱高表示平均R²，误差线表示标准差，散点对应各适配子集。在这三个子集中，FDA的平均R²最高，PDA次之；NoMAD的标准差最大，说明结果随适配trial的选择变化较大。

![真实速度与四种方法的预测](figures/velocity_comparison.png)

上图展示第一个适配子集下的X方向速度。实线为真实值，虚线为预测值，可观察各方法对速度峰值和变化趋势的跟随情况。运行第五份Notebook会在实验目录生成新的比较图。

## 参考文献

1. **CycleGAN**：Ma, X., et al. (2023). [Using adversarial networks to extend brain computer interface decoding accuracy over time](https://doi.org/10.7554/eLife.84296). *eLife*.
2. **NoMAD**：Karpowicz, B. M., et al. (2025). [Stabilizing brain-computer interfaces through alignment of latent dynamics](https://doi.org/10.1038/s41467-025-59652-y). *Nature Communications*.
3. **PDA**：Wang, P., Qi, Y., & Pan, G. (2025). [Partial Domain Adaptation for Stable Neural Decoding in Disentangled Latent Subspaces](https://doi.org/10.1109/TBME.2025.3577222). *IEEE Transactions on Biomedical Engineering*.
4. **FDA**：Wang, P., Qi, Y., Wang, Y., & Pan, G. (2025). [Flow Matching for Few-Trial Neural Adaptation with Stable Latent Dynamics](https://openreview.net/forum?id=nKJEAQ6JCY). *ICML*.
5. Ma, X., et al. (2023). [Using adversarial networks to extend brain computer interface decoding accuracy over time](https://doi.org/10.5061/dryad.cvdncjt7n) [数据集]. Dryad.
