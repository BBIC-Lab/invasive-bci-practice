# 侵入式脑机接口实践

四个课程项目，使用同一个 `bci-practice` 环境。

| 项目 | 内容 | 说明 |
| --- | --- | --- |
| 一、神经信号预处理与分析 | 锋电位、PSTH、ISI、滤波和频谱 | [运行说明](一、神经信号预处理与分析/README.md) |
| 二、序列相关性分析 | 序列相似性、相关性和方向性 | [运行说明](二、序列相关性分析/README.md) |
| 三、运动解码 | 预处理、六种解码器训练和结果比较 | [运行说明](三、运动解码/README.md) |
| 四、跨天稳定解码 | 同一真实数据上的CycleGAN、NoMAD、PDA、FDA | [运行说明](四、跨天稳定解码/README.md) |

## 环境配置

```bash
conda env create -f environment.yml
conda activate bci-practice
```

在 Notebook 编辑器中选择 `bci-practice` 环境。

涉及设备选择的 PyTorch 训练代码会自动检测 CUDA：可用时使用 GPU，否则使用 CPU，无需修改代码。CPU 训练耗时通常更长。

## 运行

四个项目可以分别学习。请选择感兴趣的项目，按照各自 README 中的数据准备和运行步骤开展实验；项目入口见上表。
