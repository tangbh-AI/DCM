# dcm_pro 实验程序

`outputs/` 是运行产物目录，不是源码或首次运行必需的数据。停止相关计算后，如果不再需要历史结果，可以删除其内容；新计算会自动创建所需目录。删除会丢失数值场、图表、训练权重、检查点和验收记录：`--resume`、`plot_saved.py`、`--verify-existing-dcm` 等需要对应旧文件的功能将无法使用，必须重新计算。需要保留研究结果时，请备份整个运行子目录（检查点索引依赖同目录中的状态/网络文件）。`outputs/progress` 主要是进度索引和报告，不是源码及结果的完整备份。

使用 `D:/anaconda/envs/AI4Sci/python.exe`。库说明见 [MosicaFE_D](../MosicaFE_D/README.md)。

0.2 默认完整仿射增强 mVEM；`--element five-mode` 运行原五维实验核。

- `run_simulation.py`：CM/DCM，物理算例、检查点恢复与图形输出。
- `run_convergence.py`：网格收敛，`dt=dt_factor*h_max²`，Darcy 误差统一时刻。
- `compare_cm_dcm.py`：相同 Darcy/trajectory 对象的三种子表示诊断。
- `compare_pinn.py --matched-budget`：用 DCM solve 实际耗时作为 PINN 训练预算，同时保留 epoch 上限。
- `plot_saved.py`：从保存的五维或六维场重绘。
- `validate_dcm.py`：三种子、物理模型、CUDA、默认参数与随机通道恢复检查，可用 `--cases` 选择。
- `verify_validation.py`：从 Darcy 收敛 CSV、JUnit 和 DCM 保存场重算验收，不要求浓度阶数。
- `run_validation.py --suite extended`：一键执行测试、Darcy 收敛、16 个 DCM 用例及最终验收；加 `--verify-existing-dcm` 可复核已有 DCM 文件，避免重训。
- `save_progress.py`：刷新上一级 dcm_progress 记录。

当前 Darcy 验收表：`outputs/darcy_convergence/convergence.csv`（n=8/16/32，t=1）。DCM 验收在 `outputs/dcm_release_validation`；浓度检查逻辑、有限值、范围、快照、误差计算和恢复一致性，不要求阶数。历史收敛表保留供研究比较。

其他 `enhanced_*` 目录保存本轮物理、CUDA DCM、共享轨迹和 PINN 预算结果。旧目录保留为历史资产，不代表当前默认算法。任何未达训练目标的神经结果都不能视为充分训练。
