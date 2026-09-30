# 验证记录（2026-09-28）

使用 `D:\anaconda\envs\AI4Sci\python.exe`。精确环境见 `environment-tested.json`，JUnit 原始报告见 `../../dcm_pro/outputs/tests.xml`。

## 自动化检查

- 新库 **59 tests passed**，含慢速浓度收敛与各向异性 Darcy 收敛测试；最终该次运行无 warning。
- 原始 T4 压缩包的独立 runner **8 tests passed**。源文件保存在 `reference_legacy/`，未在其上修改求解算法。
- `pip install --no-build-isolation -e "MosicaFE_D[test]"` 成功，已安装到 AI4Sci。
- `pip wheel --no-deps --no-build-isolation MosicaFE_D` 成功，wheel 位于 `../../dcm_pro/outputs/dist/`。
- CPU DCM 测试覆盖 Adam/AdamW/SGD/LBFGS 三阶段、参数 warm start、网络种子、模型保存恢复、共享 trajectory ID。
- CUDA 训练测试通过；T4 DCM 的 CUDA/LBFGS 实际短程结果已保存。
- CM 和 DCM 分别验证断点续算与不中断计算一致，包括 lagged Darcy 更新周期与 DCM 网络状态。
- 普通 PINN 制造解、强各向异性、物理双井适配器均通过独立运行测试；不与 DCM 训练残差混用。

## Darcy 收敛（Example32，独立共同 t=1）

数据：`../../dcm_pro/outputs/flow_convergence/convergence.csv`。

| 网格 | n | 压力 L2 | 投影速度 L2 | 压力阶（本级） | 速度阶（本级） |
|---|---:|---:|---:|---:|---:|
| quad | 4 | 0.1566723 | 0.1636745 | — | — |
| quad | 8 | 0.0796977 | 0.0802159 | 0.975 | 1.029 |
| quad | 16 | 0.0400218 | 0.0400720 | 0.994 | 1.001 |
| T4 | 4 | 0.1623841 | 0.1767811 | — | — |
| T4 | 8 | 0.0821870 | 0.0845763 | 0.982 | 1.064 |
| T4 | 16 | 0.0412522 | 0.0416441 | 0.994 | 1.022 |

单元质量残差 L2 约 `1e-16 ~ 3e-15`。压力达到预期一阶；**指定五维投影未达到旋转速度二阶**，理由见 `MATHEMATICAL_NOTES.md`，该项不得标为验收通过。另一个速度 Jacobian 属于 `K grad(P2)` 的 Test2 各向异性制造解，其速度二阶与压力一阶自动测试通过。

## CM+VEM 浓度收敛

Example32，`T=0.02`，`dt=0.1*h_max²`，最后一步截断至准确终止时间。
数据：`../../dcm_pro/outputs/coupled_convergence/convergence.csv`。

| 网格 | n | 浓度 L2 | H1 半范误差 | L2 阶 | H1 阶 |
|---|---:|---:|---:|---:|---:|
| quad | 4 | 1.12363e-02 | 1.87405e-01 | — | — |
| quad | 8 | 2.88726e-03 | 9.46030e-02 | 1.960 | 0.986 |
| quad | 16 | 7.28420e-04 | 4.74156e-02 | 1.987 | 0.997 |
| T4 | 4 | 9.68912e-03 | 1.87796e-01 | — | — |
| T4 | 8 | 2.44011e-03 | 9.56203e-02 | 1.989 | 0.974 |
| T4 | 16 | 6.12617e-04 | 4.83267e-02 | 1.994 | 0.984 |

这些结果支持所测试短时间范围内的浓度 L2 二阶、H1 一阶。尚未完成所有网格家族到 n=64 的全时程收敛。

## 可运行实验资产

| 输出目录（均在 dcm_pro/outputs） | 验证内容 |
|---|---|
| `example32_*_cm_n4_s0` | 五类网格，T=0.02，场数据和网格/解图 |
| `example32_t4_cm` | T4 n=4，CM 参考 |
| `example32_t4_dcm_cuda` | T4 n=4，DCM，CUDA float64，LBFGS，T=0.02 |
| `contrast_bounded` | diag(1,1000)，T4，Dirichlet 浓度，含有界修正 |
| `channel_smoke` | 确定性离散井通道，两步 |
| `random_smoke` | 随机通道，两步，含实际随机场与单元渗透率数组 |
| `double_well_dcm_smoke` | CPU DCM 双井三阶段连通性；50 epoch 未充分训练 |
| `shared_trace_smoke` | CM 与 3 个 DCM seed 共用每步同一个速度/trajectory bundle |
| `pinn_smoke` | 3 个 seed 的普通 PINN 对照入口验证 |

CUDA T4 运行的浓度 L2 误差 `9.69816e-3`，同网格 CM 约 `9.68750e-3`。该次 DCM initial sync 损失 `1.91e-6`，其余主要阶段约 `1e-8 ~ 4e-9`，并非每个阶段都达到默认 `1e-10` 目标；各阶段 `target_met` 已完整保存。不能仅凭这一短程数值相近就宣称 DCM 与 CM 等价。

普通 PINN smoke 每个 seed 仅 10 epoch、DCM 每阶段 30 epoch；两者均未充分训练。这一对照只验证代码路径和统计输出，不支持 DCM 优于 PINN 的论文结论。

## 完整验收状态

安装、五类网格、代数恒等式、五维一致性、局部守恒、压力符号、标量 VEM、特征线、CPU/CUDA DCM、共享轨迹、mobility 更新、元数据和恢复机制均已有代码和测试证据。

**整体状态：可运行研究基础版本；不标为说明书全部 Definition of Done 完成。** 剩余项是投影空间与速度阶要求的修订、全规模/全时程收敛，以及公平预算下的 PINN 多种子统计。详细接续任务见上一级 `dcm_progress/HANDOFF.md`。


## 全时程与追踪容差补测

`example32_t4_T1_controlled` 已完成 n=4、dt=0.01、T=1 的 100 步计算。最终浓度 L2 误差 0.0422736，H1 半范误差 0.197516，Darcy 局部平衡残差约 7.87e-16。单个粗网格全时程成功不等于已完成 T=1 网格收敛研究。

初始探索采用 trace atol=1e-8/rtol=1e-5，在投影速度界面处出现大量子步，因此有意中止，保留 `example32_t4_T1/checkpoints/step_0000020.npz`。随后将容差显式加入 CLI/config，默认采用 atol=1e-6/rtol=1e-4；新默认值通过全部回归与重新运行的短程网格收敛。两组在 t=0.2 的最大节点浓度差为 3.21113e-4，数据见 `trace_tolerance_comparison.json`。该差异需要在更细网格研究时监控，不能把局部 ODE 容差直接当作全局浓度误差上界。

`double_well_cm` 完成 quad n=8、dt=0.005、T=0.05，最终浓度范围 [0,0.147174]，Darcy 局部平衡残差约 5.13e-17。
