# 验证记录（2026-09-30，0.2.1）

本次按用户最新要求验收：**Darcy 速度 L2 二阶、压力 L2 一阶；浓度离散和误差逻辑正确、DCM 算例正常运行，不要求浓度收敛阶。** 浓度高阶、大规模网格研究和 PINN 优越性统计不作为本次开发完成条件。

环境：`D:/anaconda/envs/AI4Sci/python.exe`。机器可读汇总：`../../dcm_pro/outputs/validation_summary.json`；完整日志：`../../dcm_pro/outputs/release_20260930/acceptance.log`。

## 自动化测试

145 项测试通过（`../../dcm_pro/outputs/tests.xml`）。覆盖五类网格、完整仿射再现、各向异性 Darcy、浓度常数/线性再现、源项和边界、CM/DCM 三阶段、CPU/CUDA、训练早停、检查点原子提交与损坏拒绝、恢复一致性。

浓度测试在非单位矩形上加入仿射扰动，用解析积分独立核对 L2、相对 L2、H1 半范及节点最大误差，并验证浓度时间与 lagged Darcy 时间分开处理。旧浓度阶数断言由这些逻辑测试取代。

保存场验证还检查训练阶段、时间步连续性、有限值和范围、最终历史与快照一致性、误差非负及从实际网格/浓度重新积分的一致性、文件哈希、恢复与不中断参考的浓度/网络差异。

## Darcy 收敛

本次重新运行默认增强元素、Example32、共同 t=1，n=8/16/32。原始表：`../../dcm_pro/outputs/darcy_convergence/convergence.csv`。以下由最后两个网格的原始误差和实际 h 重新计算，不信任预存的 rate 列。

| 网格 | 速度 L2 阶 | 压力 L2 阶 |
|---|---:|---:|
| 四边形 | 2.040363 | 0.998436 |
| 三角形 | 1.995746 | 0.998697 |
| 五边形 | 2.005802 | 0.999050 |
| 六边形 | 2.012852 | 0.998588 |
| 非凸 T4 | 1.982011 | 0.998438 |

最大局部平衡残差 L2 为 `1.32e-14`。五类网格均通过速度 `(1.6,2.4)` 和压力 `(0.8,1.3)` 的验收窗口。原五维元素保留为显式研究选项，不承诺旋转速度二阶。

## DCM 运行证据

`../../dcm_pro/outputs/dcm_release_validation` 的 16 个已有用例全部通过本轮增强后的文件、误差和状态复核：三种子、Tests1–5、CUDA、默认配置、五类网格、随机通道恢复，以及 Example32 T=1 / Test5 T=0.1 两个 100 步用例。复核记录为该目录的 `verification.json`；保留原运行 `summary.json`，不把旧运行冒充本轮重训。

本轮另重新运行 Example32 和随机通道恢复链，两项均通过，保存于 `../../dcm_pro/outputs/release_20260930/dcm`。恢复链自行生成不中断参考，再运行前半段并恢复后半段；浓度与网络最大差异均为 0。0.2.1 wheel 已成功构建，位于 `../../dcm_pro/outputs/dist`。

| 已有长时程 | 步数 | 最终浓度范围 | 最大 Darcy 平衡残差 |
|---|---:|---:|---:|
| Example32，T=1 | 100 | [0.211805, 0.663149] | 8.78e-16 |
| 随机通道 Test5，T=0.1 | 100 | [0, 0.583696] | 1.73e-17 |

稳定执行不代表每个神经训练阶段达到最严格 MSE 目标；`target_met` 和 `fully_trained` 如实保留。验证不要求所有阶段充分训练，也不据此声称 DCM 优于 PINN。质量修正保持 M 质量，特征线离散不承诺全局物理质量严格守恒；Dirichlet 边界反力导致的存储残差单独记录。

## 复现

```powershell
& D:/anaconda/envs/AI4Sci/python.exe dcm_pro/run_validation.py --suite extended
# 已有 DCM 数据时复核文件与场，省去重复训练：
& D:/anaconda/envs/AI4Sci/python.exe dcm_pro/run_validation.py --suite extended --verify-existing-dcm
# 只读取正式结果重新汇总：
& D:/anaconda/envs/AI4Sci/python.exe dcm_pro/verify_validation.py --extended
```

一键入口先将状态置为 running，任何子步骤失败立即停止并返回非零码，防止旧成功报告被误认作新验收。最终以汇总中的 status 为准。历史结果和 2026-09-28 报告保留，不再代表当前方法或验收约定。
