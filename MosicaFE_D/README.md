# MosicaFE_D

源码直接位于本目录：`__init__.py`、`core/`、`elements/`、`solvers/` 等，不再使用 `src/`。导入方式保持 `from MosicaFE_D import ...`。从工作区根目录可直接导入；其他工作目录使用下面的可编辑安装命令。迁移前已安装的环境需要重新执行安装；已启动的 Python/PyCharm 控制台需要重启。

打包范围在 `pyproject.toml` 的 `tool.setuptools.packages` 中显式列出，避免把测试和历史参考代码装入库；新增子包时需同步更新此列表。

源码直接位于本目录：`__init__.py`、`core/`、`elements/`、`solvers/` 等，不再使用 `src/`。导入方式保持 `from MosicaFE_D import ...`。从工作区根目录可直接导入；其他工作目录使用下面的可编辑安装命令。迁移前已安装的环境需要重新执行安装；已启动的 Python/PyCharm 控制台需要重启。

打包范围在 `pyproject.toml` 的 `tool.setuptools.packages` 中显式列出，避免把测试和历史参考代码装入库；新增子包时需同步更新此列表。

二维 Darcy 混溶驱动 Python 库：mVEM + CM/DCM + conforming VEM。

**默认按用户指定的 `D:/code/vem_tang_hexagon_T3` 方法采用六维完整仿射速度投影。** 当前验收目标（2026-09-30）：Darcy 速度 L2 二阶、P0 压力 L2 一阶；浓度只要求离散与误差计算逻辑正确、DCM 稳定运行，不要求浓度收敛阶。原五维方法仍可显式选择。实测结果与适用范围见 [验证报告](docs/VALIDATION.md)。

## 安装和测试

本机使用指定的 AI4Sci 环境：

```powershell
& D:/anaconda/envs/AI4Sci/python.exe -m pip install --no-build-isolation -e "./MosicaFE_D[test,dcm]"
& D:/anaconda/envs/AI4Sci/python.exe -m pytest -q MosicaFE_D/tests
```

核心依赖 NumPy、SciPy、Matplotlib；DCM/PINN 才加载 PyTorch。环境见 `environment.yml`。

## 最小程序

```python
from MosicaFE_D import (
    MeshFactory, MiscibleModel, MVEMSolver, VEMSolver,
    ClassicalCharacteristic, Simulation, SimulationConfig, PostProcess,
)
mesh = MeshFactory.nonconvex_t4(4)
model = MiscibleModel.from_benchmark("example32")
flow = MVEMSolver(mesh, model=model.darcy)  # 默认 EnhancedMixedVEMElement
transport = VEMSolver(mesh, model=model.transport)
config = SimulationConfig(dt=0.01, final_time=0.02, c_max=2.0)
result = Simulation(flow, ClassicalCharacteristic(), transport, config, model=model).solve()
PostProcess.save(result, "outputs/example32", exact=model.exact)
```

Example32 初值大于 1，使用 `[0,2]` 和线性网络输出；物理井源算例一般使用 `[0,1]`。

## 主程序

```powershell
python dcm_pro/run_simulation.py --mesh nonconvex_t4 -n 4 --final-time 0.02
python dcm_pro/run_simulation.py --mode dcm --device cuda --optimizer lbfgs --lr 0.5 --epochs 100 --final-time 0.02
python dcm_pro/run_convergence.py --flow-only --meshes quadrilateral triangular pentagonal hexagonal nonconvex_t4 --levels 8 16 32
python dcm_pro/run_convergence.py --meshes quadrilateral triangular pentagonal hexagonal nonconvex_t4 --levels 4 8 16 --final-time 1 --dt-factor 0.25
python dcm_pro/run_simulation.py --benchmark test5 -n 8 --dt 0.001 --final-time 0.02
python dcm_pro/compare_cm_dcm.py --seeds 0 1 2
python dcm_pro/compare_pinn.py --matched-budget --seeds 0 1 2 --epochs 10000 --dcm-epochs 100 --dcm-optimizer lbfgs --dcm-lr 0.5
```

`--element five-mode` 显式运行旧五维核；库接口为 `MVEMSolver(mesh, element=MixedVEMElement(), model=...)`。默认 `EnhancedMixedVEMElement()` 的内部自由度是旋转向量矩，二者不可混用旧速度自由度或检查点。

## 数值约定

- 五类网格：四边形、三角形、五边形、截断六边形、原始非凸 T4；另有可选 Voronoi。
- Darcy：全局定向边通量矩、单元旋转向量矩、六维完整仿射能量投影、纯 Neumann 相容性与零均值压力。
- 浓度：顶点 VEM 自由度、稳定化质量矩阵和积分点输运增量。fan 只用于积分、点定位和连续重构。
- CM/DCM 共用 VEM 离散；受控对照共用同一个 Darcy 场和轨迹对象。DCM 分初始同步、输运拟合、VEM 后同步三阶段；同步联合拟合节点与离节点，输运早停同时检查相对增量。
- 默认逐点自适应 RK4；冻结速度的整体时间耦合为一阶，联合细化使用 `dt=O(h²)`。
- 有界修正保持未修正解的 `M` 质量，不保证特征线输运的全局物理质量严格守恒。
- 输出保留实际网格、配置、随机场、训练目标状态、质量残差、Darcy 更新时间和耗时。

## 保存与恢复

每次运行生成 `result.json`、`history.csv`、`fields.npz`，可选图、DCM 权重和逐步检查点。

```powershell
python dcm_pro/run_simulation.py --output dcm_pro/outputs/my_run --final-time 0.1 --resume dcm_pro/outputs/my_run/checkpoints/latest.json
python dcm_pro/plot_saved.py dcm_pro/outputs/my_run
python dcm_pro/validate_dcm.py
python dcm_pro/verify_validation.py
python dcm_pro/save_progress.py --directory dcm_pro/outputs/progress
```

恢复时保持网格、元素、物理、步长、模式与训练设置一致，只延长终止时间。0.2 检查点新增边界/离散签名和拓扑检查，旧版检查点需重新启动。签名以固定点采样回调，不能证明任意两个回调全域等价。

本轮进度快照位于 `dcm_pro/outputs/progress`，交接见 [HANDOFF](docs/HANDOFF.md)。外部 `D:/pycharm/MyProjects/dcm_progress` 和旧实验保留为历史记录，以本轮报告为准。

[API](docs/API.md) · [数学定义](docs/MATHEMATICAL_NOTES.md) · [验证报告](docs/VALIDATION.md) · [参考哈希](docs/REFERENCE_PROVENANCE.json)

## DCM 稳定运行

算例默认使用线性输出，由 VEM 的有界质量修正保证主浓度范围，避免零初值下 sigmoid 饱和。`--network-output sigmoid` 保留为显式实验选项，Example32 不支持该选项。

推荐可复现配置：`--optimizer lbfgs --lr 0.5 --epochs 100 --training-points 256`。目标损失需与预算和离散误差匹配；程序输出实际达标阶段数。`--strict-training` 会在目标未达时明确终止，不会静默宣称精度达标。

`validate_dcm.py` 包含三种子、Tests1–5、五类网格、CUDA、默认参数和随机通道断点恢复。`--cases test3 test4` 可只运行指定用例；`resume_test5` 自动生成独立的不中断参考运行。结果位于 `dcm_pro/outputs/dcm_release_validation`。`--suite extended` 加入 Example32 的 T=1 和随机通道的 T=0.1（各 100 步）。这组检查验证执行、有限值、范围、有界修正质量和恢复一致性，不要求所有网络达到最严训练目标。浓度误差从保存网格/场重新积分核对，不设阶数门槛。

完整验收一条命令（使用当前 Python 环境）：

```powershell
& D:/anaconda/envs/AI4Sci/python.exe dcm_pro/run_validation.py --suite extended
```

它依次运行测试、五类网格 n=8/16/32 的 Darcy 收敛、DCM 算例及汇总，失败返回非零退出码。已有 DCM 结果可加 `--verify-existing-dcm` 核验文件哈希和实际场，省去重复训练。`verify_validation.py` 默认读取 `outputs/darcy_convergence/convergence.csv`，不再依赖历史浓度收敛表。
