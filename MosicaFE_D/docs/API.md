# API 与数据契约

## 点数组与物理回调

所有空间点均为 `numpy.ndarray (N,2)`，返回值应能广播到下列尺寸。`t` 是一个物理时间标量，`c` 为这些点上的浓度 `(N,)`。normal 是当前边的**物理外法向** `(2,)`。

```python
DarcyModel(
    permeability=lambda x,t,c: ...,       # scalar / (N,) / (2,2) / (N,2,2), SPD
    body_force=lambda x,t,c: ...,         # (N,2)
    divergence_source=lambda x,t,c: ...,  # scalar / (N,)
    normal_flux=lambda x,normal,t,c: ..., # scalar / (N,)
)
TransportModel(
    porosity=1.0,                        # positive scalar or callable phi(x)
    diffusion=lambda x,t,u,c: ...,       # scalar / (N,) / (2,2) / (N,2,2), PSD
    source=lambda x,t,c: ...,            # scalar / (N,)
    diffusive_flux=lambda x,n,t,c: ...,  # D grad(c) dot n; positive outward gradient flux
    dirichlet=None,                      # optional c_D(x,t), all boundary vertices
)
MiscibleModel(darcy=..., transport=..., c0=lambda x: ..., exact=None,
              metadata={}, boundary=NoFlowBoundary())
```

Darcy 目前是纯 Neumann 边界加面积加权零均值压力。`normal_flux` 必须和 `divergence_source` 的离散积分相容。不相容时抛 `CompatibilityError`，不会让增广乘子掩盖质量错误。

浓度可用全边界 Neumann 或全边界 Dirichlet；混合边界标签接口尚未实现。内部计算不调用 `model.exact`。误差分析时才传入 `exact`。

变孔隙率在存储矩阵采用单元积分均值，在特征线 ODE 中点值计算。默认有界修正按说明书保持 `M` 质量，不按变孔隙率的存储矩阵修正。需要物理 `phi` 加权修正时可显式构造 `BoundCorrector(transport.storage, ...)`，并在自己的推进器中使用。

## 网格

```python
PolygonMesh(vertices, cells, metadata={})
MeshFactory.quadrilateral(nx, ny=None, box=(xmin,xmax,ymin,ymax))
MeshFactory.triangular(nx, ny=None, diagonal="alternating", box=...)
MeshFactory.pentagonal(n, box=...)
MeshFactory.hexagonal(n, box=..., clip_boundary=True)
MeshFactory.nonconvex_t4(n, box=...)        # n >= 2; 原始 T4
MeshFactory.voronoi(n_points, seed=42, lloyd_steps=2, box=...)
MeshFactory.create(kind, resolution, **kwargs)
```

构造器检查方向、正面积、非相邻边相交、边多重拥有、共享边方向和严格星形核；网格单元应构成无重叠的共形划分。它不是任意坏网格的修复工具。网格创建后不要原位修改坐标/拓扑，否则几何缓存失效，应重新构造。

`PointLocator(mesh).locate(points)` 返回 `cell_ids, inside_mask, triangle_ids, barycentric`。外部点的 cell id 为 -1。共享边上的任一邻单元可以被选中，单元投影速度在内部边通常不连续；连续 CM 浓度在共享边一致。

`Sampling.from_mesh(...)` 返回扁平 `points, weights, cell_ids, slices`。`PolygonQuadrature.cell(k)` 返回当前单元的点与物理积分权重。VEM 求解器默认固定 cell order=5 / edge order=6；单独的 Sampling 对象不会自动覆盖求解器的积分设置。

## 局部核与求解

```python
local_u = EnhancedMixedVEMElement(order=1).build_local(mesh, k, K_tensor)
# A, B, G, D, Pi, C, tensor, identity_error
local_c = ConformingVEMElement(order=1).build_local(mesh, k, diffusion)
# Pi, D, M, K, H_M

flow = MVEMSolver(mesh, element=None, model=darcy_model,
                 permeability_sampling="cell_average", compatibility_tol=1e-10)
system = flow.assemble(t=0.0, concentration=C)
solution = flow.linear_solver.solve(system)
```

速度局部 DOF 顺序为 `[edge0_mode0, edge0_mode1, edge1_mode0, ..., cell_rot]`，边 DOF 全局编号为 `2*edge+mode`。默认增强元素内部行为旋转向量矩 `∫ v·(Y,-X)/h`。显式旧 `MixedVEMElement` 才使用 `∫ rot(v)`；二者的内部 DOF 不可互换。

`solution.velocity.in_cells(points, cell_ids)` 用于已知所属单元的积分点。`solution.velocity(points)` 使用 locator。pressure 不进行求解后二次取负。`factorization_info` 记录组装、求解时间、矩阵是否复用等。

`LinearSolver` 提供 `direct`, `splu`, `gmres`, `minres`；MINRES 仅接受对称系统，当前物理符号 Darcy 增广矩阵非对称，应使用默认 SuperLU 或 GMRES。

## 轨迹与浓度表示

```python
tracer = CharacteristicTracer(mesh=mesh, method="adaptive_rk4", cfl=0.45,
                              boundary=NoFlowBoundary(), atol=1e-6, rtol=1e-4)
trace = tracer.backward(points, dt, velocity=solution.velocity, porosity=phi, t=t_n)
```

追踪从 `t_n+dt` 回溯到 `t_n`，本步 Darcy 场被冻结。`TraceResult` 包括 departure、逐点子步数、拒绝次数、舍入投影次数、出域标志、入流边界相交时间和轨迹哈希。Euler/midpoint 为可选低阶规则，仍受 CFL 限制，并非旧程序的任意一步加 box clipping。

`InflowBoundary(concentration=callback)` 在边界相交时刻取数据；`BenchmarkExtension(concentration, velocity)` 允许明确的制造解延拓。NoFlow 只移除边界法向分量，保留切向速度；无法满足边界的追踪最终抛异常，不能隐式用精确浓度补点。

`VEMContinuousReconstruction(mesh, C)(points)` 返回 fan 连续重构值。内核点值来自局部线性投影。误差报告使用多项式投影，和连续重构并非同一个场。

`MosicaFE_D.postprocess.errors.compute_concentration_errors(mesh, C, exact, t)` 可独立计算浓度 L2、相对 L2、H1 半范和节点最大误差，无需重解 Darcy。`compute_errors` 对流场使用 `darcy.time`，对浓度使用 `t`，支持 lagged Darcy 更新。浓度误差仅作诊断，本次验收不要求浓度阶数。

`DeepCharacteristic.advect(C, TrajectoryBundle)` 和 `ClassicalCharacteristic.advect(...)` 消费同一种轨迹对象。高级用户可直接构造共同 bundle 做表示误差研究，参考 `dcm_pro/compare_cm_dcm.py`。

## 结果与恢复

`SimulationResult` 保存 mesh、最终 VEM concentration、最近 Darcy 解、history、config、metadata、抽样快照以及可选 neural。`PostProcess.save` 保存无 pickle 的 NPZ 网格/场数组、CSV 和 JSON；DCM 权重单独采用 PyTorch checkpoint。

`Simulation.solve(resume=".../latest.json")` 检查网格、时间设置及抽样物理签名，重建最后一个 lagged Darcy 场。历史 CSV 延续已有记录；内存 snapshots 从恢复时刻重新采样，旧快照仍在先前结果/检查点文件中。

检查点按步骤保留，因此长时间运行可调大 `checkpoint_every` 控制磁盘占用。原子提交的入口为 `latest.json`，不要用未完成的 `.tmp` 文件恢复。

0.2.1 每个检查点采用 `step_XXXXXXX_<generation>` 独立文件名。NPZ、网络权重先写入，最后原子替换 `latest.json`；同一步重复运行或中途写入失败，不会覆盖上一次已提交的状态。每个完整代次还保存独立 JSON，可将它传给 `--resume` 恢复较早步骤。新检查点使用 SHA-256 检查状态和网络文件；损坏时明确报错。已有 0.2 检查点仍按原签名及拓扑规则检查，但没有文件校验和。

`run_simulation.py --output-every N --checkpoint-every N` 分别控制内存快照与磁盘检查点间隔；最终状态始终保留，逐步诊断仍完整记录。保存零时长结果会清空同一输出目录的旧历史表。重复调用同一个 DCM Simulation 的新运行会重置训练阶段记录；`resume` 则延续检查点记录。

## 0.2 增补

默认 mVEM 使用 `EnhancedMixedVEMElement`，六维完整仿射投影。`factorization_info` 包含 element、projection、internal_dof。`PointLocator(mesh,use_fast=False)` 可强制通用定位；默认快速搜索在边界处回退，保持确定的邻单元选择。

耦合浓度调用 `solve_step(...,previous_nodes=C_old,reference_quadrature=old_representation_at_quadrature)`，采用稳定化存储加积分点输运增量；两个可选参数须同时提供。`AdvectedField.reference_quadrature` 是冻结旧表示在到达积分点的值。

恢复新增 `discretization_signature`，覆盖元素类型、稳定化、边界回调样本、追踪配置和输运版本；检查 NPZ 的 cell offsets。旧版检查点需重新计算。

`PINNConfig.max_seconds` 以训练墙钟时间为上限（可超出一个 epoch）。`compare_pinn.py --matched-budget` 将它设为 DCM 实际 solve 耗时，另有 epoch 上限，并记录终止原因。构造/数据准备/输出不在该预算内。

## DCM 训练配置补充

`DCMTrainingConfig.sync_quadrature=True`：同步同时拟合旧 VEM 连续重构的节点和积分点，避免仅节点小误差掩盖离节点失真。`sync_quadrature=False` 可复现原节点同步实验。

`advection_relative_tolerance=0.1`：输运阶段的有效 MSE 阈值取配置 target_mse 与初始输运拟合损失的 0.01 倍中的较小者，并保留舍入误差下限。这防止小步长下未经更新的网络被误判为已拟合输运。记录含 `initial_loss`、`effective_target_mse`，target_met 针对有效阈值。

线性网络的常数初始场被精确初始化，仅作用于 initial_sync；之后保留同一组参数继续训练。LBFGS 的梯度与函数变化容差与浮点精度一致。所有新配置都纳入恢复签名；旧 DCM 检查点若缺少新训练配置需重算。

时间推进在原始时间网格上使用 `step*dt` 确定端点，避免累计舍入差影响神经优化。位于该网格的检查点支持与整段运行一致的续算；若先前终止时间截短了一个非网格步，已形成不同时间离散，不声称与未截短运行逐位一致。网格时间规则版本包含在离散签名中。
