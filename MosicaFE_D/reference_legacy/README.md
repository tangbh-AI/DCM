# 与右图一致的非凸网格 T⁴：mVEM + CM + VEM

本包基于本次上传的 `vem_tang_more.zip` 修改。**Example 3.2、mVEM + CM + VEM 求解器和误差计算均保留原样**；重点修正原 `nonconvex` 网格与参考右图形状不一致的问题。

已实际运行 n=4、8、16、32，T=1。最细两级测得：速度 L² 1.982 阶、压力 L² 0.998 阶、浓度 L² 2.006 阶、浓度 H¹ 半范 1.049 阶。八项自动测试通过。全部原始数值、日志和判定范围见 `VALIDATION.md` 与 `outputs/`。

## 1. 安装和运行

需要 Python、NumPy、SciPy、Matplotlib；不需要 MATLAB 或额外网格软件。建议使用 Python 3.12。解压后进入包含本文件的 `vem_tang_more` 目录：

```bash
python -m pip install -r requirements.txt
python run_tests.py
python run_nonconvex.py
```

`run_nonconvex.py` 默认计算四级网格，生成网格图、误差 CSV、收敛图、运行环境 JSON，并自动检查收敛阶和 Darcy 质量残差。实际运行通常需要数分钟，取决于机器。包中已附本次运行结果，查看结果无需重算。

若需要与本次环境完全相同的依赖版本：

```bash
python -m pip install -r requirements-tested.txt
```

常用命令：

```bash
# 短运行，验证本地环境（不会覆盖默认 outputs）
python run_nonconvex.py --levels 2 4 --output-dir smoke_outputs

# 重新验收已有四级 CSV；不重新求解
python verify_convergence.py

# 根据已有 CSV 重绘收敛图
python plot_results.py

# 固定 n=8，检查三个时间步系数
python run_time_sensitivity.py

# 另做时间步更小的四级研究，结果写入独立目录
python run_nonconvex.py --dt-factor 0.125 --output-dir outputs_dt0125
```

入口脚本默认将常见 BLAS 线程数设为 1；已有环境变量优先。如果机器已设成很多线程，建议运行前显式设置 `OPENBLAS_NUM_THREADS=1`，因为这里包含大量小矩阵计算。原有四边形、三角形、五边形、六边形入口以及 `run_all.py` 均保留；本报告只对本次要求的 T⁴ 非凸网格给出新的四级验收结果。

## 2. 如何重现参考右图

令网格间距 s=1/n，原方格节点 A(i,j)=s(i,j)。两个方向的公共界面均作折线化：

- 内部水平界面 A(i,j) → H(i,j) → A(i+1,j)，其中 H(i,j)=s(i+3/4,j+1/4)。
- 内部竖直界面 A(i,j) → V(i,j) → A(i,j+1)，其中 V(i,j)=s(i+1/4,j+3/4)。
- 正方形四条外边界保持直线；边界单元自然闭合，不改变计算域。

选择 n=8 即得到参考右图的八行八列、相同方向、相同折点比例和边界闭合形状。`outputs/nonconvex_mesh.png` 使用绿色填充和黑色边线；`outputs/nonconvex_mesh_axes.png` 提供坐标。参考截图原件在 `reference/reference_mesh.png`，可并排核对。构造坐标由图中的规则折点比例确定；截图本身没有提供原始网格坐标文件。

内部单元按逆时针顺序，以左下 A(i,j) 为局部原点，边界节点为：

```text
(0,0), (3/4,1/4), (1,0), (5/4,3/4),
(1,1), (3/4,5/4), (0,1), (1/4,3/4)
```

每个内部单元有八个边界节点、两个反角，其中 `(1,1)` 是共线的公共接点。**不能为了简化外观而删除这个公共节点**，否则相邻单元的边划分会不一致。单元数为 n²，节点数为 3n²+1，边数为 4n²，边界边数为 4n。除左下角的凸边界闭合单元外，其余 n²−1 个单元均为非凸单元。

最大单元直径为 h_max=√34/(4n)，不是 s=1/n。程序仍使用实际 h_max 计算时间步和收敛阶。

每个单元都关于面积形心严格星形。已检查形心到所有边的内侧距离与单元直径之比不小于 1/18（舍入误差除外），因此上传求解器已有的正 Jacobian 形心三角扇积分、单元定位和回溯重构可直接使用。网格图仅绘制原多边形边界；三角扇不会把多边形离散换成三角形 FEM。

## 3. 保留的模型和方法

`vem_t/problem.py`、`vem_t/solver.py`、`vem_t/convergence.py` 与本次上传 ZIP 中对应文件逐字节一致。可用 `python verify_source_integrity.py` 检查，具体哈希见 `outputs/source_integrity.json`。

计算域 Ω=(0,1)²，T=1，K=2I，φ=1，D=10⁻⁵：

```math
K^{-1}\boldsymbol u+\nabla p=\boldsymbol f,\qquad
\nabla\cdot\boldsymbol u=0,
```

```math
\phi\partial_t c+\boldsymbol u\cdot\nabla c-D\Delta c=g.
```

原精确解保留为：

```math
\boldsymbol u=t(\sin(\pi x)\cos(\pi y),-\cos(\pi x)\sin(\pi y)),
\quad p=t\cos(\pi x)\cos(\pi y),
\quad c=e^{-t}(\sin(x^2)+\cos(y^2)).
```

初值、源项、边界法向速度、浓度扩散边界通量及压力零均值约束均保持原代码定义。

1. **mVEM 求解 Darcy：** 每条边两个法向矩、每单元一个内部自由度；压力为单元常数。先解鞍点系统，得到速度自由度和单元线性速度投影。原数据对时间线性，原代码只在两个时间端点求解 Darcy，再精确插值该离散速度的时间依赖。
2. **CM 处理输运：** 用上一时刻速度投影回溯 X=x−Δt·u_h/φ。上传包默认已采用连续分片线性重构 R：原多边形顶点取浓度自由度，形心取其标量线性投影值。其右端为 `M*c_old + Q*(R(c_old)(X)-R(c_old)(x))`，Q 表示对投影测试函数的加权积分。这一写法保留完整 VEM 质量稳定化，并在零回溯位移时严格恢复 `M*c_old`。
3. **VEM 求解浓度：** 保留一阶协调标量 VEM 的 M、S 矩阵，解 `(φ/Δt M + D S)c_new = φ/Δt rhs_CM + source + boundary_flux`。

这里的连续回溯重构是**本次上传包已有的实现**，本次没有另改其公式。`Config(characteristic_reconstruction='projected')` 仍可选择上传包保留的另一种回溯方式；本次验收用默认 `continuous`。本算例的 K 为给定常量，沿用原程序的单向速度驱动浓度结构。

## 4. 误差和判定范围

误差积分也保持原代码：速度针对 mVEM 单元线性投影；压力针对单元常数；浓度 L²/H¹ 半范针对标量 VEM 的单元线性投影。这里的 H¹ 指梯度误差的半范数，不能把这些量称作不可直接求值的虚函数完整误差。

每级时间步数为 `ceil(T/(0.25*h_max**2))`，实际 Δt=T/步数。收敛阶为 `log(E_coarse/E_fine)/log(h_coarse/h_fine)`。这是 **Δt=O(h²) 的时空联合加密实验**。固定网格减小时间步仍会降低浓度误差，故没有宣称时间误差可以忽略。

几何、投影一致性、离散守恒和四级实测结果支持本算例上的程序正确性及预期收敛阶；这不是对任意非凸多边形或其他方程数据的通用收敛证明。

## 5. 文件导航

| 文件 | 用途 |
|---|---|
| `vem_t/mesh.py` | 新 T⁴ 网格生成器；其他网格保留 |
| `vem_t/problem.py` | 原模型和精确解，未改 |
| `vem_t/solver.py` | 原 mVEM、CM、VEM 组装和求解，未改 |
| `vem_t/convergence.py` | 原 h_max 加密及误差阶计算，未改 |
| `run_nonconvex.py` | 非凸网格一键四级运行、作图、验收 |
| `run_time_sensitivity.py` | 同一非凸网格的时间步敏感性 |
| `tests/test_reference_nonconvex.py` | 参考几何、形状正则性、独立 mVEM 线性再现与能量检查 |
| `VALIDATION.md` | 本次实际结果及验证解释 |
| `outputs/` | CSV、图、测试/求解/验收日志和源文件一致性记录 |
| `changes_from_uploaded.patch` | 相对上传源文件的文本差异 |
