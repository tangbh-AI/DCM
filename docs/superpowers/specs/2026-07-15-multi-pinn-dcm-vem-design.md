# Multi-PINN + AD + DCM + VEM 多尺度方法设计文档

**日期**: 2026-07-15
**目标**: 用 MultiScalePINN + 自动微分(AD) 替代 mVEM 求解 Darcy 流动 (p, u)，与 DCM + VEM 耦合传输求解，验证多尺度方法正确性。
**参考解法**: mVEM + CM + VEM（传统特征线法，保持不变）
**输出文件**: `deep_characteristic_method_fem/multi_ad_random_dcm_vem.py`
**Conda 环境**: AI4Sci

---

## 1. 整体架构

```
新方法 (Multi-PINN+AD+DCM+VEM):
  ┌──────────────────────────────────────────────────────────────┐
  │  MultiScalePINN(AD) → p(x,y), u(x,y), v(x,y)                │
  │       ↑ 微调 (warm-start)                                    │
  │       └── μ(c) 反馈 ──────────────────┐                      │
  │                                        │                      │
  │  DCM (PINN for c):                    │                      │
  │    RK4特征线回溯 → 冻结网络评估 → 训练 → VEM扩散 → c(x,y)   │
  └──────────────────────────────────────────────────────────────┘

参考方法 (mVEM+CM+VEM) — 完全不变:
  mVEM → p, u → CM(节点插值) → VEM扩散 → c
```

## 2. MultiScalePINN 求解 Darcy 流动

### 2.1 控制方程

```
Darcy 定律:    u = -(K/μ(c)) · ∇p
连续性:        ∇·u = f          (点源/汇)
边界条件:      u·n = 0          (全域无通量)

其中:
  K(x,y) = 随机渗透率场 (Perlin-like + 蜿蜒高K通道)
  μ(c) = 四分之一幂混合规则粘度
  f = +0.05 在 (0, 0.5) 源点所在单元, -0.05 在 (1, 0.5) 汇点所在单元, 其余为0
```

### 2.2 网络结构（源自 dcm_fem_multi_pinn_adptive.py）

```
SubNet(k):  Linear(2→32) → Tanh → Linear(32→32) → Tanh → Linear(32→30) → Tanh
                ↑ 输入 = k * (x, y), k ∈ {1.0, 2.0, 10.0, 20.0}

MultiScalePINN:
  4×SubNet(k) → concat(120,) → Linear(120→128) → Tanh → Linear(128→3)
  输出: (u, v, p)
```

### 2.3 损失函数

```python
loss = λ_bc * loss_bc + loss_pde + loss_scale_pinn

# 边界损失 (λ_bc=10.0)
loss_bc = mean(‖u·n‖²)  在边界采样点上

# PDE 残差
res_darcy_u = u + (K/μ) * ∂p/∂x
res_darcy_v = v + (K/μ) * ∂p/∂y
res_mass    = ∂u/∂x + ∂v/∂y - f(x,y)

loss_pde = mean(res_darcy_u² + res_darcy_v² + res_mass²)

# Scale-PINN 松弛 (稳定训练)
S_u = (u - u_prev) / τ_sc
S_v = (v - v_prev) / τ_sc
S_p = (p - p_prev) / τ_sc

loss_scale_pinn = mean(S_u² + S_v² + S_p²)  # 加入残差
```

### 2.4 点源处理（方案 A：逐单元分段常数）

```python
def compute_source_f(pts, mesh, pde):
    """逐单元分段常数源项，与 mVEM 一致"""
    f = zeros(pts.shape[0])
    for (px, py), strength in pde.point_source_strengths.items():
        cell_idx = find_cell_containing_point(mesh, (px, py))
        area = mesh.area[cell_idx]
        # 检查哪些采样点落在此单元内
        in_cell = point_in_polygon_batch(pts, mesh.node[mesh.elem[cell_idx]])
        f[in_cell] = strength / area
    return f
```

### 2.5 自动微分求梯度

```python
pts.requires_grad = True
u, v, p = net(pts)  # 前向传播

# 自动微分
du_dxy = torch.autograd.grad(u, pts, create_graph=True)[0]
dv_dxy = torch.autograd.grad(v, pts, create_graph=True)[0]
dp_dxy = torch.autograd.grad(p, pts, create_graph=True)[0]

du_dx, du_dy = du_dxy[:,0], du_dxy[:,1]
dv_dx, dv_dy = dv_dxy[:,0], dv_dxy[:,1]
dp_dx, dp_dy = dp_dxy[:,0], dp_dxy[:,1]
```

### 2.6 变渗透率处理

K(x,y) 通过 `ProblemData.K_fun(pts)` 获取，在损失计算时直接调用：

```python
K_pts = pde.K_fun(pts_np)      # NumPy → (N, 2, 2)
mu_pts = viscosity(c_pts)       # 基于浓度采样器
K_eff = K_pts / mu_pts          # 有效渗透率
K_eff_t = torch.from_numpy(K_eff).to(device)  # 转 Torch 张量

# 在 PDE 残差中: u + K_eff @ ∇p
res_u = u + K_eff_t[:,0,0] * dp_dx + K_eff_t[:,0,1] * dp_dy
res_v = v + K_eff_t[:,1,0] * dp_dx + K_eff_t[:,1,1] * dp_dy
```

### 2.7 训练策略

| 阶段 | 方式 | epochs |
|------|------|--------|
| 初始训练 (c=0) | 从头训练 | `pinn_epochs_init` (~50000) |
| 粘度更新 | warm-start 微调 | `pinn_epochs_finetune` (~5000) |
| 内部采样 | 自适应 + 均匀背景 | `pinn_samples_f` (~20000) |
| 边界采样 | 均匀随机 | `pinn_samples_bc` (~2000) |

## 3. DCM + VEM 传输求解器（基本不变）

### 3.1 流程

```
每时间步:
  1. RK4 特征线回溯 → 出发点点
  2. 冻结网络在出发点评估 → C_target
  3. PINN 训练到 C_target（自适应采样）→ 对流步
  4. 网络在 DOF 点评估 → C_char_dof
  5. VEM 隐式 Euler 扩散求解 → C_new
  6. Clip [0, 1]
  7. 同步训练：网络拟合 VEM 解
  8. 若需要，微调 MultiScalePINN（粘度更新）
```

### 3.2 与 mVEM 版本的差异

| 组件 | mVEM 版本 | Multi-PINN 版本 |
|------|-----------|-----------------|
| Darcy 求解 | `solve_darcy_mixed_vem()` | `train_multiscale_pinn_darcy()` |
| 速度采样 | `cell_center_sampler(mesh, u_cell)` | `evaluate_pinn_velocity(net, pts)` |
| 浓度表示 | `PINNConcentrationNet` | 不变 |
| 扩散求解 | VEM (scalar) | 不变 |

### 3.3 速度场提取

```python
def pinn_velocity_sampler(net_pinn, mesh):
    """从 MultiScalePINN 构建速度采样器（单元中心）"""
    with torch.no_grad():
        pts_t = torch.from_numpy(mesh.centroid.astype(np.float32)).to(device)
        pred = net_pinn(pts_t)
        u_cell = pred[:, :2].cpu().numpy()  # (NT, 2)
    return cell_center_sampler(mesh, u_cell)  # 复用现有插值器
```

## 4. 参考解法（完全不变）

```python
solve_transport_characteristic_vem(...)
# 内部调用 solve_darcy_mixed_vem() (mVEM) + 节点插值CM + VEM扩散
```

## 5. 对比验证

| 指标 | 计算方式 |
|------|----------|
| L2 误差 | `‖c_new - c_ref‖_M / ‖c_ref‖_M` |
| Linf 误差 | `max|c_new - c_ref|` |
| 质量守恒 | `∑ M_ii * c_i` 随时间变化 |
| 可视化 | DCM vs CM 并排对比 + 差异场 |

## 6. 文件结构

```
multi_ad_random_dcm_vem.py
├── 网格 & 渗透率场 (复用)
├── MultiScalePINN + SubNet (新增)
├── train_multiscale_pinn_darcy() (新增)
├── pinn_velocity_sampler() (新增)
├── compute_source_f_cellwise() (新增)
├── solve_transport_dcm_vem() (修改：速度来自 PINN)
├── solve_transport_characteristic_vem() (不变)
├── PINNConcentrationNet + 训练 (不变)
├── VEM 组装 & 可视化 (不变)
└── run_experiment() → main (整合)
```

## 7. 超参数

```python
# MultiScalePINN
pinn_scales = (1.0, 2.0, 10.0, 20.0)
pinn_hidden = 32
pinn_epochs_init = 50000
pinn_epochs_finetune = 5000
pinn_lr = 2e-5
pinn_samples_bc = 2000
pinn_samples_f = 20000
tau_sc = 1.0          # Scale-PINN 松弛时间
lambda_bc = 10.0      # 边界损失权重

# DCM (不变)
pinn_hidden_dim = 64
pinn_lr_c = 5e-4
pinn_epochs_ncm = 15000
pinn_epochs_sync = 400

# 物理 (不变)
n = 256, dt = 0.0005, T_end = 1.0
d_m = 1e-4, phi = 1.0
mu_resident = 0.6, mu_injected = 1.2
viscosity_update_every = 10
```
