import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import copy
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
import numpy as np

# ========================= 开关 =========================
USE_TRANSFORMER_FLOW = False   # True: 使用Transformer求解速度场, False: 使用多尺度MLP
USE_TRANSFORMER_CONC = False   # True: 使用Transformer求解浓度, False: 使用MLP
# ======================================================

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ========================= 物理参数 =========================
L = 2.0
N = 128
h = L / (N - 1)
dt = 0.002
D = 0.005
T_end = 1.0
num_steps = int(T_end / dt)

# 训练轮数（可自行调节）
epochs_pinn = 50000
epochs_init = 50000
epochs_ncm = 12000
epochs_sync = 1000

lr_p = 2e-5
lr_ncm = 1e-4

kappa_x = 1.0
kappa_y = 10000.0
mu = 1.0

tau_sc = 1.0   # Scale-PINN松弛因子

# 网格
x = torch.linspace(0, L, N)
y = torch.linspace(0, L, N)
X, Y = torch.meshgrid(x, y, indexing='ij')
pts = torch.stack([X.flatten(), Y.flatten()], dim=1).to(device)

# ========================= 精确解与源项 =========================
def exact_p(x, y):
    return torch.sin(torch.pi * x) * torch.sin(torch.pi * y)

def exact_u(x, y):
    return torch.sin(torch.pi * x) * torch.cos(torch.pi * y)

def exact_v(x, y):
    return -torch.cos(torch.pi * x) * torch.sin(torch.pi * y)

def exact_c(t, x, y):
    t_tensor = torch.tensor(t, dtype=torch.float32) if isinstance(t, float) else t
    return torch.exp(-t_tensor) * torch.cos(torch.pi * x) * torch.cos(torch.pi * y) + 2.0

def source_g(x, y):
    return torch.zeros_like(x)

def source_f_u(x, y):
    return exact_u(x, y) + (kappa_x / mu) * torch.pi * torch.cos(torch.pi * x) * torch.sin(torch.pi * y)

def source_f_v(x, y):
    return exact_v(x, y) + (kappa_y / mu) * torch.pi * torch.sin(torch.pi * x) * torch.cos(torch.pi * y)

def source_S(t, x, y):
    t_tensor = torch.tensor(t, dtype=torch.float32) if isinstance(t, float) else t
    c = exact_c(t_tensor, x, y)
    c_t = -torch.exp(-t_tensor) * torch.cos(torch.pi * x) * torch.cos(torch.pi * y)
    c_x = -torch.pi * torch.exp(-t_tensor) * torch.sin(torch.pi * x) * torch.cos(torch.pi * y)
    c_y = -torch.pi * torch.exp(-t_tensor) * torch.cos(torch.pi * x) * torch.sin(torch.pi * y)
    c_xx = -torch.pi**2 * torch.exp(-t_tensor) * torch.cos(torch.pi * x) * torch.cos(torch.pi * y)
    c_yy = -torch.pi**2 * torch.exp(-t_tensor) * torch.cos(torch.pi * x) * torch.cos(torch.pi * y)
    u = exact_u(x, y)
    v = exact_v(x, y)
    return c_t + u * c_x + v * c_y - D * (c_xx + c_yy)

# ========================= 傅里叶位置编码（用于Transformer） =========================
class FourierFeatureEncoder(nn.Module):
    """NeRF风格的位置编码，输入坐标 [batch, 2] 输出 [batch, 2*L*2]"""
    def __init__(self, input_dim=2, num_frequencies=10, include_input=True):
        super().__init__()
        self.num_frequencies = num_frequencies
        self.include_input = include_input
        self.output_dim = input_dim * (2 * num_frequencies + (1 if include_input else 0))

    def forward(self, x):
        # x shape: (batch, input_dim)
        features = [x] if self.include_input else []
        for i in range(self.num_frequencies):
            freq = 2.0 ** i * torch.pi
            sin_feat = torch.sin(freq * x)
            cos_feat = torch.cos(freq * x)
            features.append(sin_feat)
            features.append(cos_feat)
        return torch.cat(features, dim=-1)

# ========================= 速度场网络（多尺度MLP） =========================
class SubNet(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = k
        self.net = nn.Sequential(
            nn.Linear(2, 32), nn.Tanh(),
            nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 30), nn.Tanh()
        )

    def forward(self, x):
        return self.net(self.k * x)

class MultiScalePINN_MLP(nn.Module):
    def __init__(self, scales=(1.0, 2.0, 5.0, 10.0)):
        super().__init__()
        self.subnets = nn.ModuleList([SubNet(k) for k in scales])
        self.combiner = nn.Sequential(
            nn.Linear(30 * len(scales), 128), nn.Tanh(),
            nn.Linear(128, 3)
        )

    def forward(self, x):
        features = [subnet(x) for subnet in self.subnets]
        concat_features = torch.cat(features, dim=-1)
        return self.combiner(concat_features)

# ========================= 速度场网络（Transformer） =========================
class MultiScalePINN_Transformer(nn.Module):
    def __init__(self, d_model=128, nhead=8, num_layers=4, num_frequencies=10):
        super().__init__()
        self.fourier = FourierFeatureEncoder(input_dim=2, num_frequencies=num_frequencies, include_input=True)
        input_dim = self.fourier.output_dim
        self.input_proj = nn.Linear(input_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_proj = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.Tanh(),
            nn.Linear(64, 3)
        )

    def forward(self, x):
        # x shape: (batch, 2)
        feat = self.fourier(x)          # (batch, fourier_dim)
        feat = self.input_proj(feat)    # (batch, d_model)
        feat = feat.unsqueeze(1)        # 添加序列维度: (batch, 1, d_model) – 每个点视为一个token
        out = self.transformer(feat)    # (batch, 1, d_model)
        out = out.squeeze(1)            # (batch, d_model)
        return self.output_proj(out)    # (batch, 3)

# ========================= 浓度网络（MLP） =========================
class NCMNet_MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 100), nn.Tanh(),
            nn.Linear(100, 100), nn.Tanh(),
            nn.Linear(100, 100), nn.Softplus(),
            nn.Linear(100, 1), nn.Softplus()
        )

    def forward(self, x):
        return self.net(x)

# ========================= 浓度网络（Transformer） =========================
class NCMNet_Transformer(nn.Module):
    def __init__(self, d_model=64, nhead=4, num_layers=3, num_frequencies=8):
        super().__init__()
        self.fourier = FourierFeatureEncoder(input_dim=2, num_frequencies=num_frequencies, include_input=True)
        input_dim = self.fourier.output_dim
        self.input_proj = nn.Linear(input_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_proj = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
            nn.Softplus()
        )

    def forward(self, x):
        feat = self.fourier(x)
        feat = self.input_proj(feat)
        feat = feat.unsqueeze(1)        # (batch, 1, d_model)
        out = self.transformer(feat)
        out = out.squeeze(1)
        return self.output_proj(out)

# ========================= 工厂函数 =========================
def create_flow_net(use_transformer):
    if use_transformer:
        return MultiScalePINN_Transformer().to(device)
    else:
        return MultiScalePINN_MLP().to(device)

def create_concentration_net(use_transformer):
    if use_transformer:
        return NCMNet_Transformer().to(device)
    else:
        return NCMNet_MLP().to(device)

# ========================= 1. 求解速度场（u,v,p） =========================
print("阶段 1: 使用", "Transformer" if USE_TRANSFORMER_FLOW else "多尺度MLP", "求解流场 (u, v, p)...")
pinn_net = create_flow_net(USE_TRANSFORMER_FLOW)
optimizer_p = optim.Adam(pinn_net.parameters(), lr=lr_p)

# 边界点和内部点
num_bc, num_f = 5000, 50000
bc_x = torch.cat([torch.rand(num_bc) * L, torch.rand(num_bc) * L, torch.zeros(num_bc), torch.ones(num_bc) * L]).to(device)
bc_y = torch.cat([torch.zeros(num_bc), torch.ones(num_bc) * L, torch.rand(num_bc) * L, torch.rand(num_bc) * L]).to(device)
bc_pts = torch.stack([bc_x, bc_y], dim=1)
f_pts = (torch.rand(num_f, 2) * L).to(device)

u_prev, v_prev, p_prev = None, None, None

for epoch in range(epochs_pinn):
    optimizer_p.zero_grad()

    # 边界条件
    pred_bc = pinn_net(bc_pts)
    u_bc, v_bc, p_bc = pred_bc[:, 0:1], pred_bc[:, 1:2], pred_bc[:, 2:3]
    loss_bc = torch.mean((u_bc - exact_u(bc_x, bc_y).view(-1, 1))**2 +
                         (v_bc - exact_v(bc_x, bc_y).view(-1, 1))**2 +
                         (p_bc - exact_p(bc_x, bc_y).view(-1, 1))**2)

    # PDE残差
    f_pts.requires_grad = True
    pred_f = pinn_net(f_pts)
    u_f, v_f, p_f = pred_f[:, 0:1], pred_f[:, 1:2], pred_f[:, 2:3]

    du_dxy = torch.autograd.grad(u_f, f_pts, grad_outputs=torch.ones_like(u_f), create_graph=True)[0]
    dv_dxy = torch.autograd.grad(v_f, f_pts, grad_outputs=torch.ones_like(v_f), create_graph=True)[0]
    dp_dxy = torch.autograd.grad(p_f, f_pts, grad_outputs=torch.ones_like(p_f), create_graph=True)[0]

    du_dx, dv_dy = du_dxy[:, 0:1], dv_dxy[:, 1:2]
    dp_dx, dp_dy = dp_dxy[:, 0:1], dp_dxy[:, 1:2]

    fx_pts, fy_pts = f_pts[:, 0], f_pts[:, 1]

    res_mass = du_dx + dv_dy - source_g(fx_pts, fy_pts).view(-1, 1)
    res_u = u_f + (kappa_x / mu) * dp_dx - source_f_u(fx_pts, fy_pts).view(-1, 1)
    res_v = (mu / kappa_y) * v_f + dp_dy - (mu / kappa_y) * source_f_v(fx_pts, fy_pts).view(-1, 1)

    # Scale-PINN校正
    if u_prev is not None:
        S_u = (u_f - u_prev) / tau_sc
        S_v = (v_f - v_prev) / tau_sc
        S_p = (p_f - p_prev) / tau_sc
    else:
        S_u = S_v = S_p = 0.0

    loss_pde = torch.mean((res_mass + S_p)**2 + (res_u + S_u)**2 + (res_v + S_v)**2)
    loss = 10 * loss_bc + loss_pde
    loss.backward()
    optimizer_p.step()

    u_prev = u_f.detach()
    v_prev = v_f.detach()
    p_prev = p_f.detach()

    if (epoch + 1) % 1000 == 0:
        print(f"Scale-PINN Epoch {epoch+1}/{epochs_pinn}, Loss BC: {loss_bc.item():.2e}, Loss PDE: {loss_pde.item():.2e}")

# ========================= 速度场可视化 =========================
print("\n阶段 2: 预测流场可视化...")
pinn_net.eval()
with torch.no_grad():
    pred_grid = pinn_net(pts)
    u_pred = pred_grid[:, 0:1]
    v_pred = pred_grid[:, 1:2]
    p_pred = pred_grid[:, 2:3]

u_ex_grid = exact_u(pts[:, 0], pts[:, 1]).cpu().numpy().reshape(N, N)
v_ex_grid = exact_v(pts[:, 0], pts[:, 1]).cpu().numpy().reshape(N, N)
u_pr_grid = u_pred.cpu().numpy().reshape(N, N)
v_pr_grid = v_pred.cpu().numpy().reshape(N, N)
p_pr_grid = p_pred.cpu().numpy().reshape(N, N)

fig_v, axes_v = plt.subplots(1, 3, figsize=(18, 5))
skip = 4
X_np, Y_np = X.cpu().numpy(), Y.cpu().numpy()
axes_v[0].quiver(X_np[::skip, ::skip], Y_np[::skip, ::skip],
                 u_ex_grid[::skip, ::skip], v_ex_grid[::skip, ::skip], color='b')
axes_v[0].set_title("Exact Velocity Field (u, v)")
axes_v[1].quiver(X_np[::skip, ::skip], Y_np[::skip, ::skip],
                 u_pr_grid[::skip, ::skip], v_pr_grid[::skip, ::skip], color='r')
axes_v[1].set_title("Predicted Velocity Field")
err_u, err_v = u_pr_grid - u_ex_grid, v_pr_grid - v_ex_grid
axes_v[2].quiver(X_np[::skip, ::skip], Y_np[::skip, ::skip],
                 err_u[::skip, ::skip], err_v[::skip, ::skip], color='g')
axes_v[2].set_title("Velocity Field Error")
plt.tight_layout()
plt.show()

# ========================= 扩散矩阵构建 =========================
def build_diffusion_matrix_sparse(N, dt, D, h):
    size = N * N
    A = lil_matrix((size, size))
    coef = dt * D / (h ** 2)
    A.setdiag(1.0)
    for i in range(1, N-1):
        for j in range(1, N-1):
            row = i * N + j
            A[row, row] += 4 * coef
            A[row, row-1] = -coef
            A[row, row+1] = -coef
            A[row, row-N] = -coef
            A[row, row+N] = -coef
    return A.tocsr()

A_diff_sparse = build_diffusion_matrix_sparse(N, dt, D, h)

# ========================= 3. 浓度网络初始化 =========================
print("\n阶段 3: 预训练浓度初始时刻 (t=0)...")
net_c = create_concentration_net(USE_TRANSFORMER_CONC)
optimizer_c = optim.Adam(net_c.parameters(), lr=lr_ncm)

C_prev = exact_c(0.0, X, Y).to(device)
C_prev_flat = C_prev.view(-1, 1)

for epoch in range(epochs_init):
    optimizer_c.zero_grad()
    pred_c = net_c(pts)
    loss = torch.nn.functional.mse_loss(pred_c, C_prev_flat)
    loss.backward()
    optimizer_c.step()

# ========================= 4. NCM-FEM 耦合时间推进 =========================
print("\n阶段 4: 开始 NCM-FEM 耦合时间推进 (加入源项 S)...")
for step in range(1, num_steps + 1):
    current_time = step * dt
    net_c_prev = copy.deepcopy(net_c)
    for param in net_c_prev.parameters():
        param.requires_grad = False

    # 对流特征线回溯
    velocity_field = torch.cat([u_pred, v_pred], dim=1)   # 使用之前求解的速度场
    pts_dep = pts - velocity_field * dt
    C_target = net_c_prev(pts_dep).detach()

    # 拟合浓度场（NCM步骤）
    for epoch in range(epochs_ncm):
        optimizer_c.zero_grad()
        pred_c = net_c(pts)
        loss_adv = torch.nn.functional.mse_loss(pred_c, C_target)
        loss_adv.backward()
        optimizer_c.step()

    C_star_flat = net_c(pts).detach().cpu().numpy().flatten()

    # 扩散与源项
    S_np = source_S(current_time, pts[:, 0], pts[:, 1]).cpu().numpy()
    RHS = C_star_flat + dt * S_np
    C_new_np = spsolve(A_diff_sparse, RHS)
    C_new = torch.from_numpy(C_new_np).to(device, dtype=torch.float32)
    C_prev = C_new.view(N, N)

    # 闭环同步
    C_new_flat = C_new.view(-1, 1).detach()
    for epoch in range(epochs_sync):
        optimizer_c.zero_grad()
        pred_c = net_c(pts)
        loss_sync = torch.nn.functional.mse_loss(pred_c, C_new_flat)
        loss_sync.backward()
        optimizer_c.step()

    if step % 5 == 0 or step == num_steps:
        print(f"Step {step}/{num_steps}, Time = {current_time:.4f}, NCM Loss = {loss_adv.item():.2e}")

# ========================= 5. 最终绘图与误差 =========================
C_exact = exact_c(T_end, X.to(device), Y.to(device))
C_pred = C_prev
Error = torch.abs(C_exact - C_pred)

C_exact_np = C_exact.cpu().numpy()
C_pred_np = C_pred.cpu().numpy()
Error_np = Error.cpu().numpy()

l2_error = np.linalg.norm(C_exact_np - C_pred_np) / np.linalg.norm(C_exact_np)
print(f"\n=====================================")
print(f"Final Relative L2 Error of Concentration (c): {l2_error:.4%}")
print(f"=====================================")

fig, axes = plt.subplots(1, 4, figsize=(20, 4))

im0 = axes[0].pcolormesh(X_np, Y_np, p_pr_grid, shading='auto', cmap='coolwarm')
axes[0].set_title('Scale-PINN Predicted Pressure p(x,y)')
fig.colorbar(im0, ax=axes[0])

im1 = axes[1].pcolormesh(X_np, Y_np, C_pred_np, shading='auto', cmap='viridis')
axes[1].set_title(f'NCM-FEM Predicted c (t={T_end})')
fig.colorbar(im1, ax=axes[1])

im2 = axes[2].pcolormesh(X_np, Y_np, C_exact_np, shading='auto', cmap='viridis')
axes[2].set_title(f'Exact Solution c (t={T_end})')
fig.colorbar(im2, ax=axes[2])

im3 = axes[3].pcolormesh(X_np, Y_np, Error_np, shading='auto', cmap='magma')
axes[3].set_title('Absolute Error of c')
fig.colorbar(im3, ax=axes[3])

plt.tight_layout()
plt.show()