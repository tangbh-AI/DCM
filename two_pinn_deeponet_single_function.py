# deeponet_char_solver.py
# 端到端示例：学习 PDE 特征线上的解算子（PI-DeepONet 风格）
# 说明见上文。将文件另存并在有 PyTorch、SymPy、matplotlib 的环境下运行。

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import sympy as sp
import os
from tqdm import tqdm

# -------------------------
# 配置
# -------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)
np.random.seed(0)

# Domain
x_min, x_max = -1.0, 1.0
t_min, t_max = 0.0, 1.0

# sensors
num_x_sensors = 100       # 用于编码 u0 和 b（空间采样点数量）
num_t_snapshots_for_f = 10 # 将 f 在这几个时间快照上采样，拼到 branch 输入里（可扩展）

# model / training hyperparams
char_branch_hidden = [128, 128, 128]
char_trunk_hidden = [128, 128, 128]
u_branch_hidden = [128, 128, 128, 100]
u_trunk_hidden = [128, 128, 128, 100]

epochs = 10000          # 演示用，训练时间较短；真实训练请增大
batch_size = 100
lr = 0.001

results_dir = "results"
os.makedirs(results_dir, exist_ok=True)

# -------------------------
# 小 MLP builder
# -------------------------
def build_mlp(layer_sizes, activation=nn.Tanh):
    layers = []
    for i in range(len(layer_sizes)-1):
        layers.append(nn.Linear(layer_sizes[i], layer_sizes[i+1]))
        if i < len(layer_sizes)-2:
            layers.append(activation())
    return nn.Sequential(*layers)

# -------------------------
# DeepONet 模块
# -------------------------
class DeepONetBranch(nn.Module):
    def __init__(self, in_dim, hidden):
        super().__init__()
        self.net = build_mlp([in_dim] + hidden + [hidden[-1]])
    def forward(self, x):
        return self.net(x)

class DeepONetTrunk(nn.Module):
    def __init__(self, in_dim, hidden):
        super().__init__()
        self.net = build_mlp([in_dim] + hidden + [hidden[-1]])
    def forward(self, x):
        return self.net(x)

class CharDeepONet(nn.Module):
    def __init__(self, b_sensor_dim, trunk_hidden, branch_hidden):
        super().__init__()
        self.branch = DeepONetBranch(b_sensor_dim, branch_hidden)
        self.trunk = DeepONetTrunk(2, trunk_hidden)
    def forward(self, b_sensor, x0, t):
        branch_out = self.branch(b_sensor)
        trunk_in = torch.cat([x0, t], dim=-1)
        trunk_out = self.trunk(trunk_in)
        return torch.sum(branch_out * trunk_out, dim=-1, keepdim=True)

class USolverDeepONet(nn.Module):
    def __init__(self, uf_sensor_dim, trunk_hidden, branch_hidden):
        super().__init__()
        self.branch = DeepONetBranch(uf_sensor_dim, branch_hidden)
        self.trunk = DeepONetTrunk(2, trunk_hidden)
    def forward(self, uf_sensor, x, t):
        branch_out = self.branch(uf_sensor)
        trunk_in = torch.cat([x, t], dim=-1)
        trunk_out = self.trunk(trunk_in)
        return torch.sum(branch_out * trunk_out, dim=-1, keepdim=True)

# -------------------------
# 用 sympy 生成样例 (u, b) 并计算 f = u_t + b u_x
# 这里给出一个验证用例：b=cost, u(x,t) = sin(pi*(x - t)) -> f = 0
# 你可以用 sympy 构建你想要的函数集并批量训练（见后面的建议）
# -------------------------
x_sp, t_sp = sp.symbols('x t')
u_expr = sp.sin(sp.pi*(x_sp - t_sp))  # analytical example
b_expr = sp.cos(t_sp)                # constant advection
# 计算 f
f_expr = sp.simplify(sp.diff(u_expr, t_sp) + b_expr * sp.diff(u_expr, x_sp))
# lambdify
u_fun = sp.lambdify((x_sp, t_sp), u_expr, 'numpy')
u0_fun = sp.lambdify((x_sp,), sp.simplify(u_expr.subs(t_sp, 0)), 'numpy')
b_fun = sp.lambdify((x_sp, t_sp), b_expr, 'numpy')
f_fun = sp.lambdify((x_sp, t_sp), f_expr, 'numpy')

# -------------------------
# 传感器采样（对 u0 在 x 上采样；对 f 在多个 t 快照上采样；对 b 在 x 上传感）
# 说明：如果 b = b(x,t) 随 t 变化，建议在 branch 编码中也采若干 t 快照（或使用傅里叶/NN 对 b 做更丰富的编码）
# -------------------------
x_sensors = np.linspace(x_min, x_max, num_x_sensors)
u0_vals = np.asarray(u0_fun(x_sensors)).astype(np.float32).reshape(1, -1)  # [1, num_x_sensors]
b_vals  = np.asarray(b_fun(x_sensors, 0 * x_sensors)).astype(np.float32).reshape(1, -1)  # [1, num_x_sensors]
t_snapshots = np.linspace(t_min, t_max, num_t_snapshots_for_f)
f_samples = [np.asarray(f_fun(x_sensors, tt * np.ones_like(x_sensors))).astype(np.float32) for tt in t_snapshots]
f_concat = np.stack(f_samples, axis=0).reshape(-1)  # flatten f snapshots
uf_branch = np.concatenate([u0_vals.reshape(-1), f_concat], axis=0).astype(np.float32)

# 转为 torch tensors（replicate 时在 batch 中 repeat）
b_sensor_t = torch.tensor(b_vals, dtype=torch.float32, device=device)
u0_sensor_t = torch.tensor(u0_vals, dtype=torch.float32, device=device)
uf_sensor_t = torch.tensor(uf_branch[np.newaxis, :], dtype=torch.float32, device=device)

# -------------------------
# 实例化网络
# -------------------------
b_dim = b_sensor_t.shape[1]
uf_dim = uf_sensor_t.shape[1]

char_net = CharDeepONet(b_dim, char_trunk_hidden, char_branch_hidden).to(device)
u_net = USolverDeepONet(uf_dim, u_trunk_hidden, u_branch_hidden).to(device)

# -------------------------
# 训练数据：采样许多 (x0, t) 对来训练 operator
# -------------------------
def make_training_samples(n_samples):
    x0 = np.random.uniform(x_min, x_max, size=(n_samples,1)).astype(np.float32)
    t  = np.random.uniform(0.0, t_max, size=(n_samples,1)).astype(np.float32)
    return x0, t

x0_all, t_all = make_training_samples(2000)
x0_all_t = torch.tensor(x0_all, dtype=torch.float32, device=device)
t_all_t  = torch.tensor(t_all, dtype=torch.float32, device=device)

# helper for evaluating analytic b/f/u0
def eval_fun_np(fun, x_torch, t_torch):
    x_np = x_torch.detach().cpu().numpy().reshape(-1)
    t_np = t_torch.detach().cpu().numpy().reshape(-1)
    val = fun(x_np, t_np)
    val = np.asarray(val)
    return torch.tensor(val.reshape(-1,1), dtype=torch.float32, device=device)

def eval_u0_np(fun_u0, x_torch):
    x_np = x_torch.detach().cpu().numpy().reshape(-1)
    val = fun_u0(x_np)
    val = np.asarray(val)
    return torch.tensor(val.reshape(-1,1), dtype=torch.float32, device=device)

# -------------------------
# 优化器与训练循环（联合训练 char_net 与 u_net）
# -------------------------
optimizer = optim.Adam(list(char_net.parameters()) + list(u_net.parameters()), lr=lr)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=500, gamma=0.8)
loss_history = {'total':[], 'char':[], 'u':[], 'ic_char':[], 'ic_u':[]}

print("Begin training (示例演示，epochs 可增大以提高准确度)...")
for ep in tqdm(range(epochs)):
    perm = np.random.permutation(x0_all_t.shape[0])
    total_epoch = 0.0
    char_epoch = 0.0
    u_epoch = 0.0
    ic_char_epoch = 0.0
    ic_u_epoch = 0.0

    for i in range(0, x0_all_t.shape[0], batch_size):
        idx = perm[i:i+batch_size]
        xb = x0_all_t[idx].clone().requires_grad_(True)  # x0
        tb = t_all_t[idx].clone().requires_grad_(True)   # t (需要对 t 求导来得到 du/dt, dx/dt)

        cur_bs = xb.shape[0]
        # replicate branch sensor encodings
        b_branch_batch = b_sensor_t.repeat(cur_bs, 1)
        uf_branch_batch = uf_sensor_t.repeat(cur_bs, 1)
        u0_branch_batch = u0_sensor_t.repeat(cur_bs, 1)

        # forward char_net => x_char(x0,t)
        x_char = char_net(b_branch_batch, xb, tb)   # [batch,1]

        # dx/dt via autograd
        dx_dt = torch.autograd.grad(outputs=x_char, inputs=tb,
                                    grad_outputs=torch.ones_like(x_char),
                                    create_graph=True, retain_graph=True)[0]
        b_true = eval_fun_np(b_fun, x_char, tb)
        loss_char = torch.mean((dx_dt - b_true)**2)

        # char IC: at t=0, x_char == x0
        t_zero = torch.zeros_like(tb).detach()
        x_char_ic = char_net(b_branch_batch, xb, t_zero)
        loss_ic_char = torch.mean((x_char_ic - xb)**2)

        # forward u_net on (x_char, t)
        u_pred = u_net(uf_branch_batch, x_char, tb)
        # du/dt (this includes chain rule via x_char dependence on t)
        du_dt = torch.autograd.grad(outputs=u_pred, inputs=tb,
                                    grad_outputs=torch.ones_like(u_pred),
                                    create_graph=True, retain_graph=True)[0]
        f_true = eval_fun_np(f_fun, x_char, tb)
        loss_u = torch.mean((du_dt - f_true)**2)

        # u IC: at t=0, u_pred(x0,0) == u0(x0)
        u_pred_ic = u_net(uf_branch_batch, x_char_ic, t_zero)
        u0_true = eval_u0_np(u0_fun, xb)
        loss_ic_u = torch.mean((u_pred_ic - u0_true)**2)

        total_loss = loss_char + loss_u + 0.1 * loss_ic_char + 0.1 * loss_ic_u

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        total_epoch += total_loss.item() * cur_bs
        char_epoch += loss_char.item() * cur_bs
        u_epoch += loss_u.item() * cur_bs
        ic_char_epoch += loss_ic_char.item() * cur_bs
        ic_u_epoch += loss_ic_u.item() * cur_bs

    scheduler.step()

    N = x0_all_t.shape[0]
    loss_history['total'].append(total_epoch / N)
    loss_history['char'].append(char_epoch / N)
    loss_history['u'].append(u_epoch / N)
    loss_history['ic_char'].append(ic_char_epoch / N)
    loss_history['ic_u'].append(ic_u_epoch / N)

    if ep % max(1, epochs//10) == 0:
        print(f"Epoch {ep}: total {loss_history['total'][-1]:.3e}, char {loss_history['char'][-1]:.3e}, u {loss_history['u'][-1]:.3e}")

print("Training done.")

# -------------------------
# 评估：绘制特征线与 u 的比较（把 x0 的若干条特征线画出，比较 u_pred 与 u_true）
# -------------------------
nx, nt = 101, 51
x_grid = np.linspace(x_min, x_max, nx)
t_grid = np.linspace(t_min, t_max, nt)
X, T = np.meshgrid(x_grid, t_grid, indexing='xy')

# 先用很多 x0 采样计算 char_map(x0,t)
x0_samples = np.linspace(x_min, x_max, 300).reshape(-1,1).astype(np.float32)
x0_torch_full = torch.tensor(x0_samples, dtype=torch.float32, device=device)

with torch.no_grad():
    char_map = np.zeros((x0_samples.shape[0], len(t_grid)))
    u_on_chars = np.zeros_like(char_map)
    for j, tj in enumerate(t_grid):
        t_t = torch.tensor(np.ones_like(x0_samples) * tj, dtype=torch.float32, device=device).reshape(-1,1)
        b_branch_local = b_sensor_t.repeat(x0_torch_full.shape[0], 1)
        uf_branch_local = uf_sensor_t.repeat(x0_torch_full.shape[0], 1)
        x_char_pred = char_net(b_branch_local, x0_torch_full, t_t).cpu().numpy().reshape(-1)
        char_map[:, j] = x_char_pred
        u_pred_on_char = u_net(uf_branch_local, torch.tensor(x_char_pred.reshape(-1,1), dtype=torch.float32, device=device), t_t).cpu().numpy().reshape(-1)
        u_on_chars[:, j] = u_pred_on_char

# analytical u on grid
u_true_grid = u_fun(X, T)

# 用 characteristic-based predicted u 填充 Grid（插值）
u_pred_grid = np.full_like(u_true_grid, np.nan, dtype=float)
for j in range(len(t_grid)):
    xp = char_map[:, j]
    yp = u_on_chars[:, j]
    sort_idx = np.argsort(xp)
    xp_s = xp[sort_idx]
    yp_s = yp[sort_idx]
    mask = ~np.isnan(xp_s)
    if mask.sum() >= 2:
        u_pred_grid[j,:] = np.interp(x_grid, xp_s[mask], yp_s[mask], left=np.nan, right=np.nan)

# -------------------------
# 绘图
# -------------------------
plt.figure(figsize=(10,8))
plt.subplot(2,2,1)
plt.semilogy(loss_history['total'])
plt.title("Total loss (log scale)")
plt.xlabel("Epoch")

plt.subplot(2,2,2)
plt.plot(loss_history['char'], label='char loss')
plt.plot(loss_history['u'], label='u loss')
plt.legend()
plt.title("Loss components")

plt.subplot(2,2,3)
t_vis_idx = int(0.5 * (len(t_grid)-1))
plt.plot(x_grid, u_true_grid[t_vis_idx,:], label="u true (t=0.5)")
if not np.all(np.isnan(u_pred_grid[t_vis_idx,:])):
    plt.plot(x_grid, u_pred_grid[t_vis_idx,:], label="u pred (t=0.5)")
plt.legend()
plt.title("Solution slice at t=0.5")

plt.subplot(2,2,4)
for k in range(0, char_map.shape[0], max(1, char_map.shape[0]//12)):
    plt.plot(t_grid, char_map[k,:], '-')
plt.title("Predicted characteristic lines")
plt.xlabel("t")

plt.tight_layout()
plt.savefig(os.path.join(results_dir, "deeponet_characteristics_results.png"))
plt.show()

# 保存模型
torch.save({'char_net_state': char_net.state_dict(), 'u_net_state': u_net.state_dict()},
           os.path.join(results_dir, "deeponet_char_u_checkpoint.pth"))

print("Saved results into:", results_dir)
