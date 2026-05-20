import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from tqdm import tqdm

# =========================================================
# Device
# =========================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

epochs = 30000

# =========================================================
# Network
# =========================================================
class SimpleNet(nn.Module):
    def __init__(self, in_dim=2, out_dim=1, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, out_dim)
        )

    def forward(self, x):
        return self.net(x)

# =========================================================
# Darcy PINN
# =========================================================
def solve_darcy(num_pts=10000):
    p_net = SimpleNet(2, 1).to(device)
    optimizer = torch.optim.Adam(p_net.parameters(), lr=1e-3)

    x = torch.rand(num_pts, 2, device=device, requires_grad=True)

    for _ in tqdm(range(epochs), desc="Darcy PINN"):
        optimizer.zero_grad()

        p = p_net(x)
        grad_p = torch.autograd.grad(p.sum(), x, create_graph=True)[0]
        u = -grad_p

        p_xx = torch.autograd.grad(u[:, 0].sum(), x, create_graph=True)[0][:, 0]
        p_yy = torch.autograd.grad(u[:, 1].sum(), x, create_graph=True)[0][:, 1]

        loss_pde = torch.mean((p_xx + p_yy) ** 2)

        x_b0 = torch.stack(
            [torch.zeros(100, device=device),
             torch.rand(100, device=device)], dim=1)
        x_b1 = torch.stack(
            [torch.ones(100, device=device),
             torch.rand(100, device=device)], dim=1)

        loss_bc = (
            torch.mean((p_net(x_b0) - 1) ** 2)
            + torch.mean(p_net(x_b1) ** 2)
        )

        loss = loss_pde + 10 * loss_bc
        loss.backward()
        optimizer.step()

    return p_net

# =========================================================
# NSL step
# =========================================================
def run_nsl_step(c_net, p_net, dt, D, num_pts=20000):
    c_prev = SimpleNet(2, 1).to(device)
    c_prev.load_state_dict(c_net.state_dict())
    c_prev.eval()

    optimizer = torch.optim.Adam(c_net.parameters(), lr=1e-3)

    x = torch.rand(num_pts, 2, device=device)

    x_req = x.clone().detach().requires_grad_(True)
    p = p_net(x_req)
    u = -torch.autograd.grad(p.sum(), x_req)[0].detach()

    diff_dist = torch.sqrt(torch.tensor(4 * D * dt, device=device))
    offsets = torch.tensor([[1,0],[-1,0],[0,1],[0,-1]],
                           dtype=torch.float32, device=device)

    for _ in tqdm(range(20000), desc="NSL step"):
        optimizer.zero_grad()
        c_next = c_net(x)

        rhs = 0.0
        for i in range(4):
            foot = x - u * dt + diff_dist * offsets[i]
            foot = torch.clamp(foot, 0.0, 1.0)
            rhs += c_prev(foot)

        rhs /= 4.0
        loss = torch.mean((c_next - rhs) ** 2)
        loss.backward()
        optimizer.step()

# =========================================================
# Main
# =========================================================
if __name__ == "__main__":
    p_net = solve_darcy()

    c_net = SimpleNet(2, 1).to(device)

    x0, y0 = 0.3, 0.5
    sigma2 = 0.01

    x_train = torch.rand(5000, 2, device=device)
    y_init = torch.exp(
        -((x_train[:, 0] - x0) ** 2
          + (x_train[:, 1] - y0) ** 2) / sigma2
    ).view(-1, 1)

    opt_init = torch.optim.Adam(c_net.parameters(), lr=1e-3)
    for _ in tqdm(range(20000), desc="Init fit"):
        opt_init.zero_grad()
        loss = torch.mean((c_net(x_train) - y_init) ** 2)
        loss.backward()
        opt_init.step()

    dt, D = 0.01, 0.01
    n_steps = 50

    for k in range(n_steps):
        run_nsl_step(c_net, p_net, dt, D)
        print(f"Time step {k+1} finished")

    # =====================================================
    # Visualization
    # =====================================================
    t = n_steps * dt
    N = 100

    xx, yy = torch.meshgrid(
        torch.linspace(0, 1, N, device=device),
        torch.linspace(0, 1, N, device=device),
        indexing='ij'
    )
    grid = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)

    with torch.no_grad():
        c_num = c_net(grid).reshape(N, N)

        denom = sigma2 + 4 * D * t
        c_exact = (sigma2 / denom) * torch.exp(
            -((xx - x0 - t) ** 2 + (yy - y0 - t) ** 2) / denom
        )

        err = torch.abs(c_num - c_exact)

    c_num = c_num.cpu()
    c_exact = c_exact.cpu()
    err = err.cpu()

    plt.figure(figsize=(15, 4))

    plt.subplot(1, 3, 1)
    plt.title("Numerical solution")
    plt.imshow(c_num.T, origin="lower", extent=(0,1,0,1))
    plt.colorbar()

    plt.subplot(1, 3, 2)
    plt.title("Exact solution")
    plt.imshow(c_exact.T, origin="lower", extent=(0,1,0,1))
    plt.colorbar()

    plt.subplot(1, 3, 3)
    plt.title("Absolute error")
    plt.imshow(err.T, origin="lower", extent=(0,1,0,1))
    plt.colorbar()

    plt.tight_layout()
    plt.show()
