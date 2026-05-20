import math
import os
import time
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ----------------------------
# 1) Repro settings
# ----------------------------
SEED = 1234
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float64  # double precision like many high-accuracy runs

# Physical parameters for Fig.9
t_final = 2.0
c_param = 0.4
v_param = 0.1

# Domain: cylinder Omega = D1 x [0,2], D1 = unit disk in (x1,x2)
X3_MIN, X3_MAX = 0.0, 2.0

# Training hyperparams (tune if you want even smaller error)
N_TRAIN = 120000          # number of training samples in 3D cylinder
ADAM_EPOCHS = 5000         # Adam steps
ADAM_LR = 2e-3
LBFGS_MAX_ITERS = 600      # LBFGS iterations (strongly helps reach ~1e-4)
BATCH_SIZE = 30000        # for Adam mini-batches

# Plot settings (x3 = 1 plane, like the paper)
X3_SLICE = 1.0
N_PLOT = 35000            # points to render the disk via triangulation
N_DOTS = 6000             # black dots overlay to mimic sampled points


# ----------------------------
# 2) Exact solution from the paper (Section 4.3)
#    u_ex(t,x;c,v) = 1 + exp( - ((x1 - c x01(t))^2 + (x2 - c x02(t))^2 + x03(t)^2) / (2 v^2) )
#    x01(t)=cos(2πt), x02(t)=sin(2πt), x03(t)=((x3 - t) mod 2) - 1
# ----------------------------
def exact_solution_torch(t, x, c, v):
    """
    x: tensor shape (N,3) with columns (x1,x2,x3)
    returns u_ex tensor shape (N,1)
    """
    x1 = x[:, 0:1]
    x2 = x[:, 1:2]
    x3 = x[:, 2:3]

    two_pi = 2.0 * math.pi
    x01 = math.cos(two_pi * t)
    x02 = math.sin(two_pi * t)

    # modulo in torch: remainder for positive modulus
    # x03 = ((x3 - t) % 2) - 1
    x03 = torch.remainder(x3 - t, 2.0) - 1.0

    r2 = (x1 - c * x01) ** 2 + (x2 - c * x02) ** 2 + (x03) ** 2
    u = 1.0 + torch.exp(-r2 / (2.0 * (v ** 2)))
    return u


# ----------------------------
# 3) Sampling utilities
# ----------------------------
def sample_unit_disk(n):
    """
    Uniform sampling in unit disk using polar method:
    r = sqrt(U), theta = 2πV
    """
    u = np.random.rand(n)
    v = np.random.rand(n)
    r = np.sqrt(u)
    theta = 2 * np.pi * v
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    return x, y

def sample_cylinder(n, x3_min=0.0, x3_max=2.0):
    x1, x2 = sample_unit_disk(n)
    x3 = np.random.rand(n) * (x3_max - x3_min) + x3_min
    X = np.stack([x1, x2, x3], axis=1)
    return X


# ----------------------------
# 4) MLP model (tanh)
# ----------------------------
class MLP(nn.Module):
    def __init__(self, in_dim=3, hidden=(60, 60, 60), out_dim=1):
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.Tanh())
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)

        # Xavier init for stability
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)


# ----------------------------
# 5) Train (Adam + LBFGS)
# ----------------------------
def train_supervised():
    # Data
    X_np = sample_cylinder(N_TRAIN, X3_MIN, X3_MAX)
    X = torch.tensor(X_np, dtype=DTYPE, device=device)
    y = exact_solution_torch(t_final, X, c_param, v_param).detach()

    model = MLP(in_dim=3, hidden=(60, 60, 60), out_dim=1).to(device=device, dtype=DTYPE)

    # Adam
    opt = torch.optim.Adam(model.parameters(), lr=ADAM_LR)
    loss_fn = nn.MSELoss()

    t0 = time.time()
    n_batches = max(1, int(math.ceil(N_TRAIN / BATCH_SIZE)))

    for epoch in range(1, ADAM_EPOCHS + 1):
        # shuffle indices each epoch
        perm = torch.randperm(N_TRAIN, device=device)
        epoch_loss = 0.0

        for b in range(n_batches):
            idx = perm[b * BATCH_SIZE : (b + 1) * BATCH_SIZE]
            xb = X[idx]
            yb = y[idx]

            opt.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()

            epoch_loss += loss.item()

        if epoch % 200 == 0 or epoch == 1:
            print(f"[Adam] epoch {epoch:5d}/{ADAM_EPOCHS}, loss={epoch_loss/n_batches:.3e}")

    print(f"Adam done in {time.time() - t0:.1f}s")

    # LBFGS refinement (full batch)
    lbfgs = torch.optim.LBFGS(
        model.parameters(),
        lr=1.0,
        max_iter=LBFGS_MAX_ITERS,
        history_size=100,
        line_search_fn="strong_wolfe",
    )

    def closure():
        lbfgs.zero_grad(set_to_none=True)
        pred = model(X)
        loss = loss_fn(pred, y)
        loss.backward()
        return loss

    t1 = time.time()
    loss_before = float(loss_fn(model(X), y).item())
    print(f"[LBFGS] starting, loss={loss_before:.3e}")
    lbfgs.step(closure)
    loss_after = float(loss_fn(model(X), y).item())
    print(f"[LBFGS] done in {time.time() - t1:.1f}s, loss={loss_after:.3e}")

    return model


# ----------------------------
# 6) Fig.9-like plot on x3=1 plane
# ----------------------------
@torch.no_grad()
def make_fig9_like(model, save_path="fig9_like.png"):
    # sampling points on disk for rendering
    x1, x2 = sample_unit_disk(N_PLOT)
    x3 = np.full_like(x1, X3_SLICE)
    Xp_np = np.stack([x1, x2, x3], axis=1)

    Xp = torch.tensor(Xp_np, dtype=DTYPE, device=device)
    u_ex = exact_solution_torch(t_final, Xp, c_param, v_param).cpu().numpy().reshape(-1)
    u_pr = model(Xp).cpu().numpy().reshape(-1)
    err = np.abs(u_pr - u_ex)

    # black dots (mimic adaptive samples)
    xd1, xd2 = sample_unit_disk(N_DOTS)

    # triangulation for irregular points coloring
    tri = mtri.Triangulation(x1, x2)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)

    # Left: prediction
    tpc0 = axes[0].tripcolor(tri, u_pr, shading="gouraud")
    axes[0].scatter(xd1, xd2, s=2, c="k", alpha=0.25, linewidths=0)
    axes[0].set_aspect("equal", "box")
    axes[0].set_xlim([-1, 1])
    axes[0].set_ylim([-1, 1])
    axes[0].set_title(f"prediction at t={t_final}, x3={X3_SLICE}")
    fig.colorbar(tpc0, ax=axes[0])

    # Right: error
    tpc1 = axes[1].tripcolor(tri, err, shading="gouraud")
    axes[1].scatter(xd1, xd2, s=2, c="k", alpha=0.25, linewidths=0)
    axes[1].set_aspect("equal", "box")
    axes[1].set_xlim([-1, 1])
    axes[1].set_ylim([-1, 1])
    axes[1].set_title(f"abs error at t={t_final}, x3={X3_SLICE}")
    fig.colorbar(tpc1, ax=axes[1])

    # Report quantitative error on this slice
    l2 = np.sqrt(np.mean((u_pr - u_ex) ** 2))
    linf = np.max(np.abs(u_pr - u_ex))
    print(f"[slice x3={X3_SLICE}] L2={l2:.3e}, Linf={linf:.3e}")

    fig.savefig(save_path, dpi=200)
    print(f"Saved: {os.path.abspath(save_path)}")
    plt.show()


def main():
    print("Device:", device, "dtype:", DTYPE)
    model = train_supervised()
    make_fig9_like(model, save_path="fig9_like.png")


if __name__ == "__main__":
    main()
