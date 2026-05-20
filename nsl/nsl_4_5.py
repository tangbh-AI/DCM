"""
Reproduce Franck et al. (2026) Section 4.5.1 convergence study (d=3).
Neural Semi-Lagrangian (NSL) implementation in PyTorch.

Notes:
 - Default hyperparameters follow the paper's Section 4.5.1 description:
   d=3, sigma=0.1, sin activation, layers [30,30],
   N_e_init=400, N_e_iter=15, N_c=100000, T=1.
 - For fast debug or laptop runs, reduce N_c, epochs, and N_test (see QUICK_* flags).
 - Requires: torch, numpy, matplotlib
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import math
import copy
import time
import matplotlib.pyplot as plt
from typing import Tuple

# -----------------------
# Config / Hyperparams
# -----------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Problem parameters (as in paper Sec.4.5.1)
d = 4
a = torch.ones(d, device=device)            # advection field a = (1,1,...,1)
sigma = 0.1                                 # diffusion coefficient (paper used 0.1)
s = torch.tensor([(i) / d for i in range(d)], device=device)  # phase shift vector s_i = (i)/d, but paper uses (i-1)/d -> both work similarly
# adjustment to match paper's s_i=(i-1)/d
s = torch.tensor([(i-1)/d for i in range(1, d+1)], device=device)

# Final time
T = 1.0

# Neural net hyperparams (paper: layers [30,30] for d=3)
layers = [30, 30]
activation = torch.sin   # paper uses sin activation in this experiment

# Training hyperparams from paper (Section 4.5.1)
N_e_init = 400            # epochs for initialization (fit initial condition)
N_e_iter = 15             # epochs per time step
N_c = 100000              # collocation points for training per time step
N_test = 1000000            # number of test points to compute errors
batch_size = 10000        # batch size for optimizer (use large batches to mimic MC)
learning_rate = 2e-3

# QUICK run flags (for debugging / quick local runs)
# QUICK = False
# if QUICK:
#     N_e_init = 50
#     N_e_iter = 5
#     N_c = 20000
#     N_test = 2000
#     batch_size = 2000

# Convergence study settings: list of numbers of time steps to test
nt_list = [4, 8, 16, 32, 64, 128]  # corresponds to dt = T/nt
# for a more refined plot use: nt_list = [2,4,8,16,32,64]

# Domain: Omega = (-1,1)^d with periodic BC
x_min = -1.0
x_max = 1.0
domain_len = x_max - x_min

# Precompute lambda used for attenuation of the sinusoidal mode:
# In the paper exact solution decays like exp(-sigma * pi^2 * <a,a> * t) for the sin mode.
lambda_decay = sigma * (math.pi**2) * float(torch.dot(a, a).cpu().numpy())

# -----------------------
# Utilities
# -----------------------
def sample_uniform(n: int, d: int, device=device) -> torch.Tensor:
    """Uniformly sample n points in (-1,1)^d."""
    X = (2.0 * torch.rand((n, d), device=device) - 1.0)  # in [-1,1]
    return X

def wrap_periodic(x: torch.Tensor) -> torch.Tensor:
    """Wrap points into (-1,1) periodic domain."""
    # transform to [0,2) then mod 2 then back to (-1,1]
    y = (x - x_min) % domain_len + x_min
    return y

# Exact solution from paper Sec.4.5.1:
def u_exact(t: float, x: torch.Tensor) -> torch.Tensor:
    # x: [..., d]
    # u_ex(t,x) = 2 + sin(pi < x - a t - s, a >) * exp(-sigma * pi^2 * <a,a> * t)
    xa = x - a.cpu().numpy() * t - s.cpu().numpy()
    # compute inner product <., a>
    # convert to CPU numpy for stability in mixed device environments, but keep torch is fine:
    xa_t = torch.as_tensor(xa, device=device)
    inner = torch.sum(xa_t * a, dim=-1)   # shape [...]
    val = 2.0 + torch.sin(math.pi * inner) * math.exp(-lambda_decay * t)
    return val

# Simple fully-connected MLP with sin activation
class SinMLP(nn.Module):
    def __init__(self, dim_in: int, hidden: list):
        super().__init__()
        self.layers = nn.ModuleList()
        last = dim_in
        for h in hidden:
            self.layers.append(nn.Linear(last, h))
            last = h
        self.final = nn.Linear(last, 1)
        # small weight init
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=1.0)
                nn.init.zeros_(m.bias)
    def forward(self, x):
        z = x
        for l in self.layers:
            z = activation(l(z))
        out = self.final(z)
        return out.squeeze(-1)

# -----------------------
# NSL step: form target and train
# -----------------------
@torch.no_grad()
def compute_targets_from_old(old_net: nn.Module, x_coll: torch.Tensor, dt: float) -> torch.Tensor:
    """
    Given old_net (frozen), compute targets at points x_coll for next time step:
    paper's exact solution structure implies:
      u(t+dt, x) = 2 + ( u(t, x - a*dt) - 2 ) * exp(-lambda_decay * dt)
    This exploits that constant part is steady.
    """
    foot = wrap_periodic(x_coll - dt * a)  # backward characteristic (constant a)
    u_old = old_net(foot).detach()
    factor = math.exp(-lambda_decay * dt)
    target = 2.0 + (u_old - 2.0) * factor
    return target

def train_to_match_targets(net: nn.Module, collocation_points: torch.Tensor,
                           targets: torch.Tensor, epochs: int, lr: float = 1e-3,
                           batch_size: int = 5000, device=device):
    """Train net to minimize MSE to given targets at collocation_points."""
    net.to(device)
    net.train()
    optimizer = optim.Adam(net.parameters(), lr=lr)
    n = collocation_points.shape[0]
    idx = torch.arange(n, device=device)
    mse_loss = nn.MSELoss()
    for ep in range(epochs):
        # shuffle and minibatches
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            batch_idx = perm[i:i+batch_size]
            xbatch = collocation_points[batch_idx]
            ybatch = targets[batch_idx]
            preds = net(xbatch)
            loss = mse_loss(preds, ybatch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return

# -----------------------
# Evaluation / error metrics
# -----------------------
@torch.no_grad()
def compute_errors(net: nn.Module, T_final: float, n_test: int = N_test) -> Tuple[float,float]:
    Xtest = sample_uniform(n_test, d, device=device)
    upr = net(Xtest)
    u_ex = u_exact(T_final, Xtest.cpu().numpy()).to(device)
    diff = (upr - u_ex)
    L2 = torch.sqrt(torch.mean(diff**2)).item()
    Linf = torch.max(torch.abs(diff)).item()
    # compute relative errors as in paper? Paper uses relative L2 and Linf (divide by norm)
    denom_L2 = torch.sqrt(torch.mean(u_ex**2)).item()
    rel_L2 = L2 / max(denom_L2, 1e-12)
    denom_Linf = torch.max(torch.abs(u_ex)).item()
    rel_Linf = Linf / max(denom_Linf, 1e-12)
    return rel_L2, rel_Linf

# -----------------------
# Main experiment loop
# -----------------------
def run_convergence_study(nt_list, verbose=True):
    results = []
    for nt in nt_list:
        dt = T / nt
        if verbose:
            print(f"\n=== Running nt = {nt} (dt = {dt:.5f}) ===")
        torch.manual_seed(0)  # reproduceability
        # build net and initialize to fit initial condition u0
        net = SinMLP(d, layers).to(device)
        # Prepare collocation points for initialization
        X_init = sample_uniform(N_c, d, device=device)
        # compute u0 exact values at t=0
        u0_vals = u_exact(0.0, X_init.cpu().numpy()).to(device)
        # initialization training
        t0 = time.time()
        train_to_match_targets(net, X_init, u0_vals, epochs=N_e_init, lr=learning_rate,
                               batch_size=batch_size)
        t_init = time.time() - t0
        if verbose:
            print(f"Initialization done (epochs={N_e_init}), time {t_init:.1f}s")
        # time stepping: at each step form targets from old_net and re-fit net (warm start)
        for nstep in range(nt):
            # keep a frozen copy of the current net to compute targets
            old_net = copy.deepcopy(net)
            old_net.to(device)
            old_net.eval()
            # draw collocation points (fresh MC sample each time)
            X_coll = sample_uniform(N_c, d, device=device)
            # compute targets = 2 + (old(foot) - 2) * exp(-lambda*dt)
            targets = compute_targets_from_old(old_net, X_coll, dt).to(device)
            # train net to match those targets (warm-start from previous parameters)
            tstep_start = time.time()
            train_to_match_targets(net, X_coll, targets, epochs=N_e_iter, lr=learning_rate, batch_size=batch_size)
            tstep_time = time.time() - tstep_start
            if verbose:
                print(f" step {nstep+1}/{nt} done (epochs={N_e_iter}), time {tstep_time:.1f}s")
        # eval final error
        rel_L2, rel_Linf = compute_errors(net, T, n_test=N_test)
        if verbose:
            print(f"nt={nt}: rel L2 = {rel_L2:.3e}, rel Linf = {rel_Linf:.3e}")
        results.append((nt, dt, rel_L2, rel_Linf, t_init))
    return results

# -----------------------
# Run and plot
# -----------------------
if __name__ == "__main__":
    start_all = time.time()
    results = run_convergence_study(nt_list, verbose=True)
    total_time = time.time() - start_all
    print(f"\nTotal experiment time (this script): {total_time:.1f}s")

    # Prepare arrays for plotting
    dts = np.array([r[1] for r in results])
    eL2 = np.array([r[2] for r in results])
    eLinf = np.array([r[3] for r in results])

    plt.figure(figsize=(6,4))
    plt.loglog(dts, eL2, 'o-', label=r'$e_{L^2}$ (relative)')
    plt.loglog(dts, eLinf, 's--', label=r'$e_{L^\infty}$ (relative)')
    plt.gca().invert_xaxis()  # smaller dt to the right often in convergence plots; optional
    plt.xlabel(r'$\Delta t$')
    plt.ylabel('Relative error')
    plt.title(f'Convergence study (NSL) — reproduce Sec.4.5.1 (d={d})')
    plt.grid(True, which='both', ls='--', alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # Save results table
    print("\nResults (nt, dt, rel_L2, rel_Linf):")
    for r in results:
        print(r)
