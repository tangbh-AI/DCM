import torch
import numpy as np
import torch.optim as optim
import torch.nn as nn
from tqdm.autonotebook import tqdm
import os
os.environ['KMP_DUPLICATE_LIB_OK']='True'

np.random.seed(0)
torch.manual_seed(0)

""" 
算例：differential     
-u'' = sin(pi*x)
u(0)=0, u(1)=0
"""

num_sample = 200
t = np.random.uniform(0, 1, size=(num_sample, 1))
x = torch.tensor(t, dtype=torch.float32)
f = torch.sin(torch.pi*x)
u = 1/torch.pi**2 * torch.sin(torch.pi*x)

class PINN(nn.Module): # PINN的所有参数数据类型默认是float32
    def __init__(self, input_dim=1, output_dim=1):
        super(PINN, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim,64),
            nn.Tanh(),
            nn.Linear(64,64),
            nn.Tanh(),
            nn.Linear(64,output_dim),
            nn.ReLU(),
        )

        # nn.init.xavier_uniform_(self.model.weight)
        # nn.init.zeros_(self.model.bias)

    def forward(self, x):
        return self.model(x)


def compute_grad(x):
    x.requires_grad = True
    u = pinn(x)
    u_x = torch.autograd.grad(u,x,grad_outputs=torch.ones_like(u),create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x,x,grad_outputs=torch.ones_like(u_x),create_graph=True)[0]
    residual = - u_xx - f

    return residual

def loss_fn():
    residual = compute_grad(x)
    loss_physics = torch.mean(residual**2)

    u_left = pinn(torch.tensor([0], dtype=torch.float32))
    u_right = pinn(torch.tensor([1],dtype=torch.float32))
    u_left_true = 0
    u_right_true = 0
    loss_bc = (u_left - u_left_true)**2 + (u_right - u_right_true)**2

    loss_all = loss_physics + loss_bc

    return loss_all

pinn = PINN()
optimizer = optim.Adam(pinn.parameters(), lr=0.005)

losses = []

for _ in tqdm(range(5000)):

    loss = loss_fn()
    losses.append(loss.item())

    optimizer.zero_grad()
    loss.backward()

    optimizer.step()

x1 = torch.linspace(0,1,100, dtype=torch.float32).view(-1,1)
u_pred = pinn(x1).flatten()
u_true = torch.sin(torch.pi*x1).flatten()

error = u_true - u_pred
error = error.detach().numpy()
print(np.max(error))
