"""
DeepONet for PDEs using PyTorch with GPU support
Solving: u_t + c * u_x = 0 (Advection Equation)
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import sympy as sp

# =========================================
# Device Configuration
# =========================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# device = torch.device('cpu')
print(f"Using device: {device}")

# Set seeds for reproducibility
torch.manual_seed(0)
np.random.seed(1)

# =========================================
# Hyperparameters
# =========================================
t_domain = [0, 1]
x_domain = [0, 1]
num_points = 100
branch_size = 400  # Number of sensors
query_num = 1000  # Number of query points
num_train_fun = 3000
num_test_fun = 1
gamma = 0.95 ** (1 / 1200)
epochs = 80000
lr = 0.001
width_size = 300
interact_size = 200
depth = 7

# =========================================
# MLP Module
# =========================================
class MLP(nn.Module):
    """Multi-Layer Perceptron"""

    def __init__(self, in_size, out_size, width_size, depth,
                 activation=nn.ReLU(), final_activation=None):
        super().__init__()
        layers = []
        layers.append(nn.Linear(in_size, width_size))
        layers.append(activation)

        for _ in range(depth - 1):
            layers.append(nn.Linear(width_size, width_size))
            layers.append(activation)

        layers.append(nn.Linear(width_size, out_size))
        if final_activation is not None:
            layers.append(final_activation)

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# =========================================
# DeepONet Architecture
# =========================================
class DeepONet(nn.Module):
    """DeepONet for 1D PDE problems"""

    def __init__(self, in_size_branch, width_size, depth, interact_size,
                 activation=nn.ReLU()):
        super().__init__()
        self.branch_net1 = MLP(
            in_size=in_size_branch,
            out_size=interact_size,
            width_size=width_size,
            depth=depth,
            activation=activation
        )
        self.branch_net2 = MLP(
            in_size=in_size_branch,
            out_size=interact_size,
            width_size=width_size,
            depth=depth,
            activation=activation
        )
        self.trunk_net = MLP(
            in_size=2,  # (x, t) coordinates
            out_size=interact_size,
            width_size=width_size,
            depth=depth ,
            activation=activation,
            final_activation=activation
        )
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x_branch1, x_branch2, x_trunk):
        """
        Args:
            x_branch1: Branch network1 input, shape (batch_size, num_sensors)
            x_branch2: Branch network2 input, shape (batch_size, num_sensors)
            x_trunk: Trunk network input, shape (num_query, 2)
        Returns:
            Output shape (batch_size, num_query)
        """
        if x_branch1.dim() == 1:
            x_branch1 = x_branch1.unsqueeze(0)  # Add batch dimension if needed

        if x_branch2.dim() == 1:
            x_branch2 = x_branch1.unsqueeze(0)

        branch_out1 = self.branch_net1(x_branch1)  # (batch_size, interact_size)
        branch_out2 = self.branch_net2(x_branch2)
        trunk_out = self.trunk_net(x_trunk)  # (num_query, interact_size)

        # Compute inner product (batch matrix multiplication)
        inner_product = torch.einsum('ij,ij -> ij',branch_out1, branch_out2)
        final_product = torch.matmul(inner_product, trunk_out.T)

        return final_product + self.bias

# =========================================
# Data Generation
# =========================================
class DataGenerate:
    """Generate training data for DeepONet"""

    def __init__(self, x_d, t_d, num_sensors, num_func, num_query, num_point=100):
        self.x_domain = x_d
        self.t_domain = t_d
        self.num_sensors = num_sensors
        self.num_query = num_query
        self.num_func = num_func

        self.x = np.linspace(x_d[0], x_d[1], num_point)
        self.t = np.linspace(t_d[0], t_d[1], num_point)
        self.x_m, self.t_m = np.meshgrid(self.x, self.t)
        self.x_m = self.x_m.flatten()
        self.t_m = self.t_m.flatten()

        # Sensor locations (fix)
        self.sensor_x = np.random.choice(self.x_m, self.num_sensors, replace=False)
        self.sensor_t = np.random.choice(self.t_m, self.num_sensors, replace=False)

        # Query points (fixed)
        self.query_x = np.random.choice(self.x_m, self.num_query, replace=False)
        self.query_t = np.random.choice(self.t_m, self.num_query, replace=False)

    def generate_sensor(self):
        return self.sensor_x, self.sensor_t

    def generate_data_para_func(self):
        """Generate random parameter functions v(x,t)"""
        x, t = sp.symbols('x t')
        type_fun = ['c', 'cos1', 'cos2', 'sin1', 'sin2', 'exp1', 'exp2', 'x']
        u = []
        idx = np.random.randint(len(type_fun), size=self.num_func)
        for k in range(self.num_func):
            a = np.random.uniform(-3, 3)
            b = np.random.uniform(-3, 3)
            c = np.random.randint(1, 4, size=1)[0]
            if type_fun[idx[k]] == 'cos1':
                u1 = a * sp.cos(sp.pi * x)
            elif type_fun[idx[k]] == 'cos2':
                u1 = b * sp.cos(sp.pi * t)
            elif type_fun[idx[k]] == 'c':
                u1 = a
            elif type_fun[idx[k]] == 'sin1':
                u1 = a * sp.sin(sp.pi * x)
            elif type_fun[idx[k]] == 'sin2':
                u1 = b * sp.sin(sp.pi * t)
            elif type_fun[idx[k]] == 'exp1':
                u1 = a * sp.exp(sp.pi * x)
            elif type_fun[idx[k]] == 'exp2':
                u1 = b * sp.exp(sp.pi * t)
            else:
                u1 = x ** c + a
            u.append(u1)
        return u

    def generate_data_u_func(self):
        """Generate random solution functions u(x,t)"""
        x, t = sp.symbols('x t')
        type_fun = ['cos', 'sin', 'cossin', 'exp', 'exps', 'expc', 'x2']
        idx = np.random.randint(len(type_fun), size=self.num_func)
        u = []
        for k in range(self.num_func):
            a = np.random.uniform(-2, 2)
            b = np.random.uniform(-2, 2)
            c = np.random.randint(1, 4, size=1)[0]
            d = np.random.randint(1, 4, size=1)[0]
            if type_fun[idx[k]] == 'cos':
                u1 = a * sp.cos(sp.pi * x) * sp.cos(sp.pi * t)
            elif type_fun[idx[k]] == 'sin':
                u1 = a * sp.sin(sp.pi * x) * sp.cos(sp.pi * t)
            elif type_fun[idx[k]] == 'cossin':
                u1 = b * sp.cos(sp.pi * (x * t))
            elif type_fun[idx[k]] == 'exp':
                u1 = sp.exp((x - t) ** 2 / c)
            elif type_fun[idx[k]] == 'exps':
                u1 = b * sp.exp(a * x) * sp.sin(sp.pi * t)
            elif type_fun[idx[k]] == 'expc':
                u1 = sp.exp(t) * sp.cos(sp.pi * x)
            else:
                u1 = x ** c * t ** d + a
            u.append(u1)
        return u

    def generate_data_f_with_func(self):
        """Generate PDE residual f = u_t + v*u_x"""
        x, t = sp.symbols('x t')
        u = self.generate_data_u_func()
        v = self.generate_data_para_func()
        f = []
        for k in range(self.num_func):
            u1 = u[k]
            ux = sp.diff(u1, x)
            ut = sp.diff(u1, t)
            f1 = ut + v[k] * ux
            f.append(f1)
        return f, u, v

    def generate_data(self):
        """Generate DeepONet training data"""
        f_sym, u_sym, v_sym = self.generate_data_f_with_func()

        x_sym, t_sym = sp.symbols('x t')

        # branch_input = np.zeros((self.num_func, 2 * self.num_sensors))
        branch_input1 = np.zeros((self.num_func, self.num_sensors))
        branch_input2 = np.zeros((self.num_func, self.num_sensors))
        trunk_input = np.zeros((self.num_query, 2))
        target_output = np.zeros((self.num_func, self.num_query))

        trunk_input[:, 0] = self.query_x
        trunk_input[:, 1] = self.query_t

        for i in range(self.num_func):
            u_func = sp.lambdify((x_sym, t_sym), u_sym[i], 'numpy')
            v_func = sp.lambdify((x_sym, t_sym), v_sym[i], 'numpy')
            f_func = sp.lambdify((x_sym, t_sym), f_sym[i], 'numpy')

            u_vals = u_func(self.sensor_x, self.sensor_t)
            v_vals = v_func(self.sensor_x, self.sensor_t)

            if np.isscalar(u_vals):
                u_vals = np.full(self.num_sensors, u_vals)
            else:
                u_vals = np.asarray(u_vals).flatten()

            if np.isscalar(v_vals):
                v_vals = np.full(self.num_sensors, v_vals)
            else:
                v_vals = np.asarray(v_vals).flatten()

            # branch_input[i, :] = np.concatenate([u_vals, v_vals])
            branch_input1[i, :] = u_vals
            branch_input2[i, :] = v_vals
            target_output[i, :] = f_func(self.query_x, self.query_t)

        return branch_input1, branch_input2, trunk_input, target_output


# =========================================
# Generate Training Data
# =========================================
print("Generating training data...")
data_train = DataGenerate(x_domain, t_domain, branch_size, num_train_fun, query_num)
branch_input_train1, branch_input_train2, trunk_input_train, output_train = data_train.generate_data()

# Convert to PyTorch tensors and move to GPU
branch_input_train1 = torch.from_numpy(branch_input_train1).float().to(device)
branch_input_train2 = torch.from_numpy(branch_input_train2).float().to(device)
trunk_input_train = torch.from_numpy(trunk_input_train).float().to(device)
output_train = torch.from_numpy(output_train).float().to(device)
x_sensor, t_sensor = data_train.generate_sensor()

print(f"Branch input shape: {branch_input_train1.shape}")
print(f"Branch input shape: {branch_input_train2.shape}")
print(f"Trunk input shape: {trunk_input_train.shape}")
print(f"Output shape: {output_train.shape}")

# =========================================
# Initialize Model
# =========================================
model = DeepONet(
    in_size_branch=branch_size,
    width_size=width_size,
    depth=depth,
    interact_size=interact_size
).to(device)

# Count parameters
num_params = sum(p.numel() for p in model.parameters())
print(f"\nNumber of parameters: {num_params:,}")

# =========================================
# Optimizer and Scheduler
# =========================================
# To match optax exponential decay: lr * decay_rate^(step / transition_steps)
# where transition_steps=2000, decay_rate=0.95
optimizer = torch.optim.Adam(model.parameters(), lr=lr)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)

# =========================================
# Loss Function
# =========================================
def loss_fn(model, branch_input1, branch_input2, trunk_input, target):
    """MSE loss for DeepONet"""
    prediction = model(branch_input1, branch_input2, trunk_input)
    return torch.mean((prediction - target) ** 2)

# =========================================
# Training Loop
# =========================================
print("\nStarting training...")
loss_history = []
model.train()

for epoch in tqdm(range(epochs), desc="Training"):
    optimizer.zero_grad()
    loss = loss_fn(model, branch_input_train1, branch_input_train2, trunk_input_train, output_train)
    loss.backward()
    optimizer.step()
    scheduler.step()

    loss_history.append(loss.item())

    if (epoch + 1) % 10000 == 0:
        current_lr = scheduler.get_last_lr()[0]
        print(f"Epoch {epoch + 1}/{epochs}, Loss: {loss.item():.6e}, LR: {current_lr:.6e}")

# Plot training loss
plt.figure(figsize=(10, 6))
plt.semilogy(loss_history)
plt.xlabel('Iteration')
plt.ylabel('Loss')
plt.title('Training Loss History')
plt.grid(True)
plt.show()

# =========================================
# Test on Advection Equation
# =========================================
# print("\nTesting on advection equation: u_t + c*u_x = 0")
# print("Initial condition: u(x,0) = sin(πx)")
# print("Solution: u(x,t) = sin(π(x - ct))")

# Test parameters
c = 1.0  # wave speed

# Branch input: initial condition u(x,0) at sensor locations
x_sensor = np.linspace(x_domain[0], x_domain[1], branch_size)
u_initial = np.sin(np.pi * x_sensor)
u_final = np.zeros((branch_size,))
v_coeff = np.ones(branch_size) * c  # PDE coefficient
branch_test1 = u_final.reshape(1, -1)
branch_test2 = v_coeff.reshape(1, -1)

# Trunk input: query points
x_query = np.linspace(x_domain[0], x_domain[1], query_num)
t_query = np.linspace(t_domain[0], t_domain[1], query_num)
trunk_test = np.stack([x_query, t_query], axis=1)

# True solution
u_true = np.sin(np.pi * (x_query - c * t_query))

# Convert to tensors
branch_test_tensor1 = torch.from_numpy(branch_test1).float().to(device)
branch_test_tensor2 = torch.from_numpy(branch_test2).float().to(device)
trunk_test_tensor = torch.from_numpy(trunk_test).float().to(device)
u_true_tensor = torch.from_numpy(u_true).float().to(device)

# Evaluate
model.eval()
with torch.no_grad():
    u_pred = model(branch_test_tensor1, branch_test_tensor2, trunk_test_tensor).squeeze(0)

    # Compute errors
    abs_error = torch.abs(u_pred - u_true_tensor)
    max_error = torch.max(abs_error).item()
    test_error = torch.mean((u_pred - u_true_tensor) ** 2).item()
    # relative_error = np.sqrt(test_error) / np.sqrt(np.mean(u_true ** 2))

    print(f"\nTest Results:")
    print(f"Max error: {max_error:.6e}")
    print(f"Mean square error: {test_error:.6e}")
    # print(f"Relative error: {relative_error:.6e}")
#
# # ===================================
# # test data generate
# print("Generating test data...")
# data_test = DataGenerate(x_domain, t_domain, branch_size, num_test_fun, query_num)
# branch_input_test1, branch_input_test2, trunk_input_test, output_test = data_test.generate_data()
#
# # Convert to PyTorch tensors
# branch_input_test1 = torch.from_numpy(branch_input_test1).float().to(device)
# branch_input_test2 = torch.from_numpy(branch_input_test2).float().to(device)
# trunk_input_test = torch.from_numpy(trunk_input_test).float().to(device)
# output_test = torch.from_numpy(output_test).float().to(device)
# u_true = output_test

# model.eval()
# with torch.no_grad():
#     u_pred = model(branch_input_test1, branch_input_test2, trunk_input_test).squeeze(0)
#     u_pred = u_pred.reshape(1,-1)
#
#     # Compute errors
#     abs_error = torch.abs(u_pred - u_true)
#     max_error = torch.max(abs_error).item()
#     test_error = torch.mean((u_pred - u_true) ** 2).cpu()
#     test_error = np.array(test_error)
#     relative_error = np.sqrt(test_error) / np.sqrt(np.mean(np.array(u_true.cpu()) ** 2))
#
#     print(f"\nTest Results:")
#     print(f"Max error: {max_error:.6e}")
#     print(f"Mean square error: {test_error:.6e}")
#     print(f"Relative error: {relative_error:.6e}")

# # Test parameters

# Trunk input: query points
x_query = np.linspace(x_domain[0], x_domain[1], query_num)
t_query = np.linspace(t_domain[0], t_domain[1], query_num)
trunk_test = np.stack([x_query, t_query], axis=1)

# Branch input: initial condition u(x,0) at sensor locations
u_final1 = np.sin(x_sensor)*np.sin(t_sensor)
v_coeff1 = np.ones(branch_size) * 1  # PDE coefficient
branch_test11 = u_final1.reshape(1, -1)
branch_test22 = v_coeff1.reshape(1, -1)

# True solution
u_true1 = 2 * np.sin(x_query) * np.cos(t_query).reshape(1, -1)

# Convert to tensors
branch_test_tensor11 = torch.from_numpy(branch_test11).float().to(device)
branch_test_tensor22 = torch.from_numpy(branch_test22).float().to(device)
trunk_test_tensor1 = torch.from_numpy(trunk_test).float().to(device)
u_true_tensor1 = torch.from_numpy(u_true1).float().to(device)

# Evaluate
model.eval()
with torch.no_grad():
    u_pred1 = model(branch_test_tensor11, branch_test_tensor22, trunk_test_tensor1).squeeze(0)
    u_pred1 = u_pred1.reshape(1, -1)
    # Compute errors
    abs_error = torch.abs(u_pred1 - u_true_tensor1)
    max_error = torch.max(abs_error).item()
    test_error = torch.mean((u_pred1 - u_true_tensor1) ** 2).item()
    relative_error = np.sqrt(test_error) / np.sqrt(np.mean(np.array(u_true1) ** 2))

    print(f"\nTest Results:")
    print(f"Max error: {max_error:.6e}")
    print(f"Mean square error: {test_error:.6e}")
    print(f"Relative error: {relative_error:.6e}")