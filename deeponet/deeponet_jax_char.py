"""利用jax框架编写的DeepONet，与pytorch的搭建方式相似，更为复杂，但也更为底层，便于学习与理解"""
import jax
import jax.numpy as jnp
import jax.random as jr
import matplotlib.pyplot as plt
import numpy as np
from tqdm.autonotebook import tqdm # 进度条
import equinox as eqx # 深度学习框架
import optax # 优化器库
from scipy.interpolate import CubicSpline
from scipy.spatial.distance import cdist

# 随机数种子
np.random.seed(1)
# 定义归一化方法
def normalize(arrays):
    max_num = np.max(arrays)
    min_num = np.min(arrays)
    if max_num == min_num:
        return np.zeros_like(arrays)
    else:
        arr_norm = (arrays - min_num) / (max_num - min_num)
        return arr_norm

"""
算例：u_t + c * u_x = 0 , u(x,0) = f(x)
特征线： dx/dt = c , x = c*t + x_0
特征线解：u = u(x(t_0),t_0) = f(x_0) = f(x - c*t)
"""

# 特征线方程
t_domain = [0,1]
x_domain = [0,1]
num_points = 500
branch_size = 50
c = 0.1 # 对流方程系数
t_discrete = np.linspace(t_domain[0], t_domain[-1], branch_size)
t_lin = np.linspace(t_domain[0], t_domain[-1], num_points)
t_uni = np.random.uniform(0,1,num_points)
x_discrete = np.linspace(x_domain[0], x_domain[-1], branch_size)
x_lin = np.linspace(x_domain[0], x_domain[-1], num_points)
x_uni = np.random.uniform(x_domain[0],x_domain[1],num_points)
# x = np.add(c*t_uni,0) # 沿特征线x的解

t = t_uni
x = x_uni

num_train_fun = 500
num_test_fun = 1000

epochs = 60000
lr = 0.0002

# 生成随机初始函数u0(x) (高斯脉冲组合)
def generate_random_fun(num_funcs, query_points):
    """生成随机初始条件 (高斯脉冲组合)"""
    results = np.zeros((num_funcs, len(query_points)))
    for i in range(num_funcs):
        num_pulses = np.random.randint(2, 5)
        for _ in range(num_pulses):
            amplitude = np.random.uniform(0.5, 1.5)
            center = np.random.uniform(0.1, 0.9)
            width = np.random.uniform(0.05, 0.15)
            results[i] += amplitude * np.exp(-(query_points - center) ** 2 / (2 * width ** 2))
    return results.astype(np.float32)

# 生成系数函数f(x)
def generate_gaussian_random_fields_1d(m, n, correlation_func=None, seed=None):
    """
    参数:
    (m,n): (生成的函数数量,每个函数的点数)
    correlation_func: 相关函数，默认为指数相关函数
    seed: 随机种子，用于重现结果
    """
    if seed is not None:
        np.random.seed(seed)

    # 默认使用指数相关函数
    if correlation_func is None:
        def correlation_func(r):
            return np.exp(-r ** 2 / (2 * 0.1 ** 2))

    # 创建坐标点
    x = np.linspace(-1, 1, n)

    # 计算距离矩阵
    dists = cdist(x.reshape(-1, 1), x.reshape(-1, 1))

    # 计算协方差矩阵
    cov_matrix = correlation_func(dists)

    # 使用Cholesky分解生成相关的高斯随机场
    try:
        L = np.linalg.cholesky(cov_matrix)
    except np.linalg.LinAlgError:
        # 如果协方差矩阵不是正定的，使用特征值分解
        eigvals, eigvecs = np.linalg.eigh(cov_matrix)
        eigvals[eigvals < 0] = 0  # 处理负特征值
        L = eigvecs @ np.diag(np.sqrt(eigvals))

    # 生成独立的高斯随机变量
    z = np.random.normal(0, 1, (n, m))

    # 生成相关的高斯随机场
    fields = L @ z
    fields = fields.T  # 转置为 m x n

    return fields

# 生成随机初始函数与标签数据 (高斯脉冲组合)
def generate_random(num_funcs, branch_points,query_points):
    """生成随机初始条件 (高斯脉冲组合)"""
    results_deriv = np.zeros((num_funcs, len(branch_points)))
    results_anti_deriv = np.zeros((num_funcs, len(query_points)))
    for i in range(num_funcs):
        num_pulses = np.random.randint(2, 5)
        for _ in range(num_pulses):
            amplitude = np.random.uniform(0.5, 1.5)
            center = np.random.uniform(0.1, 0.9)
            width = np.random.uniform(0.05, 0.15)
            results_anti_deriv[i] += amplitude * np.exp(-(query_points - center) ** 2 / (2 * width ** 2))
            results_deriv[i] += (amplitude * np.exp(-(branch_points - center) ** 2 / (2 * width ** 2)) *
                           (-(branch_points - center)) / (width ** 2))
    return results_deriv.astype(np.float32),results_anti_deriv.astype(np.float32)

# 生成随机初始函数
train_fun, train_fun_anti = generate_random(num_train_fun, t_discrete, t_uni)
test_fun, test_fun_anti = generate_random(num_test_fun, t_discrete, t_uni)

# # 插值生成解函数
# interp_train = []
# interp_test = []
#
# for t_train in range(train_fun.shape[0]):
#     interp_func = CubicSpline(x_lin,train_fun[t_train])
#     interp_train.append(interp_func)
#
# for t_test in range(test_fun.shape[0]):
#     interp_func = CubicSpline(x_lin,test_fun[t_test])
#     interp_test.append(interp_func)
#
# def solution_at_time(x,t,c,fun):
#     return fun(x-c*t)

# 定义targets处理函数，与起始值相对应
def initial_deal_targets(x0, targets):
    num = targets.shape[0]
    for i in range(num):
        targets[i,:] += x0[:]
    return targets

t_interp = np.linspace(t_domain[0], t_domain[-1], num_points)

# 插值初值
f_train = np.zeros((num_train_fun,1))
for i in range(num_train_fun):
    f0 = np.interp(t_interp[0], t_interp, train_fun_anti[i, :])
    f_train[i] = f0

f_test = np.zeros((num_test_fun,1))
for j in range(num_test_fun):
    f_0 = np.interp(t_interp[0], t_interp, test_fun_anti[j, :])
    f_test[j] = f_0

# 构造数据集
branch_input_train = train_fun # 分支网络输入初始函数
trunk_input_train = np.stack((np.ravel(x),np.ravel(t)),axis=1) # 主干网络输入query points，坐标编号

branch_input_test = test_fun
trunk_input_test = np.stack((np.ravel(x),np.ravel(t)),axis=1)

output_train = x_uni + train_fun_anti - f_train
output_test = x_uni + test_fun_anti - f_test

"""-------------------------------------------------------------------------------"""

# DeepONet模块
class DeepONet1d(eqx.Module):
    branch_net:eqx.nn.MLP
    trunk_net:eqx.nn.MLP
    bias:jax.Array

    def __init__(self,in_size_branch,width_size,depth,interact_size,activation,key,):
        # 分支函数和主干函数的结构可以相似
        b_key,t_key = jr.split(key)
        self.branch_net = eqx.nn.MLP(
            in_size=in_size_branch,
            out_size=interact_size,
            width_size=width_size,
            depth=depth,
            activation=activation,
            key=b_key,
        )
        self.trunk_net = eqx.nn.MLP(
            in_size=2,
            out_size=interact_size,
            width_size=width_size,
            depth=depth,
            activation=activation,
            final_activation=activation,
            key=t_key,
        )
        self.bias = jnp.zeros((1,))

    def __call__(self,x_branch,x_trunk):
            branch_out = self.branch_net(x_branch)
            trunk_out = self.trunk_net(x_trunk)
            inner_product = jnp.sum(branch_out * trunk_out,keepdims=True)

            return (inner_product+self.bias)[0]

# 初始化模型
antiderivative_operator = DeepONet1d(
    in_size_branch=branch_size,
    width_size=128,
    depth=3,
    interact_size=128,
    activation=jax.nn.tanh,
    key=jr.PRNGKey(1),
)

# 优化器
optimizer = optax.adam(lr)
# 初始化
opt_state = optimizer.init(eqx.filter(antiderivative_operator,eqx.is_array))

# 损失函数
def loss_fn(model):
    prediction = jax.vmap(
        jax.vmap(model,in_axes=(None,0)),
        in_axes=(0,None)
    )(branch_input_train,trunk_input_train)

    mse = jnp.mean(jnp.square(prediction - output_train))
    return mse

# 更新模型参数
@eqx.filter_jit # 只追踪数组
def update_fn(model,state):
    loss,grad = eqx.filter_value_and_grad(loss_fn)(model) # 既生成函数值，又生成相应的梯度值
    updates,new_state = optimizer.update(grad,state,model) # 生成优化的参数
    new_model = eqx.apply_updates(model,updates) # 合并更新参数
    return new_model,new_state,loss

loss_history = []
for _ in tqdm(range(epochs)):
    antiderivative_operator,opt_state,loss = update_fn(antiderivative_operator,opt_state)
    loss_history.append(loss)

plt.figure()
plt.semilogy(loss_history)
plt.xlabel('iteration')
plt.title('MSE')
plt.show()

# plt.figure()
# plt.plot(trunk_input_test[:,0],branch_input_test[0,:],label="input")
# plt.plot(trunk_input_test[:,0],outputs_test[0,:],label="gt antiderivative")
# plt.plot(trunk_input_test[:,0],jax.vmap(
#     antiderivative_operator,in_axes=(None,0))(branch_input_test[0,:],trunk_input_test),label="prediction")
# plt.legend()
# plt.grid(True)
# plt.show()
#
predictions_test = jax.vmap(
    jax.vmap(antiderivative_operator,in_axes=(None,0)),
    in_axes=(0,None)
)(branch_input_test,trunk_input_test)

def normalized_l2_error(pred,ref):
    diff_norm = jnp.linalg.norm(pred - ref)
    ref_norm = jnp.linalg.norm(ref)
    return diff_norm / ref_norm

test_error = jax.vmap(normalized_l2_error)(predictions_test,output_test)
mean_test_error = jnp.mean(test_error)
std_test_error = jnp.std(test_error)

print(test_error.shape)
print(mean_test_error)
print(std_test_error)

# # 利用算例检验
# x_0 = 0.1
# # x1 = np.linspace(x_domain[0],x_domain[1],branch_size)
# # x_new = np.linspace(0,1,100)
# t_new = np.linspace(t_domain[0],t_domain[1],100)
# # x_mesh, t_mesh = np.meshgrid(x_new,t_new)
# x_test = np.zeros_like(t_new)
# x_test[:] = x_0
#
# t_inputs = np.stack((np.ravel(x_test),np.ravel(t_new)),axis=1)
# b_inputs = np.zeros((1,branch_size))
# b_inputs[:] = c
# u_true = (x_test + c*t_new).flatten()
# u_pred = jax.vmap(
#     jax.vmap(antiderivative_operator,in_axes=(None,0)),
#     in_axes=(0,None)
# )(b_inputs,t_inputs)
# u_pred = u_pred.flatten()
#
# # 可视化
#
#
# # 输出数据
# max_error = jnp.max(np.abs(u_pred - u_true))
# test_error = jnp.mean(jnp.abs(u_pred - u_true))
# print("max error:",max_error)
# print("mean square error:",test_error)