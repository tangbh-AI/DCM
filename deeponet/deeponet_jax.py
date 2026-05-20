"""利用jax框架编写的DeepONet，与pytorch的搭建方式相似，更为复杂，但也更为底层，便于学习与理解"""
import jax
import jax.numpy as jnp
import jax.random as jr
import matplotlib.pyplot as plt
from tqdm.autonotebook import tqdm # 进度条
import equinox as eqx # 深度学习框架
import optax # 优化器库

dataset_train = jnp.load("antiderivative_aligned_train.npz",allow_pickle=True) # 字典形式输出
branch_input_train = dataset_train["X"][0]
trunk_input_train = dataset_train["X"][1]
outputs_train = dataset_train["y"]
# print(branch_input_train.shape, trunk_input_train.shape, outputs_train.shape)
# (150,100),(100,1),(150,100) dimension-1 indicts the number of function , and dimension-2 indict the number of points

dataset_test = jnp.load("antiderivative_aligned_test.npz",allow_pickle=True)
branch_input_test = dataset_test["X"][0]
trunk_input_test = dataset_test["X"][1]
outputs_test = dataset_test["y"]
# print(branch_input_train.shape, trunk_input_train.shape, outputs_train.shape)
# (1000, 100) (100, 1) (1000, 100)

# # plot the one function of the dataset
# plt.figure() # 导数与原函数
# plt.plot(trunk_input_train[:,0],branch_input_train[1,:],label="input")
# plt.plot(trunk_input_train[:,0],outputs_train[1,:],label="output")
# plt.legend()
# plt.show()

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
            in_size=1,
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
            inner_product = jnp.sum(branch_out*trunk_out,keepdims=True)

            return (inner_product+self.bias)[0]

# 初始化模型
antiderivative_operator = DeepONet1d(
    in_size_branch=100,
    width_size=40,
    depth=1,
    interact_size=40,
    activation=jax.nn.relu,
    key=jr.PRNGKey(0),
)

# 优化器
optimizer = optax.adam(1e-3)
opt_state = optimizer.init(eqx.filter(antiderivative_operator,eqx.is_array))

# 损失函数
def loss_fn(model):
    prediction = jax.vmap(
        jax.vmap(model,in_axes=(None,0)),
        in_axes=(0,None)
    )(branch_input_train,trunk_input_train)

    mse = jnp.mean(jnp.square(prediction - outputs_train))
    return mse

# 更新模型参数
@eqx.filter_jit # 只追踪数组
def update_fn(model,state):
    loss,grad = eqx.filter_value_and_grad(loss_fn)(model) # 既生成函数值，又生成相应的梯度值
    updates,new_state = optimizer.update(grad,state,model) # 生成优化的参数
    new_model = eqx.apply_updates(model,updates) # 合并更新参数
    return new_model,new_state,loss

loss_history = []
for _ in tqdm(range(20000)):
    antiderivative_operator,opt_state,loss = update_fn(antiderivative_operator,opt_state)
    loss_history.append(loss)

plt.figure()
plt.semilogy(loss_history)

plt.figure()
plt.plot(trunk_input_test[:,0],branch_input_test[0,:],label="input")
plt.plot(trunk_input_test[:,0],outputs_test[0,:],label="gt antiderivative")
plt.plot(trunk_input_test[:,0],jax.vmap(
    antiderivative_operator,in_axes=(None,0))(branch_input_test[0,:],trunk_input_test),label="prediction")
plt.legend()
plt.grid(True)
plt.show()

predictions_test = jax.vmap(
    jax.vmap(antiderivative_operator,in_axes=(None,0)),
    in_axes=(0,None)
)(branch_input_test,trunk_input_test)

def normalized_l2_error(pred,ref):
    diff_norm = jnp.linalg.norm(pred - ref)
    ref_norm = jnp.linalg.norm(ref)
    return diff_norm / ref_norm

test_error = jax.vmap(normalized_l2_error)(predictions_test,outputs_test)
mean_test_error = jnp.mean(test_error)
std_test_error = jnp.std(test_error)
print(mean_test_error,std_test_error)