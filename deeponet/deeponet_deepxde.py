"""Backend supported: tensorflow, pytorch, paddle"""
import deepxde as dde
import matplotlib.pyplot as plt
import numpy as np
# 本例中使用的后端为 tensorflow 2.11.1

# 上传数据集
d = np.load("antiderivative_aligned_train.npz", allow_pickle=True)
X_train = (d["X"][0].astype(np.float32), d["X"][1].astype(np.float32))
y_train = d["y"].astype(np.float32)
d = np.load("antiderivative_aligned_test.npz", allow_pickle=True)
X_test = (d["X"][0].astype(np.float32), d["X"][1].astype(np.float32))
y_test = d["y"].astype(np.float32)

data = dde.data.TripleCartesianProd(
    X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test
)

# 使用deepxde库创建神经网络
m = 100
dim_x = 1
# DeepONetCartesianProd可以将数据以笛卡尔积的形式返回
net = dde.nn.tensorflow.DeepONetCartesianProd(
    [m, 40, 40], # 三层网络，输入层：输入数据形状是（batch_size,m）即batch_size个样本点m个固定输入传感器点（采集数据xi），隐藏层：（m,40），输出层：（40,40）
    [dim_x, 40, 40], # 三层网络，输入层：输入数据形状是（batch_size,dim_x）即batch_size个样本点（yi）每次输入训练dim_x个数据，隐藏层：（m,40），输出层：（40,40）
    "relu", # 激活函数为ReLu函数
    kernel_initializer="Glorot normal" # 初始化参数
)

# 创建模型
model = dde.Model(data, net)

# 设定模型参数并组装
model.compile("adam", lr=0.001, metrics=["mean l2 relative error"]) # L2范数平均误差
losshistory, train_state = model.train(iterations=10000)

# 可视化损失
dde.utils.plot_loss_history(losshistory)
plt.show()

eval_pts = np.linspace(0, 1, num=100)  # 生成num=100个点，注意这里点的数量要与训练的模型输入的数量保持一致，否则会数据形状不匹配而报错
v = 2 * eval_pts.reshape(1, -1)        # 调整为 (1, 100) 的形状，表示1个样本，100点对应的函数值
x = np.linspace(0, 1, num=50)[:,None]  # 调整为 (50, 1)，注意x[0]可以取任意值，最终生成的数据个数为x[0]
# x = np.linspace(0, 1, num=50)，x[:,None]同样可行

u_true = x ** 2                         # 真解 x^2
u_pred = np.ravel(model.predict((v, x)))  # 预测解

# 可视化数值解与真解
plt.figure()
plt.plot(x, u_true, label="True")
plt.plot(x, u_pred, "--", label="Predicted")
plt.legend() # 将两个图像添加在一个figure内
plt.show()