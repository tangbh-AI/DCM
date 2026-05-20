import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse.linalg import spsolve
from scipy.sparse import csr_matrix
# 参数设置
N = 200
x_domain = [0,1]

# 网格剖分
x = np.linspace(x_domain[0], x_domain[1], N+1)
h = (x_domain[1] - x_domain[0]) / N

# 组装刚度矩阵
M = np.zeros((N+1,N+1))
M2 = np.zeros((2,2))
M2[0,0] = 1
M2[1,1] = 1
M2[0,1] = -1
M2[1,0] = -1

for i in range(N):
    M[i,i] += M2[0,0]
    M[i,i+1] += M2[0,1]
    M[i+1,i] += M2[1,0]
    M[i+1,i+1] += M2[1,1]

M = M / h
# print(M)

f = np.pi**2 * np.sin(np.pi * x)

# 数值积分右端
def int_f(x1,x2,f):
    val = f*(x2-x1)/2
    return val

# 组装载荷向量
b = np.zeros((N+1,1))
for i in range(N):
    b2 = [int_f(x[i], x[i+1], f[i]), int_f(x[i], x[i+1], f[i+1])]
    b[i] += b2[0]
    b[i] += b2[1]

# print(b.shape)

# 处理边界条件
"""
u(0)=u(1)=0
u0 = uN = 0
"""
b[0] = 0
b[-1] = 0

M[0,:] = 0
M[0,0] = 1
M[-1,:] = 0
M[-1,-1] = 1



# print(b)
# print(M)
# 求解线性方程组
M = csr_matrix(M)
u = spsolve(M, b)
print(u)

# 可视化
u_true = np.sin(np.pi * x)

plt.figure()
plt.plot(x, u_true, '--')
plt.plot(x, u)
plt.xlabel('x')
plt.ylabel('u')
plt.title('prediction and exact solution')
plt.legend(['u_true', 'u_prediction'])
plt.show()

plt.figure()
plt.plot(x, np.abs(u-u_true))
plt.xlabel('x')
plt.ylabel('error')
plt.title('absolute error')
plt.show()