import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import operator
from functools import reduce

# 设置随机种子以保证结果可复现
torch.manual_seed(0)
np.random.seed(0)


# ==========================================
# 1. 定义核心组件：2D 谱卷积层
# ==========================================
class SpectralConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, modes1, modes2):
        super(SpectralConv2d, self).__init__()
        """
        2D Fourier layer. It does FFT, linear transform, and Inverse FFT.
        modes1: x方向保留的低频模态数量
        modes2: y方向保留的低频模态数量
        """
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2

        # 缩放因子
        self.scale = (1 / (in_channels * out_channels))

        # 定义可学习的复数权重
        # weights1 对应左上角的频率模式
        self.weights1 = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, dtype=torch.cfloat))
        # weights2 对应左下角的频率模式 (由于实数FFT的共轭对称性，只需要处理部分频率)
        self.weights2 = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, dtype=torch.cfloat))

    # 复数乘法操作: (batch, in_channel, x, y) * (in_channel, out_channel, x, y) -> (batch, out_channel, x, y)
    def compl_mul2d(self, input, weights):
        # 使用 einsum 进行高效的复数张量乘法
        # 'bixy,ioxy->boxy' 代表: batch, in_ch, x, y 乘以 in_ch, out_ch, x, y 输出 batch, out_ch, x, y
        return torch.einsum("bixy,ioxy->boxy", input, weights)

    def forward(self, x):
        batchsize = x.shape[0]

        # 1. 计算 2D FFT
        # rfft2 输出形状: (batch, c, x, y/2 + 1)
        x_ft = torch.fft.rfft2(x)

        # 2. 在频域进行线性变换 (滤波)
        # 初始化输出频域张量
        out_ft = torch.zeros(batchsize, self.out_channels, x.size(-2), x.size(-1) // 2 + 1, dtype=torch.cfloat,
                             device=x.device)

        # 处理低频分量 (Corners)
        # 上半部分频率 (Top-Left)
        out_ft[:, :, :self.modes1, :self.modes2] = \
            self.compl_mul2d(x_ft[:, :, :self.modes1, :self.modes2], self.weights1)

        # 下半部分频率 (Bottom-Left) - 对应负频率部分
        out_ft[:, :, -self.modes1:, :self.modes2] = \
            self.compl_mul2d(x_ft[:, :, -self.modes1:, :self.modes2], self.weights2)

        # 3. 计算逆 FFT 变回实数空间
        x = torch.fft.irfft2(out_ft, s=(x.size(-2), x.size(-1)))
        return x


# ==========================================
# 2. 定义 FNO 模型主体
# ==========================================
class FNO2d(nn.Module):
    def __init__(self, modes1, modes2, width):
        super(FNO2d, self).__init__()

        """
        整体网络架构:
        input -> Linear(Lifting) -> [SpectralConv + Skip + Activation] * 4 -> Projection -> output
        """
        self.modes1 = modes1
        self.modes2 = modes2
        self.width = width

        # 输入维度为 3 (函数值 f(x,y) + 坐标 x + 坐标 y)
        self.p = nn.Linear(3, self.width)

        # 4层傅里叶卷积层
        self.conv0 = SpectralConv2d(self.width, self.width, self.modes1, self.modes2)
        self.conv1 = SpectralConv2d(self.width, self.width, self.modes1, self.modes2)
        self.conv2 = SpectralConv2d(self.width, self.width, self.modes1, self.modes2)
        self.conv3 = SpectralConv2d(self.width, self.width, self.modes1, self.modes2)

        # 对应的残差连接 (1x1 卷积在空间域等价于 Linear)
        self.w0 = nn.Conv2d(self.width, self.width, 1)
        self.w1 = nn.Conv2d(self.width, self.width, 1)
        self.w2 = nn.Conv2d(self.width, self.width, 1)
        self.w3 = nn.Conv2d(self.width, self.width, 1)

        # 投影层 (Projection)
        self.q = nn.Linear(self.width, 128)
        self.output_layer = nn.Linear(128, 1)  # 输出维度为1，即 u(x,y)

    def forward(self, x):
        # x shape: (batch, grid_size, grid_size, 3)
        grid_size = x.shape[1]

        # Lifting Layer
        x = self.p(x)  # (batch, grid, grid, width)
        x = x.permute(0, 3, 1, 2)  # (batch, width, grid, grid)

        # Layer 0
        x1 = self.conv0(x)
        x2 = self.w0(x)
        x = x1 + x2
        x = F.gelu(x)

        # Layer 1
        x1 = self.conv1(x)
        x2 = self.w1(x)
        x = x1 + x2
        x = F.gelu(x)

        # Layer 2
        x1 = self.conv2(x)
        x2 = self.w2(x)
        x = x1 + x2
        x = F.gelu(x)

        # Layer 3
        x1 = self.conv3(x)
        x2 = self.w3(x)
        x = x1 + x2

        # Projection
        x = x.permute(0, 2, 3, 1)  # (batch, grid, grid, width)
        x = self.q(x)
        x = F.gelu(x)
        x = self.output_layer(x)  # (batch, grid, grid, 1)

        return x.squeeze(-1)


# ==========================================
# 3. 数据生成与工具函数
# ==========================================
# 生成坐标网格
def get_grid(shape, device):
    batchsize, size_x, size_y = shape[0], shape[1], shape[2]
    gridx = torch.tensor(np.linspace(0, 1, size_x), dtype=torch.float)
    gridx = gridx.reshape(1, size_x, 1, 1).repeat([batchsize, 1, size_y, 1])
    gridy = torch.tensor(np.linspace(0, 1, size_y), dtype=torch.float)
    gridy = gridy.reshape(1, 1, size_y, 1).repeat([batchsize, size_x, 1, 1])
    return torch.cat((gridx, gridy), dim=-1).to(device)


# 生成 Poisson 数据: -Laplacian(u) = f
# 我们构造 u = sin(k1 * pi * x) * sin(k2 * pi * y)
# 则 f = (k1^2 + k2^2) * pi^2 * u
def generate_data(num_samples, grid_size):
    x = np.linspace(0, 1, grid_size)
    y = np.linspace(0, 1, grid_size)
    X, Y = np.meshgrid(x, y)

    input_f = []
    output_u = []

    for _ in range(num_samples):
        # 随机生成频率系数
        k1 = np.random.randint(1, 5)
        k2 = np.random.randint(1, 5)

        u = np.sin(k1 * np.pi * X) * np.sin(k2 * np.pi * Y)
        f = (k1 ** 2 + k2 ** 2) * (np.pi ** 2) * u

        input_f.append(f)
        output_u.append(u)

    return torch.tensor(np.array(input_f), dtype=torch.float32), \
        torch.tensor(np.array(output_u), dtype=torch.float32)


# ==========================================
# 4. 主程序：训练与验证
# ==========================================
def main():
    # 配置
    NTrain = 1000
    NTest = 20
    BatchSize = 10
    GridSize = 64
    Modes = 12  # 保留的傅里叶模态数
    Width = 64  # 隐藏层宽度
    Epochs = 10000
    LearningRate = 0.001

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 1. 准备数据
    print("Generating data...")
    f_data, u_data = generate_data(NTrain + NTest, GridSize)

    x_train = f_data[:NTrain]
    y_train = u_data[:NTrain]
    x_test = f_data[NTrain:]
    y_test = u_data[NTrain:]

    train_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_train, y_train),
        batch_size=BatchSize, shuffle=True
    )

    # 2. 初始化模型
    model = FNO2d(modes1=Modes, modes2=Modes, width=Width).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LearningRate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.5)

    # 损失函数 (MSE)
    loss_fn = nn.MSELoss()

    # 3. 训练循环
    print("Start Training...")
    for epoch in range(Epochs):
        model.train()
        train_loss = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)

            # 添加网格信息作为输入特征
            # Input shape: (Batch, Grid, Grid, 1) -> (Batch, Grid, Grid, 3)
            grid = get_grid(x.unsqueeze(-1).shape, device)
            x_in = torch.cat((x.unsqueeze(-1), grid), dim=-1)

            optimizer.zero_grad()
            out = model(x_in)

            # 计算损失
            loss = loss_fn(out, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        scheduler.step()

        if (epoch + 1) % 50 == 0:
            print(f"Epoch {epoch + 1}/{Epochs}, Train Loss: {train_loss / len(train_loader):.6f}")

    # 4. 验证与可视化
    model.eval()
    with torch.no_grad():
        # 取一个测试样本
        idx = 0
        test_x = x_test[idx].unsqueeze(0).to(device)
        test_y = y_test[idx].unsqueeze(0).to(device)

        grid = get_grid(test_x.unsqueeze(-1).shape, device)
        test_in = torch.cat((test_x.unsqueeze(-1), grid), dim=-1)

        pred = model(test_in)

        # 计算相对误差
        err = torch.norm(pred - test_y) / torch.norm(test_y)
        print(f"Test Relative L2 Error: {err.item():.4f}")

        # 绘图

        plt.figure(figsize=(12, 4))

        plt.subplot(1, 3, 1)
        plt.title("Input Force f(x,y)")
        plt.imshow(test_x.cpu().squeeze().numpy(), cmap='jet')
        plt.colorbar()

        plt.subplot(1, 3, 2)
        plt.title("Ground Truth u(x,y)")
        plt.imshow(test_y.cpu().squeeze().numpy(), cmap='jet')
        plt.colorbar()

        plt.subplot(1, 3, 3)
        plt.title(f"FNO Prediction (Err: {err.item():.2e})")
        plt.imshow(pred.cpu().squeeze().numpy(), cmap='jet')
        plt.colorbar()

        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
