import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import time
from scipy.stats import ks_2samp, entropy
from adabelief_pytorch import AdaBelief
from torch import optim
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
from scipy.linalg import sqrtm
from sklearn.preprocessing import StandardScaler

# 讀取資料
df = pd.read_csv("33557799.csv")
df = df[['S', 'Chip load', 'addRMS', 'time', 'wear', 'wear rate', 'lifetime']]

sc = MinMaxScaler(feature_range=(0, 1))
data = sc.fit_transform(df)

# 超參數
input_dim = 7
output_dim = 7
num_synthetic_data_factor = 4
num_epochs = 40000
batch_size = 512
gir = 0.0000005
dir = 0.0001
l2_lambda = 0.0001

# 檢查並設置運算設備
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class Generator(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(Generator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 2048),
            nn.ELU(),
            nn.Dropout(0.5),
            nn.Linear(2048, 1024),
            nn.ELU(),
            nn.Dropout(0.5),
            nn.Linear(1024, 512),
            nn.ELU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Dropout(0.5),
            nn.Linear(256, output_dim),
            nn.Tanh()
        )

    def forward(self, x):
        return self.model(x.to(device))


class Discriminator(nn.Module):
    def __init__(self, input_dim):
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.LeakyReLU(0.3),
            nn.BatchNorm1d(512),
            nn.Dropout(0.4),
            nn.Linear(512, 320),
            nn.LeakyReLU(0.3),
            nn.Dropout(0.4),
            nn.Linear(320, 1)
        )

    def forward(self, x):
        return self.model(x.to(device))


# 初始化生成器和判別器
generator = Generator(input_dim, output_dim).to(device)
discriminator = Discriminator(output_dim).to(device)

# 定義損失函數和優化器
criterion = nn.MSELoss()

# 使用均方誤差損失函數  criterion = nn.HuberLoss(delta=1.0) criterion = nn.MSELoss()
optimizer_G = torch.optim.RMSprop(generator.parameters(), lr=dir, weight_decay= l2_lambda)
optimizer_D = torch.optim.RMSprop(discriminator.parameters(), lr=gir, weight_decay= l2_lambda)

# 訓練結束後取得當前時間
start_time = time.time()

# 訓練迴圈
d_losses = []
g_losses = []

for epoch in range(num_epochs):
    num_synthetic_data = len(df) * num_synthetic_data_factor
    # 生成隨機的潛在空間向量作為生成器的輸入
    z = torch.randn(num_synthetic_data, input_dim).to(device)
    # 生成合成數據
    synthetic_data = generator(z)

    # 訓練判別器
    real_outputs = discriminator(torch.tensor(data, dtype=torch.float).to(device))
    fake_outputs = discriminator(synthetic_data.detach())

    d_loss_real = criterion(real_outputs, torch.ones_like(real_outputs))  # 判別器對真實數據的損失
    d_loss_fake = criterion(fake_outputs, torch.zeros_like(fake_outputs))  # 判別器對生成數據的損失
    d_loss = 0.5 * (d_loss_real + d_loss_fake)  # 判別器總損失

    optimizer_D.zero_grad()
    d_loss.backward()
    optimizer_D.step()

    # 訓練生成器
    z = torch.randn(len(df), input_dim).to(device)
    synthetic_data = generator(z)

    fake_outputs = discriminator(synthetic_data)

    # 修正計算生成器損失的部分
    g_loss = criterion(fake_outputs, torch.ones_like(fake_outputs))  # 生成器的損失

    optimizer_G.zero_grad()
    g_loss.backward()
    optimizer_G.step()

    if epoch % 100 == 0:
        print(f"Epoch [{epoch}/{num_epochs}], d_loss: {d_loss.item()}, g_loss: {g_loss.item()}")

    d_losses.append(d_loss.item())
    g_losses.append(g_loss.item())

# 訓練結束後取得當前時間
end_time = time.time()

# 計算訓練時間（以秒為單位）
training_time = end_time - start_time
print(f"訓練時間: {training_time} 秒")

# 生成合成數據
z = torch.randn(num_synthetic_data, input_dim, device=device)
synthetic_data = generator(z).detach().cpu().numpy()
synthetic_data_inverse = sc.inverse_transform(synthetic_data)
synthetic_data_inverse = np.clip(synthetic_data_inverse, df.min().values, df.max().values)
synthetic_df_inverse = pd.DataFrame(synthetic_data_inverse, columns=df.columns)
synthetic_df_inverse.to_csv("ex1tended_data_inverse_wgan_gp.csv", index=False)

# 按前幾個特徵排序
sorted_synthetic_df = synthetic_df_inverse.sort_values(by=['S', 'Chip load', 'time'], ascending=True)
sorted_synthetic_df.to_csv("sorted_ex1tended_data_inverse_wgan_gp.csv", index=False)

epochs = np.arange(0, num_epochs, 100)

plt.figure(figsize=(10, 6))
plt.plot(epochs, d_losses[::100], label='Discriminator Loss')
plt.plot(epochs, g_losses[::100], label='Generator Loss')
plt.title('Discriminator and Generator Loss over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.show()

real_data = pd.read_csv("33557799.csv", usecols=['S', 'Chip load', 'addRMS', 'time', 'wear', 'wear rate', 'lifetime'])
generated_data = pd.read_csv("sorted_ex1tended_data_inverse_wgan_gp.csv", index_col=False, usecols=['S', 'Chip load', 'addRMS', 'time', 'wear', 'wear rate', 'lifetime'])


def plot_distribution_comparison(real_data, generated_data):
    # 創建子圖
    fig, axes = plt.subplots(1, len(real_data.columns), figsize=(15, 5))

    # 定義每個圖的X軸標籤
    x_labels = ['RPM', 'Chip load(mm/flute)', 'addRMS', 'Time(s)', 'Wear(mm)', 'Wear Rate(mm/s)', 'Lifetime(s)']

    for i, column in enumerate(real_data.columns):
        # 繪製實際數據的直方圖
        axes[i].hist(real_data[column], alpha=0.5, label=f'Real {column}')
        # 繪製生成數據的直方圖
        axes[i].hist(generated_data[column], alpha=0.5, label=f'Generated {column}')

        # 設置X軸標籤
        axes[i].set_xlabel(x_labels[i])
        axes[i].set_title(f'{column} ')
        axes[i].set_ylabel('Point')
        axes[i].legend()

    plt.tight_layout()
    plt.show()

# 使用示例
plot_distribution_comparison(real_data, generated_data)

for column in real_data.columns:
    ks_stat, p_value = ks_2samp(real_data[column], generated_data[column])
    print(f"{column}: KS Statistic = {ks_stat}, p-value = {p_value}")

# 將生成數據和真實數據轉換為概率分佈
real_data_prob = np.histogram(real_data.values.flatten(), bins=100, density=True)[0]
generated_data_prob = np.histogram(generated_data.values.flatten(), bins=100, density=True)[0]

# 計算KL散度
kl_div = entropy(real_data_prob, generated_data_prob)
print(f"KL 散度: {kl_div}")

def js_divergence(p, q):
    m = 0.5 * (p + q)
    return 0.5 * entropy(p, m) + 0.5 * entropy(q, m)

# 計算JS散度
js_div = js_divergence(real_data_prob, generated_data_prob)
print(f"JS 散度: {js_div}")

# 標準化真實數據和生成數據
scaler = StandardScaler()
real_data_scaled = scaler.fit_transform(real_data)
generated_data_scaled = scaler.transform(generated_data)

def calculate_fid(real_data, generated_data):
    epsilon = 1e-6  # 小的正則化項
    # 計算真實數據的均值和協方差
    mu_r = np.mean(real_data, axis=0)
    sigma_r = np.cov(real_data, rowvar=False) + epsilon * np.eye(real_data.shape[1])

    # 計算生成數據的均值和協方差
    mu_g = np.mean(generated_data, axis=0)
    sigma_g = np.cov(generated_data, rowvar=False) + epsilon * np.eye(generated_data.shape[1])

    # 計算均值差的平方
    mean_diff = np.sum((mu_r - mu_g) ** 2)

    # 計算協方差矩陣的乘積的平方根
    covmean = sqrtm(sigma_r.dot(sigma_g))

    # 檢查協方差矩陣乘積的實數部分
    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fid = mean_diff + np.trace(sigma_r + sigma_g - 2 * covmean)
    return fid

# 計算FID
fid_value = calculate_fid(real_data_scaled, generated_data_scaled)
print(f"FID: {fid_value}")