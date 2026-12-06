import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset
import time
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score

# 設定訓練參數
input = 6
lookback = 15
batch = 48
hidden = 128
hidden1 = 128
hidden2 = 128
dropout = 0.5
ema = 0.7
ir = 0.0001
epoch = 1300
l2_lambda = 0.00001

# 設定初始訓練的參數
initial_epochs = 300  # 初始訓練的迭代次數
total_epochs = epoch  # 總訓練的迭代次數

# 讀取資料
df = pd.read_csv("school.csv")
df = df[['S', 'Chip load', 'addRMS', 'time', 'wear', 'wear rate', 'lifetime']]

sc = MinMaxScaler(feature_range=(0, 1))
data = sc.fit_transform(df)

# 載入 GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 訓練與驗證集
train_size = int(0.8 * len(data))
train_data = data[:train_size]
test_data = data[train_size:]

# 數據增強函數
def augment_data(data):
    noise_factor = 0.1
    augmented_data = data.copy()
    augmented_data[:, :-1] += noise_factor * np.random.normal(size=augmented_data[:, :-1].shape)
    return augmented_data

# 創建資料集函數
def create_dataset(dataset, lookback):
    X, y_lifetime = [], []
    for i in range(len(dataset) - lookback):
        feature = dataset[i:i + lookback, :input]  # 不包括 lifetime
        target_lifetime = dataset[i + lookback - 1, -1]
        X.append(feature)
        y_lifetime.append(target_lifetime)

    X = np.array(X)
    y_lifetime = np.array(y_lifetime)
    return (
        torch.FloatTensor(X).to(device),
        torch.FloatTensor(y_lifetime).view(-1, 1).to(device),
    )

train_data_augmented = augment_data(train_data)
X_train, y_train_lifetime = create_dataset(train_data_augmented, lookback)
X_test, y_test_lifetime = create_dataset(test_data, lookback)

# 創建 DataLoader
train_dataset = TensorDataset(X_train, y_train_lifetime)
train_loader = DataLoader(train_dataset, batch_size=batch, shuffle=True)
test_dataset = TensorDataset(X_test, y_test_lifetime)
test_loader = DataLoader(test_dataset, batch_size=batch, shuffle=False)

# 設置模型、損失函數與優化器
class S_DoubleGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.LSTM1 = nn.LSTM(input_size=input, hidden_size=hidden, num_layers=1, batch_first=True)
        self.dropout1 = nn.Dropout(dropout)
        self.GRU1 = nn.GRU(input_size=hidden, hidden_size=hidden1, num_layers=1, batch_first=True)
        self.dropout2 = nn.Dropout(dropout)
        self.GRU2 = nn.GRU(input_size = hidden1, hidden_size=hidden2, num_layers=1, batch_first=True)
        self.dropout3 = nn.Dropout(dropout)
        self.linear_lifetime = nn.Linear(hidden2, 1)  # 用於預測 'lifetime' 的線性層

    def forward(self, x):
        x, _ = self.LSTM1(x)
        x = self.dropout1(x)
        x, _ = self.GRU1(x)
        x = self.dropout2(x)
        x, _ = self.GRU2(x)
        x = self.dropout3(x)
        x = x[:, -1, :]
        lifetime_prediction = self.linear_lifetime(x)
        return lifetime_prediction

class TransferLearningModel(nn.Module):
    def __init__(self, pretrained_model, hidden_size=hidden1):
        super(TransferLearningModel, self).__init__()
        self.pretrained_model = pretrained_model
        self.linear_lifetime = nn.Linear(hidden_size, 1)

    def forward(self, x):
        x, _ = self.pretrained_model.LSTM1(x)
        x = self.pretrained_model.dropout1(x)
        x, _ = self.pretrained_model.GRU1(x)
        x = self.pretrained_model.dropout2(x)
        x, _ = self.pretrained_model.GRU2(x)
        x = self.pretrained_model.dropout3(x)
        x = x[:, -1, :]
        lifetime_output = self.linear_lifetime(x)
        return lifetime_output

# 加載預訓練模型並凍結權重
pretrained_model = S_DoubleGRU().to(device)
pretrained_model.load_state_dict(torch.load('LSTMDoubleGRU.pth'))
for param in pretrained_model.parameters():
    param.requires_grad = False

# 遷移學習模型
transfer_model = TransferLearningModel(pretrained_model, hidden_size=hidden1).to(device)
for param in transfer_model.linear_lifetime.parameters():
    param.requires_grad = True


# 訓練和評估模型
criterion = nn.HuberLoss(delta=1.0)
optimizer = optim.Adam(transfer_model.parameters(), lr=ir, weight_decay=l2_lambda)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.9)  # 調整 gamma

def train_model(epochs, model, criterion, optimizer, scheduler):
    train_losses = []
    test_losses = []
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_train_loss = 0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            y_pred_train = model(X_batch)
            loss = criterion(y_pred_train, y_batch)
            loss.backward()
            optimizer.step()
            epoch_train_loss += loss.item()
        train_losses.append(epoch_train_loss / len(train_loader))

        scheduler.step()
        model.eval()
        epoch_test_loss = 0
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                y_pred_test = model(X_batch)
                loss = criterion(y_pred_test, y_batch)
                epoch_test_loss += loss.item()
        test_losses.append(epoch_test_loss / len(test_loader))

        if epoch % 100 == 0:
            print(f'Epoch {epoch}: Train Loss: {train_losses[-1]:.4f}, Test Loss: {test_losses[-1]:.4f}')

    return train_losses, test_losses

start_time = time.time()

# 初始訓練階段
train_losses, test_losses = train_model(initial_epochs, transfer_model, criterion, optimizer, scheduler)

# 解凍部分層
for param in pretrained_model.GRU1.parameters():
    param.requires_grad = True
for param in pretrained_model.GRU2.parameters():
    param.requires_grad = True

# 繼續訓練模型
more_train_losses, more_test_losses = train_model(total_epochs - initial_epochs, transfer_model, criterion, optimizer, scheduler)

# 合併損失
train_losses.extend(more_train_losses)
test_losses.extend(more_test_losses)

end_time = time.time()
print(f'Transfer Learning Time: {end_time - start_time:.4f} seconds')

# 繪製最終訓練的損失曲線
plt.figure(figsize=(10, 6))
plt.plot(np.arange(total_epochs), train_losses, label='Train Loss')
plt.plot(np.arange(total_epochs), test_losses, label='Test Loss')
plt.title("Training Loss Curve")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.show()

train_plot_lifetime = np.ones(len(data)) * np.nan
test_plot_lifetime = np.ones(len(data)) * np.nan

# 訓練集預測
X_train_full, y_train_lifetime_full = create_dataset(train_data, lookback)

with torch.no_grad():
    transfer_model.eval()
    y_pred_train_lifetime = transfer_model(X_train_full)

    start_index = lookback
    end_index = start_index + len(y_pred_train_lifetime)
    train_plot_lifetime[start_index:end_index] = y_pred_train_lifetime.view(-1).cpu().numpy()

# 測試集預測
X_test, y_lifetime_test = create_dataset(test_data, lookback=lookback)
with torch.no_grad():
    y_pred_test_lifetime = transfer_model(X_test)
    test_plot_lifetime[int(0.8 * len(data)) + lookback:int(0.8 * len(data)) + lookback + len(y_pred_test_lifetime)] = y_pred_test_lifetime.view(-1).cpu().numpy()

# 繪製預測結果
plt.figure(figsize=(10, 6))
plt.plot(df.index, data[:, -1], label='Actual Lifetime')
plt.plot(df.index-1, train_plot_lifetime, label='Train Prediction')
plt.plot(df.index-1, test_plot_lifetime, label='Test Prediction')
plt.title('Residual Lifetime Prediction')
plt.xlabel('Point')
plt.ylabel('Residual Lifetime (Normalization)')
plt.legend()
plt.grid(True)
plt.show()

# 計算 RMSE, MSE, MAE 和 R²
def calculate_metrics(true, pred):
    rmse = np.sqrt(mean_squared_error(true, pred))
    mse = mean_squared_error(true, pred)
    mae = np.mean(np.abs(true - pred))
    r2 = r2_score(true, pred)
    return rmse, mse, mae, r2

# 計算並打印指標
test_rmse_lifetime, test_mse_lifetime, test_mae_lifetime, test_r2_lifetime = calculate_metrics(y_lifetime_test.cpu().numpy(), y_pred_test_lifetime.cpu().numpy())
print(f'Test RMSE Lifetime: {test_rmse_lifetime:.4f}, MSE Lifetime: {test_mse_lifetime:.4f}, MAE Lifetime: {test_mae_lifetime:.4f}, R² Lifetime: {test_r2_lifetime:.4f}')

# 訓練完成後保存模型
model_save_path = 'TL.pth'
torch.save(transfer_model.state_dict(), model_save_path)
print(f'Model saved to {model_save_path}')