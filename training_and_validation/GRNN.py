import numpy as np
from sklearn import preprocessing
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error as MSE
from math import sqrt 
from pyGRNN import GRNN
import pandas as pd
import matplotlib.pyplot as plt
import joblib  # 用於保存和加載模型
import time

# 從 CSV 文件中讀取數據
df = pd.read_csv('19-4.csv')

# 提取特徵數據 X 和目標數據 y
#'Chipload', 'Material', 'addYRms', 'useTime','ToolWear','WearRate','lifetime'
X = df[['S', 'Chip load', 'XaddRMS', 'ZaddRMS', 'time']]
y = df['ra2']

# 對特徵數據進行標準化
scaler_X = MinMaxScaler(feature_range=(0, 1))
X_scaled = scaler_X.fit_transform(X)

# 對目標數據進行標準化
scaler_y = MinMaxScaler(feature_range=(0, 1))
y_scaled = scaler_y.fit_transform(y.values.reshape(-1, 1)).flatten()

# 將數據拆分為訓練集和測試集
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_scaled, test_size=0.2, random_state=42)

# 使用 Isotropic GRNN 進行網格搜索交叉驗證以選擇最佳帶寬
IGRNN = GRNN()
params_IGRNN = {'kernel': ["RBF"],
                'sigma': list(np.arange(0.1, 4, 0.01)),
                'calibration': ['None']}
grid_IGRNN = GridSearchCV(estimator=IGRNN,
                          param_grid=params_IGRNN,
                          scoring='neg_mean_squared_error',
                          cv=10,
                          verbose=1)
grid_IGRNN.fit(X_train, y_train)
best_model = grid_IGRNN.best_estimator_

# 保存模型
joblib.dump(best_model, 'FGRNNlifetime.pkl')


print("模型和標準化器已保存")

# 訓練集和測試集的預測
y_train_pred = best_model.predict(X_train)
y_test_pred = best_model.predict(X_test)

# 反標準化預測結果
y_train_pred_orig = scaler_y.inverse_transform(y_train_pred.reshape(-1, 1)).flatten()
y_train_orig = scaler_y.inverse_transform(y_train.reshape(-1, 1)).flatten()
y_test_pred_orig = scaler_y.inverse_transform(y_test_pred.reshape(-1, 1)).flatten()
y_test_orig = scaler_y.inverse_transform(y_test.reshape(-1, 1)).flatten()

# 計算均方誤差（MSE）
mse_train = MSE(y_train_pred, y_train)
mse_test = MSE(y_test_pred, y_test)
mse_train_orig = MSE(y_train_pred_orig, y_train_orig)
mse_test_orig = MSE(y_test_pred_orig, y_test_orig)

# 計算均方根誤差（RMSE）
rmse_train = sqrt(mse_train)
rmse_test = sqrt(mse_test)
rmse_train_orig = sqrt(mse_train_orig)
rmse_test_orig = sqrt(mse_test_orig)

# 繪制標準化後的數據
plt.figure(figsize=(14, 7))

# 訓練集
plt.subplot(1, 2, 1)
plt.plot(y_train, label='Actual Train', color='blue')  # 實際值
plt.plot(y_train_pred, label='Predicted Train', color='red')  # 預測值
plt.title('Surface Roughness Train : Predicted vs Actual')
plt.ylabel('Surface Roughness (Normalization)')
plt.xlabel('Point')
plt.legend()

# 測試集
plt.subplot(1, 2, 2)
plt.plot(y_test, label='Actual Test', color='blue')  # 實際值
plt.plot(y_test_pred, label='Predicted Test', color='green')  # 預測值
plt.title('Surface Roughness Test : Predicted vs Actual')
plt.ylabel('Surface Roughness (Normalization)')
plt.xlabel('Point')
plt.legend()

plt.tight_layout()
plt.show()

# 繪制反標準化後的數據
plt.figure(figsize=(14, 7))

# 訓練集
plt.subplot(1, 2, 1)
plt.plot(y_train_orig, label='Actual Train', color='blue')  # 實際值
plt.plot(y_train_pred_orig, label='Predicted Train', color='red')  # 預測值
plt.title('Surface Roughness Train : Predicted vs Actual')
plt.ylabel('Surface Roughness')
plt.xlabel('Point')
plt.legend()

# 測試集
plt.subplot(1, 2, 2)
plt.plot(y_test_orig, label='Actual Test', color='blue')  # 實際值
plt.plot(y_test_pred_orig, label='Predicted Test', color='green')  # 預測值
plt.title('Surface Roughness Test : Predicted vs Actual')
plt.ylabel('Surface Roughness')
plt.xlabel('Point')
plt.legend()

plt.tight_layout()
plt.show()

print("Train RMSE (標準化後的預測):", rmse_train)
print("Test RMSE (標準化後的預測):", rmse_test)
print("Train RMSE (反標準化後的預測):", rmse_train_orig)
print("Test RMSE (反標準化後的預測):", rmse_test_orig)
