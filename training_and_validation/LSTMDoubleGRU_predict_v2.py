from pathlib import Path
from typing import List, Optional, Tuple
import warnings

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import MinMaxScaler

# 避免某些 CPU / MKL 環境下 GRU 推論過慢或卡住。
torch.set_num_threads(1)


# ============================================================
# CONFIG：之後只需要改這一區
# ============================================================

# 1) 預測模式：
#    "single"：只預測 INPUT_CSV 一份檔案。
#    "folder"：預測 INPUT_FOLDER 資料夾內所有 CSV。
PREDICT_MODE = "folder"

# 2) 單一檔案模式使用：要預測的 CSV。
#    Windows 路徑建議寫成 r"C:\\folder\\file.csv"。
INPUT_CSV = "S7000F1400ae1ap1ex3_RUL10%.csv"

# 3) 資料夾批次模式使用：放待預測 CSV 的資料夾。
#    程式會抓這個資料夾內符合 CSV_PATTERN 的檔案逐一預測。
INPUT_FOLDER = r"S7000F2800_Gear_4_ex1_curve2_12%_RUL_Output"

# 4) 批次模式要抓哪些檔案。
CSV_PATTERN = "*.csv"

# 5) 是否連同子資料夾一起搜尋 CSV。
#    False：只預測 INPUT_FOLDER 這一層。
#    True ：包含 INPUT_FOLDER 底下所有子資料夾。
RECURSIVE = False

# 6) 已訓練好的模型權重檔。
WEIGHTS_PATH = "S_DoubleGRU_trained.pth"

# 7) 當初訓練 S_DoubleGRU_trained.pth 的 CSV。
#    必須包含：S, Chip load, addRMS, time, wear, wear rate, lifetime
#    這份檔案用來建立 MinMaxScaler，並把 lifetime 反正規化成秒數。
SCALER_CSV = "33557799.csv"

# 8) 輸出位置。
#    single 模式：輸出到 OUTPUT_CSV。
#    folder 模式：輸出到 OUTPUT_ROOT / 輸入資料夾名稱 / 每個檔案的預測結果。
OUTPUT_CSV = "S_DoubleGRU_output_original_wear_lifetime.csv"
OUTPUT_ROOT = "prediction_results"

# 9) folder 模式的輸出子資料夾名稱。
#    None：自動使用 INPUT_FOLDER 的資料夾名稱。
#    例如設成 "my_results"，就會輸出到 OUTPUT_ROOT / my_results。
OUTPUT_SUBFOLDER_NAME = None

# 10) folder 模式輸出檔名設定。
#     例如原檔：abc.csv，OUTPUT_FILE_SUFFIX="_predicted"，輸出：abc_predicted.csv
OUTPUT_FILE_SUFFIX = "_predicted"

# 11) 若輸出檔案已存在，是否覆蓋。
OVERWRITE_EXISTING = True

# 12) 某個檔案失敗時是否直接停止。
#     False：失敗的檔案會印出錯誤，繼續跑下一個。
#     True ：遇到錯誤直接中止。
STOP_ON_ERROR = False

# 13) 模型 lookback，必須和訓練時一致。原 LSTMDoubleGRU.py 是 15。
LOOKBACK = 15

# 14) True：無論輸入是否已有 wear / wear rate，都重新由 addRMS + time 產生。
#     False：若輸入已有 wear / wear rate，就直接使用輸入值。
FORCE_DERIVE_WEAR = True

# 15) 第一段資料因不足 LOOKBACK 筆，模型無法直接預測 lifetime。
#     "blank"：前 LOOKBACK-1 筆 lifetime 留白，最誠實。
#     "first_prediction"：前 LOOKBACK-1 筆使用第一個可預測值補上，方便整欄都有數字。
INITIAL_LIFETIME_FILL = "blank"

# 16) 模型偶爾可能輸出小於 0 的 RUL，工程判讀時通常修正為 0。
CLIP_LIFETIME_TO_ZERO = True

# ============================================================
# 以下通常不用修改
# ============================================================

INPUT_SIZE = 6
HIDDEN_SIZE = 128
HIDDEN_SIZE1 = 128
DROPOUT_RATE = 0.5

BASE_COLUMNS = ["S", "Chip load", "addRMS", "time"]
FEATURE_COLUMNS = ["S", "Chip load", "addRMS", "time", "wear", "wear rate"]
TARGET_COLUMN = "lifetime"

SCRIPT_DIR = Path(__file__).resolve().parent


class S_DoubleGRU(nn.Module):
    """必須與訓練 S_DoubleGRU_trained.pth 時的模型架構完全一致。"""

    def __init__(self, input_size=INPUT_SIZE, hidden_size=HIDDEN_SIZE,
                 hidden_size1=HIDDEN_SIZE1, dropout_rate=DROPOUT_RATE):
        super().__init__()
        self.GRU1 = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.dropout1 = nn.Dropout(dropout_rate)
        self.GRU2 = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size1,
            num_layers=1,
            batch_first=True,
        )
        self.dropout2 = nn.Dropout(dropout_rate)
        self.linear_lifetime = nn.Linear(hidden_size1, 1)

    def forward(self, x):
        x, _ = self.GRU1(x)
        x = self.dropout1(x)
        x, _ = self.GRU2(x)
        x = self.dropout2(x)
        x = x[:, -1, :]
        return self.linear_lifetime(x)


def resolve_path(path_text: str) -> Path:
    """相對路徑會以本程式所在資料夾為基準。"""
    path = Path(path_text)
    if path.is_absolute():
        return path
    return SCRIPT_DIR / path


def clean_col_name(col) -> str:
    col = str(col).replace("\ufeff", "").replace("\u00a0", " ")
    return " ".join(col.strip().split())


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """把常見欄位名稱轉成模型使用的標準欄位名稱。"""
    df = df.copy()
    df.columns = [clean_col_name(col) for col in df.columns]

    rename_map = {
        "Chip_load": "Chip load",
        "chip_load": "Chip load",
        "chip load": "Chip load",
        "chipload": "Chip load",
        "Chipload": "Chip load",
        "Chip Load": "Chip load",
        "AddRMS": "addRMS",
        "addrms": "addRMS",
        "add rms": "addRMS",
        "Add RMS": "addRMS",
        "addYRms": "addRMS",
        "Time": "time",
        "useTime": "time",
        "UseTime": "time",
        "ToolWear": "wear",
        "Tool Wear": "wear",
        "Wear": "wear",
        "Wear_rate": "wear rate",
        "wear_rate": "wear rate",
        "Wear Rate": "wear rate",
        "WearRate": "wear rate",
        "Lifetime": "lifetime",
        "LifeTime": "lifetime",
    }
    return df.rename(columns={col: rename_map.get(col, col) for col in df.columns})


def check_required_columns(df: pd.DataFrame, required_columns: List[str], source_name: str):
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"{source_name} 缺少必要欄位：{missing}\n目前欄位：{df.columns.tolist()}")


def ensure_numeric(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    df = df.copy()
    for col in columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if df[columns].isna().any().any():
        bad_cols = df[columns].columns[df[columns].isna().any()].tolist()
        raise ValueError(f"欄位 {bad_cols} 含有無法轉成數字的值，請先清理資料。")
    return df


def normalize_0_1(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    v_min = np.nanmin(values)
    v_max = np.nanmax(values)
    if not np.isfinite(v_min) or not np.isfinite(v_max) or np.isclose(v_max, v_min):
        return np.zeros_like(values, dtype=float)
    return (values - v_min) / (v_max - v_min)


def get_reference_min_max(reference_df: Optional[pd.DataFrame], column: str) -> Optional[Tuple[float, float]]:
    if reference_df is None or column not in reference_df.columns:
        return None
    values = pd.to_numeric(reference_df[column], errors="coerce").dropna()
    if values.empty:
        return None
    col_min = float(values.min())
    col_max = float(values.max())
    if not np.isfinite(col_min) or not np.isfinite(col_max) or np.isclose(col_min, col_max):
        return None
    return col_min, col_max


def map_progress_to_reference_range(progress: np.ndarray, reference_range: Optional[Tuple[float, float]]) -> np.ndarray:
    progress = np.asarray(progress, dtype=float)
    if reference_range is None:
        return progress
    ref_min, ref_max = reference_range
    return ref_min + progress * (ref_max - ref_min)


def derive_wear_and_wear_rate(
    df: pd.DataFrame,
    reference_df: Optional[pd.DataFrame],
    lookback: int,
) -> pd.DataFrame:
    """由 addRMS 與 time 推估 wear / wear rate。"""
    df = df.copy()
    check_required_columns(df, BASE_COLUMNS, "INPUT_CSV")
    df = ensure_numeric(df, BASE_COLUMNS)

    add_rms = df["addRMS"].astype(float).to_numpy()
    time_values = df["time"].astype(float).to_numpy()

    if len(df) < 2:
        raise ValueError("至少需要 2 筆資料才能推估 wear rate。")

    if np.any(np.diff(time_values) <= 0):
        warnings.warn("time 欄位不是嚴格遞增，wear rate 將依目前資料順序計算。", UserWarning)

    baseline_window = min(max(3, lookback), len(add_rms))
    baseline = float(np.median(add_rms[:baseline_window]))

    degradation = np.clip(add_rms - baseline, 0.0, None)
    if np.isclose(np.nanmax(degradation), np.nanmin(degradation)):
        wear_progress = normalize_0_1(time_values)
    else:
        wear_progress = normalize_0_1(degradation)

    # 磨耗理論上不應該下降，因此使用累積最大值平滑成單調遞增。
    wear_progress = np.maximum.accumulate(wear_progress)
    wear_progress = np.clip(wear_progress, 0.0, 1.0)

    wear_range = get_reference_min_max(reference_df, "wear")
    df["wear"] = map_progress_to_reference_range(wear_progress, wear_range)

    # wear rate 用 wear progress 對 time 的梯度。
    safe_time = time_values.copy()
    if np.any(np.diff(safe_time) == 0):
        safe_time = np.arange(len(safe_time), dtype=float)

    wear_rate_progress = np.gradient(wear_progress, safe_time)
    wear_rate_progress = np.clip(wear_rate_progress, 0.0, None)
    wear_rate_progress = (
        pd.Series(wear_rate_progress)
        .rolling(window=5, min_periods=1, center=True)
        .mean()
        .to_numpy()
    )
    wear_rate_progress = normalize_0_1(wear_rate_progress)

    wear_rate_range = get_reference_min_max(reference_df, "wear rate")
    df["wear rate"] = map_progress_to_reference_range(wear_rate_progress, wear_rate_range)
    return df


def load_state_dict_safely(weights_path: Path, device: torch.device):
    try:
        return torch.load(weights_path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(weights_path, map_location=device)


def create_prediction_dataset(feature_data: np.ndarray, lookback: int, device: torch.device):
    X = []
    prediction_indices = []

    for i in range(len(feature_data) - lookback + 1):
        X.append(feature_data[i:i + lookback, :])
        prediction_indices.append(i + lookback - 1)

    if not X:
        raise ValueError(f"資料筆數不足。至少需要 lookback={lookback} 筆，但目前只有 {len(feature_data)} 筆。")

    X = np.asarray(X, dtype=np.float32)
    return torch.tensor(X, dtype=torch.float32).to(device), prediction_indices


def prepare_runtime_objects():
    weights_path = resolve_path(WEIGHTS_PATH)
    scaler_path = resolve_path(SCALER_CSV)

    if not weights_path.exists():
        raise FileNotFoundError(f"找不到 WEIGHTS_PATH：{weights_path}")
    if not scaler_path.exists():
        raise FileNotFoundError(f"找不到 SCALER_CSV：{scaler_path}")

    reference_df = normalize_column_names(pd.read_csv(scaler_path))
    check_required_columns(reference_df, FEATURE_COLUMNS + [TARGET_COLUMN], str(scaler_path))
    reference_df = ensure_numeric(reference_df, FEATURE_COLUMNS + [TARGET_COLUMN])

    feature_scaler = MinMaxScaler(feature_range=(0, 1))
    feature_scaler.fit(reference_df[FEATURE_COLUMNS])

    target_scaler = MinMaxScaler(feature_range=(0, 1))
    target_scaler.fit(reference_df[[TARGET_COLUMN]])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = S_DoubleGRU().to(device)
    model.load_state_dict(load_state_dict_safely(weights_path, device))
    model.eval()

    lifetime_min = float(target_scaler.data_min_[0])
    lifetime_max = float(target_scaler.data_max_[0])

    print(f"WEIGHTS    : {weights_path}")
    print(f"SCALER_CSV : {scaler_path}")
    print(f"DEVICE     : {device}")
    print(f"Lifetime scaler range: min={lifetime_min:.6f} sec, max={lifetime_max:.6f} sec")

    return reference_df, feature_scaler, target_scaler, model, device


def predict_one_file(
    input_path: Path,
    output_path: Path,
    reference_df: pd.DataFrame,
    feature_scaler: MinMaxScaler,
    target_scaler: MinMaxScaler,
    model: nn.Module,
    device: torch.device,
) -> pd.DataFrame:
    input_df = normalize_column_names(pd.read_csv(input_path))
    check_required_columns(input_df, BASE_COLUMNS, str(input_path))

    # 保留輸出的原始欄位：清理 / 標準化過後的原始欄位。
    original_output_columns = input_df.columns.tolist()

    input_df = ensure_numeric(input_df, BASE_COLUMNS)

    # 補齊 / 使用 wear、wear rate。
    need_derive_wear = FORCE_DERIVE_WEAR or ("wear" not in input_df.columns) or ("wear rate" not in input_df.columns)
    if need_derive_wear:
        input_df = derive_wear_and_wear_rate(input_df, reference_df=reference_df, lookback=LOOKBACK)
    else:
        input_df = ensure_numeric(input_df, FEATURE_COLUMNS)

    features_scaled = feature_scaler.transform(input_df[FEATURE_COLUMNS])

    X_pred, prediction_indices = create_prediction_dataset(features_scaled, LOOKBACK, device)
    with torch.no_grad():
        y_pred_norm = model(X_pred).detach().cpu().numpy().reshape(-1)

    # 反正規化成 lifetime / RUL seconds。
    y_pred_lifetime_sec = target_scaler.inverse_transform(y_pred_norm.reshape(-1, 1)).reshape(-1)
    if CLIP_LIFETIME_TO_ZERO:
        y_pred_lifetime_sec = np.clip(y_pred_lifetime_sec, 0.0, None)

    # 最終輸出：原始資料 + wear + wear rate + lifetime。
    output_df = input_df[original_output_columns].copy()

    # 避免原始欄位已經有同名欄位時重複。
    for col in ["wear", "wear rate", "lifetime"]:
        if col in output_df.columns:
            output_df = output_df.drop(columns=[col])

    output_df["wear"] = input_df["wear"].to_numpy()
    output_df["wear rate"] = input_df["wear rate"].to_numpy()
    output_df["lifetime"] = np.nan
    output_df.loc[prediction_indices, "lifetime"] = y_pred_lifetime_sec

    if INITIAL_LIFETIME_FILL == "first_prediction":
        first_idx = prediction_indices[0]
        output_df.loc[: first_idx - 1, "lifetime"] = output_df.loc[first_idx, "lifetime"]
    elif INITIAL_LIFETIME_FILL == "blank":
        pass
    else:
        raise ValueError("INITIAL_LIFETIME_FILL 只能是 'blank' 或 'first_prediction'")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    return output_df


def run_single_mode():
    input_path = resolve_path(INPUT_CSV)
    output_path = resolve_path(OUTPUT_CSV)

    if not input_path.exists():
        raise FileNotFoundError(f"找不到 INPUT_CSV：{input_path}")

    reference_df, feature_scaler, target_scaler, model, device = prepare_runtime_objects()

    print(f"INPUT_CSV  : {input_path}")
    print(f"OUTPUT_CSV : {output_path}")

    output_df = predict_one_file(
        input_path=input_path,
        output_path=output_path,
        reference_df=reference_df,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler,
        model=model,
        device=device,
    )

    print(f"Saved: {output_path}")
    print(f"Output columns: {output_df.columns.tolist()}")


def get_folder_output_dir(input_folder: Path) -> Path:
    output_root = resolve_path(OUTPUT_ROOT)
    subfolder_name = OUTPUT_SUBFOLDER_NAME if OUTPUT_SUBFOLDER_NAME else input_folder.name
    return output_root / subfolder_name


def list_input_csv_files(input_folder: Path) -> List[Path]:
    if RECURSIVE:
        files = sorted(input_folder.rglob(CSV_PATTERN))
    else:
        files = sorted(input_folder.glob(CSV_PATTERN))

    scaler_path = resolve_path(SCALER_CSV).resolve()
    output_root = resolve_path(OUTPUT_ROOT).resolve()

    filtered_files = []
    for file_path in files:
        resolved = file_path.resolve()
        if resolved == scaler_path:
            continue
        # 避免 RECURSIVE=True 時把輸出資料夾內的結果又拿來預測。
        try:
            resolved.relative_to(output_root)
            continue
        except ValueError:
            pass
        filtered_files.append(file_path)

    return filtered_files


def make_output_path(input_file: Path, input_folder: Path, output_dir: Path) -> Path:
    if RECURSIVE:
        relative_parent = input_file.parent.relative_to(input_folder)
        target_dir = output_dir / relative_parent
    else:
        target_dir = output_dir

    output_name = f"{input_file.stem}{OUTPUT_FILE_SUFFIX}.csv"
    return target_dir / output_name


def run_folder_mode():
    input_folder = resolve_path(INPUT_FOLDER)
    if not input_folder.exists():
        raise FileNotFoundError(f"找不到 INPUT_FOLDER：{input_folder}")
    if not input_folder.is_dir():
        raise NotADirectoryError(f"INPUT_FOLDER 不是資料夾：{input_folder}")

    output_dir = get_folder_output_dir(input_folder)
    files = list_input_csv_files(input_folder)

    if not files:
        raise FileNotFoundError(f"在 {input_folder} 找不到符合 {CSV_PATTERN} 的 CSV 檔案。")

    reference_df, feature_scaler, target_scaler, model, device = prepare_runtime_objects()

    print(f"INPUT_FOLDER : {input_folder}")
    print(f"OUTPUT_FOLDER: {output_dir}")
    print(f"CSV files    : {len(files)}")

    success_count = 0
    fail_count = 0

    for index, input_file in enumerate(files, start=1):
        output_path = make_output_path(input_file, input_folder, output_dir)

        if output_path.exists() and not OVERWRITE_EXISTING:
            print(f"[{index}/{len(files)}] Skip existing: {output_path}")
            continue

        try:
            predict_one_file(
                input_path=input_file,
                output_path=output_path,
                reference_df=reference_df,
                feature_scaler=feature_scaler,
                target_scaler=target_scaler,
                model=model,
                device=device,
            )
            success_count += 1
            print(f"[{index}/{len(files)}] Saved: {output_path}")
        except Exception as exc:
            fail_count += 1
            print(f"[{index}/{len(files)}] Failed: {input_file}")
            print(f"    Error: {exc}")
            if STOP_ON_ERROR:
                raise

    print("Batch prediction finished.")
    print(f"Success: {success_count}")
    print(f"Failed : {fail_count}")
    print(f"Output folder: {output_dir}")


def main():
    mode = PREDICT_MODE.strip().lower()
    if mode == "single":
        run_single_mode()
    elif mode == "folder":
        run_folder_mode()
    else:
        raise ValueError("PREDICT_MODE 只能是 'single' 或 'folder'")


if __name__ == "__main__":
    main()
