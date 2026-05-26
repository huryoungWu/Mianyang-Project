import os
import math
import random
from copy import deepcopy
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error


CONFIG = {
    "file_path": r"D:\MachineView\Short_Term_Flow_Predict_And_Find_Strategy\simple_delivery_dlinear\raw_data\mianyang_data_1112_0225.csv",   # 训练集文件
    "test_file_path": r"D:\MachineView\Short_Term_Flow_Predict_And_Find_Strategy\simple_delivery_dlinear\raw_data\1_data_0225_0309.csv",     # 【新增】测试集文件路径，请确保该文件存在
    "encoding": "gbk",
    "resample_freq": "30min",

    # 正式业务目标：一次性预测未来1天
    "lookback_days": 7,
    "predict_days": 1,
    "stride": 1,   # 10分钟频率下，6步=1小时。比stride=1更稳

    # 时间顺序切分
    "train_ratio": 0.9,
    "test_ratio": 0.1,

    # 模型参数
    "hidden_dim": 64,
    "num_layers": 2,
    "dropout": 0.1,

    # teacher forcing
    "teacher_forcing_ratio": 0.1,

    # 优化参数
    "batch_size": 32,
    "epochs": 100,
    "learning_rate": 0.002,
    "weight_decay": 1e-5,
    "patience": 20,
    "min_delta": 1e-4,

    "seed": 42,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "result_dir": None,
}


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


class DataProcessor:
    def __init__(self, config):
        self.config = config
        self.feature_scaler = StandardScaler()
        self.target_scaler = StandardScaler()
        # 【修改点1】：只预测 Total_Flow
        self.target_cols = ["Total_Flow"] 
        self.feature_cols = None

    def load_raw(self):
        file_path = self.config["file_path"]
        if file_path.endswith(".csv"):
            df = pd.read_csv(file_path, encoding=self.config["encoding"])
        else:
            df = pd.read_excel(file_path)

        if "timestamp" not in df.columns:
            raise ValueError("数据中必须包含 timestamp 列")

        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values("timestamp")
        df = df.set_index("timestamp")
        return df

    def build_base_features(self, df):
        flow_cols = ["一期泵房:出厂水流量1", "一期泵房:出厂水流量2", "三期泵房:出厂水流量"]
        existing_flow_cols = [c for c in flow_cols if c in df.columns]
        if len(existing_flow_cols) == 0:
            raise ValueError("未找到流量列，请检查列名")

        df["Total_Flow"] = df[existing_flow_cols].sum(axis=1)

        pressure_col = "一期泵房:出厂水压力"
        if pressure_col not in df.columns:
            pressure_candidates = [c for c in df.columns if "压力" in c]
            if len(pressure_candidates) == 0:
                raise ValueError("未找到压力列，请检查列名")
            pressure_col = pressure_candidates[0]
        df["Target_Pressure"] = df[pressure_col]

        pump_cols = [c for c in df.columns if ("状态" in c and "泵" in c)]
        if len(pump_cols) > 0:
            df["运行泵数量"] = ((df[pump_cols] > 0) & (df[pump_cols] <= 2)).sum(axis=1)
        else:
            df["运行泵数量"] = 0

        # 注意：这里依然保留压力列，因为它可能作为输入特征帮助预测流量
        # 但最终的 Target 只有 Flow
        out = df[["Total_Flow", "Target_Pressure", "运行泵数量"]].copy()
        return out

    def clean_and_resample(self, df):
        out = df.copy()

        # 连续变量做温和清洗
        # 即使不预测压力，如果压力作为特征输入，也需要清洗
        for col in ["Total_Flow", "Target_Pressure"]:
            if col not in out.columns:
                continue
            s = out[col].copy()
            s[s < 0] = np.nan
            q_low, q_high = s.quantile([0.001, 0.999])
            s[(s < q_low) | (s > q_high)] = np.nan
            out[col] = s

        # 插值填充 NaN
        numeric_cols = out.select_dtypes(include=[np.number]).columns
        out[numeric_cols] = out[numeric_cols].interpolate(method="time")
        out[numeric_cols] = out[numeric_cols].ffill().bfill()

        freq = self.config["resample_freq"]

        res = pd.DataFrame(index=out.resample(freq).mean().index)
        
        # 重采样目标列和特征列
        if "Total_Flow" in out.columns:
            res["Total_Flow"] = out["Total_Flow"].resample(freq).mean()
            
        if "Target_Pressure" in out.columns:
            res["Target_Pressure"] = out["Target_Pressure"].resample(freq).mean()

        #离散状态列保留 last
        if "运行泵数量" in out.columns:
            res["运行泵数量"] = out["运行泵数量"].resample(freq).last()

        res = res.ffill().bfill().dropna()
        return res

    def add_time_features(self, df):
        out = df.copy()
        out["hour"] = out.index.hour
        out["dayofweek"] = out.index.dayofweek
        out["is_weekend"] = (out["dayofweek"] >= 5).astype(int)

        out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
        out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
        out["dow_sin"] = np.sin(2 * np.pi * out["dayofweek"] / 7)
        out["dow_cos"] = np.cos(2 * np.pi * out["dayofweek"] / 7)
        return out

    def add_lag_rolling_features(self, df):
        out = df.copy()

        # 30min频率: 1=30min, 6=3h, 12=6h, 24=12h, 48=1day
        base_vars = ["Total_Flow", "Target_Pressure"]
        lags = [1, 6, 12, 24, 48, 96]
        rolls = [6, 12, 24, 48, 96]

        for col in base_vars:
            if col not in out.columns:
                continue

            # ===== 基础 lag =====
            for lag in lags:
                out[f"{col}_lag_{lag}"] = out[col].shift(lag)

            # ===== 多阶差分 =====
            for d in range(1, 7):
                out[f"{col}_diff_{d}"] = out[col].diff(d)

            # ===== 二阶差分（加速度）=====
            out[f"{col}_acc"] = out[col].diff(1).diff(1)

            # ===== rolling统计 =====
            for w in rolls:
                out[f"{col}_roll_mean_{w}"] = out[col].rolling(w).mean()
                out[f"{col}_roll_std_{w}"] = out[col].rolling(w).std()
                out[f"{col}_roll_min_{w}"] = out[col].rolling(w).min()
                out[f"{col}_roll_max_{w}"] = out[col].rolling(w).max()

            # ===== 趋势特征 =====
            out[f"{col}_trend_6"] = out[col] - out[col].rolling(6).mean()
            out[f"{col}_trend_24"] = out[col] - out[col].rolling(24).mean()

        # =========================
        # ===== 周期特征（核心）=====
        # =========================
        if "Total_Flow" in out.columns:
            out["flow_lag_1day"] = out["Total_Flow"].shift(48)
            out["flow_lag_2day"] = out["Total_Flow"].shift(96)
            # out["flow_lag_7day"] = out["Total_Flow"].shift(48 * 7)

        if "Target_Pressure" in out.columns:
            out["pressure_lag_1day"] = out["Target_Pressure"].shift(48)
            out["pressure_lag_2day"] = out["Target_Pressure"].shift(96)
            # out["pressure_lag_7day"] = out["Target_Pressure"].shift(48 * 7)

        # =========================
        # ===== 物理关系特征 =====
        # =========================
        if "Total_Flow" in out.columns and "Target_Pressure" in out.columns:
            out["flow_pressure_ratio"] = out["Total_Flow"] / (out["Target_Pressure"] + 1e-3)
            out["flow_pressure_diff"] = out["Total_Flow"] - out["Target_Pressure"]

        # =========================
        # ===== 泵相关特征 =====
        # =========================
        if "运行泵数量" in out.columns:
            out["运行泵数量_lag_1"] = out["运行泵数量"].shift(1)
            out["运行泵数量_lag_6"] = out["运行泵数量"].shift(6)

            # 泵变化（启停）
            out["pump_change"] = out["运行泵数量"].diff(1)

            if "Total_Flow" in out.columns:
                out["flow_per_pump"] = out["Total_Flow"] / (out["运行泵数量"] + 1e-3)
                out["flow_mul_pump"] = out["Total_Flow"] * out["运行泵数量"]

        # =========================
        # ===== 波动性增强 =====
        # =========================
        if "Total_Flow" in out.columns:
            out["flow_volatility_6"] = out["Total_Flow"].rolling(6).std()
            out["flow_volatility_24"] = out["Total_Flow"].rolling(24).std()

        # =========================
        # ===== 时间段特征 =====
        # =========================
        if "hour" in out.columns:
            out["is_morning_peak"] = out["hour"].isin([6, 7, 8, 9]).astype(int)
            out["is_evening_peak"] = out["hour"].isin([17, 18, 19, 20]).astype(int)
            out["is_night"] = out["hour"].isin([0, 1, 2, 3, 4]).astype(int)

        # =========================
        # 清理
        # =========================
        out = out.replace([np.inf, -np.inf], np.nan)
        out = out.dropna()

        return out

    def build_feature_table(self):
        df_raw = self.load_raw()
        df_base = self.build_base_features(df_raw)
        df_clean = self.clean_and_resample(df_base)
        df_time = self.add_time_features(df_clean)
        df_feat = self.add_lag_rolling_features(df_time)

        # 输入特征不包含目标本身的未来信息，只包含当前时刻可用的所有特征
        self.feature_cols = df_feat.columns.tolist()
        return df_feat

    def split_by_time(self, df):
        n = len(df)
        train_end = int(n * self.config["train_ratio"])

        df_train = df.iloc[:train_end].copy()
        df_test = df.iloc[train_end:].copy()

        return df_train, df_test

    def fit_scalers(self, df_train):
        self.feature_scaler.fit(df_train[self.feature_cols].values)
        # 只拟合 Total_Flow 的 Scaler
        self.target_scaler.fit(df_train[self.target_cols].values)

    def transform_df(self, df):
        X = self.feature_scaler.transform(df[self.feature_cols].values)
        Y = self.target_scaler.transform(df[self.target_cols].values)
        return X, Y

    def inverse_transform_targets(self, arr):
        arr = np.asarray(arr)
        if arr.size == 0:
            return arr
        if arr.ndim == 2:
            return self.target_scaler.inverse_transform(arr)
        elif arr.ndim == 3:
            shape = arr.shape
            flat = arr.reshape(-1, shape[-1])
            inv = self.target_scaler.inverse_transform(flat)
            return inv.reshape(shape)
        else:
            raise ValueError("只支持2维或3维数组反归一化")

    def make_sequences(self, x_array, y_array):
        freq_minutes = int(self.config["resample_freq"].replace("min", ""))
        points_per_day = (24 * 60) // freq_minutes

        lookback_steps = self.config["lookback_days"] * points_per_day
        horizon_steps = self.config["predict_days"] * points_per_day
        stride = self.config["stride"]

        X, Y = [], []
        total_len = len(x_array)

        for i in range(0, total_len - lookback_steps - horizon_steps + 1, stride):
            x_seq = x_array[i:i + lookback_steps]
            y_seq = y_array[i + lookback_steps:i + lookback_steps + horizon_steps]
            X.append(x_seq)
            Y.append(y_seq)

        return np.array(X, dtype=np.float32), np.array(Y, dtype=np.float32)


class SeqDataset(Dataset):
    def __init__(self, X, Y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.Y = torch.tensor(Y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]


class Encoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

    def forward(self, x):
        outputs, (hidden, cell) = self.lstm(x)
        return hidden, cell


class Decoder(nn.Module):
    def __init__(self, output_dim, hidden_dim, num_layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=output_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x, hidden, cell):
        # x: [B, 1, output_dim]
        out, (hidden, cell) = self.lstm(x, (hidden, cell))
        pred = self.fc(out)   # [B, 1, output_dim]
        return pred, hidden, cell


class Seq2SeqModel(nn.Module):
    # 【修改点3】：默认 output_dim 改为 1
    def __init__(self, input_dim, hidden_dim, num_layers, dropout, output_dim=1):
        super().__init__()
        self.encoder = Encoder(input_dim, hidden_dim, num_layers, dropout)
        self.decoder = Decoder(output_dim, hidden_dim, num_layers, dropout)
        self.output_dim = output_dim

    def forward(self, src, target_len, tgt=None, teacher_forcing_ratio=0.0):
        """
        src: [B, src_len, input_dim]
        tgt: [B, target_len, 1] or None
        """
        batch_size = src.size(0)

        hidden, cell = self.encoder(src)

        # decoder初始输入：全0
        # 【修改点4】：decoder_input 维度改为 1
        decoder_input = torch.zeros(batch_size, 1, self.output_dim, device=src.device)

        outputs = []

        for t in range(target_len):
            out, hidden, cell = self.decoder(decoder_input, hidden, cell)
            outputs.append(out)

            use_teacher_forcing = (tgt is not None) and (random.random() < teacher_forcing_ratio)
            if use_teacher_forcing:
                decoder_input = tgt[:, t:t+1, :]
            else:
                decoder_input = out

        outputs = torch.cat(outputs, dim=1)  # [B, target_len, 1]
        return outputs


class EarlyStopping:
    def __init__(self, patience=10, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best = None
        self.counter = 0
        self.stop = False

    def step(self, val):
        if self.best is None:
            self.best = val
            return False

        if val < self.best - self.min_delta:
            self.best = val
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True

        return self.stop


# 【修改点5】：简化损失函数，只计算 Flow
def weighted_mse_loss(pred, target, flow_weight=1.0):
    # pred/target shape: [B, T, 1]
    flow_loss = ((pred[:, :, 0] - target[:, :, 0]) ** 2).mean()
    return flow_weight * flow_loss


def evaluate(model, loader, device, processor):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_trues = []

    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            pred = model(batch_x, target_len=batch_y.size(1), tgt=None, teacher_forcing_ratio=0.0)
            loss = weighted_mse_loss(pred, batch_y)

            total_loss += loss.item() * len(batch_x)
            all_preds.append(pred.cpu().numpy())
            all_trues.append(batch_y.cpu().numpy())

    if len(all_preds) == 0:
        return {"loss": 0, "flow_mae": 0, "flow_rmse": 0, "y_pred_inv": np.array([]), "y_true_inv": np.array([])}

    avg_loss = total_loss / len(loader.dataset)

    y_pred = np.concatenate(all_preds, axis=0)
    y_true = np.concatenate(all_trues, axis=0)

    y_pred_inv = processor.inverse_transform_targets(y_pred)
    y_true_inv = processor.inverse_transform_targets(y_true)

    # 【修改点6】：只计算 Flow 的指标，索引为 0
    flow_mae = mean_absolute_error(y_true_inv[:, :, 0].reshape(-1), y_pred_inv[:, :, 0].reshape(-1))
    flow_rmse = math.sqrt(mean_squared_error(y_true_inv[:, :, 0].reshape(-1), y_pred_inv[:, :, 0].reshape(-1)))

    return {
        "loss": avg_loss,
        "flow_mae": flow_mae,
        "flow_rmse": flow_rmse,
        "y_pred_inv": y_pred_inv,
        "y_true_inv": y_true_inv
    }


# 【修改点7】：简化绘图，只画流量
def plot_prediction_cases(y_true_inv, y_pred_inv, save_path, num_cases=5, title_prefix="Test"):
    if len(y_true_inv) == 0:
        return

    indices = np.linspace(0, len(y_true_inv) - 1, min(num_cases, len(y_true_inv)), dtype=int)

    plt.rcParams["font.sans-serif"] = ["SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    # 【修改点8】：图形高度调整，因为每行只有一个图
    plt.figure(figsize=(18, 3 * len(indices)))

    for i, idx in enumerate(indices):
        plt.subplot(len(indices), 1, i + 1)
        plt.plot(y_true_inv[idx, :, 0], label="真实流量")
        plt.plot(y_pred_inv[idx, :, 0], label="预测流量", linestyle="--")
        plt.title(f"{title_prefix} Case {i+1} - Total_Flow")
        plt.xlabel("未来时间步")
        plt.ylabel("流量")
        plt.legend()
        plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()


# 【新增功能】绘制误差分布图
def plot_error_distribution(y_true_inv, y_pred_inv, save_path, title_prefix="Test"):
    """
    绘制测试集预测误差的分布情况
    """
    if len(y_true_inv) == 0:
        return

    # 展平数据以获取所有预测点的误差
    # y_true_inv shape: [N_samples, T_horizon, 1]
    y_true_flat = y_true_inv[:, :, 0].reshape(-1)
    y_pred_flat = y_pred_inv[:, :, 0].reshape(-1)
    
    # 计算绝对误差
    abs_errors = np.abs(y_true_flat - y_pred_flat)
    # 计算相对误差 (避免除以0)
    relative_errors = np.where(y_true_flat != 0, abs_errors / np.abs(y_true_flat), 0)
    
    plt.rcParams["font.sans-serif"] = ["SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # 1. 绝对误差分布直方图
    axes[0].hist(abs_errors, bins=50, color='steelblue', edgecolor='black', alpha=0.7)
    axes[0].axvline(np.mean(abs_errors), color='red', linestyle='--', label=f'Mean AE: {np.mean(abs_errors):.2f}')
    axes[0].axvline(np.median(abs_errors), color='green', linestyle='--', label=f'Median AE: {np.median(abs_errors):.2f}')
    axes[0].set_title(f"{title_prefix} Absolute Error Distribution")
    axes[0].set_xlabel("Absolute Error")
    axes[0].set_ylabel("Frequency")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # 2. 相对误差分布直方图 (限制范围以便观察，例如 0-20%)
    # 过滤掉极大的相对误差以便更好地展示主体分布
    mask = relative_errors < 0.5  # 只展示相对误差小于50%的部分
    rel_err_display = relative_errors[mask]
    
    axes[1].hist(rel_err_display * 100, bins=50, color='coral', edgecolor='black', alpha=0.7)
    axes[1].axvline(np.mean(rel_err_display) * 100, color='red', linestyle='--', label=f'Mean RE: {np.mean(rel_err_display)*100:.2f}%')
    axes[1].axvline(np.median(rel_err_display) * 100, color='green', linestyle='--', label=f'Median RE: {np.median(rel_err_display)*100:.2f}%')
    axes[1].set_title(f"{title_prefix} Relative Error Distribution (<50%)")
    axes[1].set_xlabel("Relative Error (%)")
    axes[1].set_ylabel("Frequency")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"✅ 误差分布图已保存: {save_path}")


def main():
    set_seed(CONFIG["seed"])

    device = torch.device(CONFIG["device"])
    print(f"🚀 Device: {device}")

    if CONFIG["result_dir"] is None:
        result_dir = f"results_seq2seq_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    else:
        result_dir = CONFIG["result_dir"]

    ensure_dir(result_dir)
    print(f"📁 结果目录: {result_dir}")

    processor = DataProcessor(CONFIG)
    
    # 1. 处理训练集
    print("🔄 正在处理训练集数据...")
    # 临时修改 config 中的 file_path 指向训练集文件，以便 build_feature_table 使用
    original_file_path = CONFIG["file_path"]
    
    # 构建训练集特征
    # 注意：build_feature_table 内部调用 load_raw，load_raw 读取的是 CONFIG["file_path"]
    df_train_feat = processor.build_feature_table()
    print(f"✅ 训练集特征表大小: {df_train_feat.shape}")
    print(f"训练集时间范围: {df_train_feat.index.min()} ~ {df_train_feat.index.max()}")

    # 2. 处理测试集
    print("🔄 正在处理测试集数据...")
    test_file = CONFIG.get("test_file_path")
    if not test_file or not os.path.exists(test_file):
        raise FileNotFoundError(f"测试集文件未找到: {test_file}。请确认文件路径正确。")
    
    # 临时切换文件路径以加载测试集
    CONFIG["file_path"] = test_file
    # 创建一个新的 processor 实例或者重置状态，避免 scaler 污染
    # 这里我们复用 processor，但重新构建特征表
    df_test_feat = processor.build_feature_table()
    print(f"✅ 测试集特征表大小: {df_test_feat.shape}")
    print(f"测试集时间范围: {df_test_feat.index.min()} ~ {df_test_feat.index.max()}")
    
    # 恢复配置（可选，防止后续误用）
    CONFIG["file_path"] = original_file_path

    # 3. 拟合 scaler (仅使用训练集)
    processor.fit_scalers(df_train_feat)

    # 4. 转换数据
    # 注意：这里直接使用上面构建好的 df_train_feat 和 df_test_feat
    x_train_all, y_train_all = processor.transform_df(df_train_feat)
    x_test_all, y_test_all = processor.transform_df(df_test_feat)

    # 5. 构建序列
    X_train, Y_train = processor.make_sequences(x_train_all, y_train_all)
    X_test, Y_test = processor.make_sequences(x_test_all, y_test_all)


    print(f"X_train={X_train.shape}, Y_train={Y_train.shape}")
    print(f"X_test={X_test.shape}, Y_test={Y_test.shape}")

    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError("样本数为0，请检查数据量，或调小lookback_days / stride")

    train_loader = DataLoader(SeqDataset(X_train, Y_train), batch_size=CONFIG["batch_size"], shuffle=True)
    test_loader = DataLoader(SeqDataset(X_test, Y_test), batch_size=CONFIG["batch_size"], shuffle=False)

    # 【修改点9】：output_dim=1
    model = Seq2SeqModel(
        input_dim=X_train.shape[2],
        hidden_dim=CONFIG["hidden_dim"],
        num_layers=CONFIG["num_layers"],
        dropout=CONFIG["dropout"],
        output_dim=1
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["learning_rate"], weight_decay=CONFIG["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
    early_stopper = EarlyStopping(CONFIG["patience"], CONFIG["min_delta"])

    best_state = None
    best_test_loss = float("inf")
    history = []

    print("\n🚀 开始训练 Seq2Seq (Only Flow)")
    print("-" * 90)
    print(f"{'Epoch':<8}{'TrainLoss':<15}{'TestLoss':<15}{'FlowMAE':<15}{'LR':<12}")
    print("-" * 90)

    for epoch in range(1, CONFIG["epochs"] + 1):
        model.train()
        train_loss_sum = 0.0

        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            pred = model(
                batch_x,
                target_len=batch_y.size(1),
                tgt=batch_y,
                teacher_forcing_ratio=CONFIG["teacher_forcing_ratio"]
            )

            loss = weighted_mse_loss(pred, batch_y)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss_sum += loss.item() * len(batch_x)

        train_loss = train_loss_sum / len(train_loader.dataset)
        test_metrics = evaluate(model, test_loader, device, processor)
        test_loss = test_metrics["loss"]
        scheduler.step(test_loss)

        lr_now = optimizer.param_groups[0]["lr"]

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "test_loss": test_loss,
            "flow_mae": test_metrics["flow_mae"],
            "lr": lr_now
        })

        print(f"{epoch:<8}{train_loss:<15.6f}{test_loss:<15.6f}{test_metrics['flow_mae']:<15.4f}{lr_now:<12.6f}")

        if test_loss < best_test_loss:
            best_test_loss = test_loss
            best_state = deepcopy(model.state_dict())
            torch.save(best_state, os.path.join(result_dir, "best_seq2seq_model.pth"))

        if early_stopper.step(test_loss):
            print(f"\n🛑 Early stopping at epoch={epoch}")
            break

    history_df = pd.DataFrame(history)
    history_df.to_csv(os.path.join(result_dir, "train_history.csv"), index=False)

    # 加载最佳模型用于最终评估和绘图
    if best_state is not None:
        model.load_state_dict(best_state)

    print("\n📊 最终评估")
    
    # 1. 评估并获取训练集预测结果
    train_metrics = evaluate(model, train_loader, device, processor)
    # 2. 评估并获取测试集预测结果
    test_metrics = evaluate(model, test_loader, device, processor)

    def print_metrics(name, metrics):
        print(
            f"{name}: "
            f"Loss={metrics['loss']:.6f}, "
            f"Flow_MAE={metrics['flow_mae']:.4f}, "
            f"Flow_RMSE={metrics['flow_rmse']:.4f}"
        )

    print_metrics("Train", train_metrics)
    print_metrics("Test ", test_metrics)

    with open(os.path.join(result_dir, "metrics.txt"), "w", encoding="utf-8") as f:
        for name, metrics in [("Train", train_metrics), ("Test", test_metrics)]:
            f.write(
                f"{name}: Loss={metrics['loss']:.6f}, "
                f"Flow_MAE={metrics['flow_mae']:.4f}, "
                f"Flow_RMSE={metrics['flow_rmse']:.4f}\n"
            )

    # --- 生成训练集案例图 ---
    y_true_train = train_metrics["y_true_inv"]
    y_pred_train = train_metrics["y_pred_inv"]
    
    plot_prediction_cases(
        y_true_inv=y_true_train,
        y_pred_inv=y_pred_train,
        save_path=os.path.join(result_dir, "train_cases.png"),
        num_cases=5,
        title_prefix="Train"
    )
    print(f"✅ 训练集案例图已保存: {os.path.join(result_dir, 'train_cases.png')}")

    # --- 生成测试集案例图 ---
    y_true_test = test_metrics["y_true_inv"]
    y_pred_test = test_metrics["y_pred_inv"]
    
    plot_prediction_cases(
        y_true_inv=y_true_test,
        y_pred_inv=y_pred_test,
        save_path=os.path.join(result_dir, "test_cases.png"),
        num_cases=5,
        title_prefix="Test"
    )
    print(f"✅ 测试集案例图已保存: {os.path.join(result_dir, 'test_cases.png')}")

    # 【新增】生成测试集误差分布图
    if len(y_true_test) > 0:
        plot_error_distribution(
            y_true_inv=y_true_test,
            y_pred_inv=y_pred_test,
            save_path=os.path.join(result_dir, "test_error_distribution.png"),
            title_prefix="Test"
        )

    # 生成每个时间步的MAE
    if len(y_true_test) > 0:
        mae_per_step = np.mean(np.abs(y_true_test - y_pred_test), axis=0)
        # mae_per_step shape: [T, 1]
        step_mae_df = pd.DataFrame({
            "step": np.arange(len(mae_per_step)),
            "flow_mae": mae_per_step[:, 0],
        })
        step_mae_df.to_csv(os.path.join(result_dir, "test_step_mae.csv"), index=False)

    # 生成损失曲线图
    plt.figure(figsize=(10, 5))
    plt.plot(history_df["epoch"], history_df["train_loss"], label="Train Loss")
    plt.plot(history_df["epoch"], history_df["test_loss"], label="Test Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Seq2Seq Training Curve (Flow Only)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(result_dir, "loss_curve.png"), dpi=200, bbox_inches="tight")
    plt.close()

    print(f"\n✅ 全部结果已保存到: {result_dir}")


if __name__ == "__main__":
    main()