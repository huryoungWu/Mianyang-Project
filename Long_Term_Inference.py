import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib

# ================= 配置区域 =================
RESULT_DIR = r"results_seq2seq_20260414_220515" 

INFERENCE_CONFIG = {
    "model_path": os.path.join(RESULT_DIR, "best_seq2seq_model.pth"),
    "scaler_feature_path": os.path.join(RESULT_DIR, "feature_scaler.pkl"),
    "scaler_target_path": os.path.join(RESULT_DIR, "target_scaler.pkl"),
    "resample_freq": "30min",
    "predict_days": 1,
    "hidden_dim": 64,
    "num_layers": 2,
    "dropout": 0.1,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}

# ================= 模型定义 =================
class Encoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0.0)

    def forward(self, x):
        _, (hidden, cell) = self.lstm(x)
        return hidden, cell


class Decoder(nn.Module):
    def __init__(self, output_dim, hidden_dim, num_layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(input_size=output_dim, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x, hidden, cell):
        out, (hidden, cell) = self.lstm(x, (hidden, cell))
        pred = self.fc(out)
        return pred, hidden, cell


class Seq2SeqModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, dropout, output_dim=1):
        super().__init__()
        self.encoder = Encoder(input_dim, hidden_dim, num_layers, dropout)
        self.decoder = Decoder(output_dim, hidden_dim, num_layers, dropout)
        self.output_dim = output_dim

    def forward(self, src, target_len):
        batch_size = src.size(0)
        hidden, cell = self.encoder(src)

        decoder_input = torch.zeros(batch_size, 1, self.output_dim, device=src.device)

        outputs = []
        for _ in range(target_len):
            out, hidden, cell = self.decoder(decoder_input, hidden, cell)
            outputs.append(out)
            decoder_input = out

        return torch.cat(outputs, dim=1)


# ================= 🎯 核心接口函数 =================
def long_term_predict(csv_path, pressure=0.4):
    device = torch.device(INFERENCE_CONFIG["device"])

    # 1️⃣ 加载 scaler
    feature_scaler = joblib.load(INFERENCE_CONFIG["scaler_feature_path"])
    target_scaler = joblib.load(INFERENCE_CONFIG["scaler_target_path"])

    # 2️⃣ 读取数据
    df_input = pd.read_csv(csv_path, index_col=0, parse_dates=True)
    input_dim = df_input.shape[1]

    # 3️⃣ 加载模型
    model = Seq2SeqModel(
        input_dim=input_dim,
        hidden_dim=INFERENCE_CONFIG["hidden_dim"],
        num_layers=INFERENCE_CONFIG["num_layers"],
        dropout=INFERENCE_CONFIG["dropout"],
        output_dim=1
    ).to(device)

    model.load_state_dict(torch.load(INFERENCE_CONFIG["model_path"], map_location=device))
    model.eval()

    # 4️⃣ 标准化
    X_input = feature_scaler.transform(df_input.values)
    X_tensor = torch.tensor(X_input, dtype=torch.float32).unsqueeze(0).to(device)

    # 5️⃣ 推理
    freq_minutes = int(INFERENCE_CONFIG["resample_freq"].replace("min", ""))
    points_per_day = (24 * 60) // freq_minutes
    horizon_steps = INFERENCE_CONFIG["predict_days"] * points_per_day

    with torch.no_grad():
        pred_norm = model(X_tensor, target_len=horizon_steps)

    # 6️⃣ 反归一化
    pred_np = pred_norm.cpu().numpy()
    pred_real = target_scaler.inverse_transform(pred_np.reshape(-1, 1)).reshape(-1)

    # 7️⃣ 🎯 转换成 targets 格式
    targets = [(pressure, float(v)) for v in pred_real]

    return targets


# ================= 主程序 =================
if __name__ == "__main__":
    csv_path = os.path.join(RESULT_DIR, "inference_input_best_case.csv")

    targets = long_term_predict(csv_path, pressure=0.4)

    print("\n🎯 预测 targets:")
    print(targets)