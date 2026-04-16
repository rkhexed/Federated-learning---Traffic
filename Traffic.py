import copy
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from datasets import load_dataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader as TorchLoader, TensorDataset

warnings.filterwarnings("ignore")
np.random.seed(42)
torch.manual_seed(42)

# CONSTANTS
SEQ_LEN = 12
N_CLIENTS = 3
FL_ROUNDS = 3
LOCAL_EPOCHS = 3
BATCH_SIZE = 32
LEARNING_RATE = 0.001
OUT_DIR = "."


class DataLoader:
    """Loads and splits the HuggingFace traffic dataset."""

    DATASET_NAME = "mugithi/down_sampled_file_traffic_dataset"
    SAMPLE_SIZE = 300_000
    TARGET = "vehicleCount"

    def load(self):
        print("Loading dataset")
        ds = load_dataset(self.DATASET_NAME)
        df = ds["train"].to_pandas()

        print(f"Shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        print(f"Missing values:\n{df.isnull().sum().to_string()}")
        print(f"Duplicates: {df.duplicated().sum()}\n")

        df = df.sample(n=min(self.SAMPLE_SIZE, len(df)), random_state=42)

        if "TIMESTAMP" in df.columns:
            df["TIMESTAMP"] = pd.to_datetime(df["TIMESTAMP"])
            df = df.sort_values("TIMESTAMP")

        split = int(len(df) * 0.8)
        train_df = df.iloc[:split].copy()
        test_df = df.iloc[split:].copy()

        print(f"Train: {train_df.shape} | Test: {test_df.shape}")
        return train_df, test_df


class Preprocessor:
    """Cleans data, extracts time features, and scales numeric columns."""

    TARGET = "vehicleCount"

    def __init__(self):
        # Fitted on train only — reusing same scale on test prevents data leakage
        self.scaler = MinMaxScaler()

    def clean(self, df):
        df = df.copy()
        missing = df.isnull().sum().sum()
        if missing > 0:
            df = df.ffill().bfill()
            print(f"  Filled {missing} missing values")
        before = len(df)
        df = df.drop_duplicates()
        if len(df) < before:
            print(f"  Removed {before - len(df)} duplicates")
        return df

    def feature_engineering(self, df):
        df = df.copy()

        if "TIMESTAMP" in df.columns:
            df["TIMESTAMP"] = pd.to_datetime(df["TIMESTAMP"])
            df = df.sort_values("TIMESTAMP")
            # Time of day and day of week strongly influence traffic volume
            df["hour"] = df["TIMESTAMP"].dt.hour
            df["day_of_week"] = df["TIMESTAMP"].dt.dayofweek
            df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
            df.drop(columns=["TIMESTAMP"], inplace=True)

        if "Day" in df.columns:
            day_map = {"Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3, "Friday": 4, "Saturday": 5, "Sunday": 6}
            df["Day"] = df["Day"].map(day_map).fillna(0).astype(int)

        return df.dropna().reset_index(drop=True)

    def fit_transform(self, df):
        df = df.copy()
        num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in [self.TARGET, "junction"]]
        df[num_cols] = self.scaler.fit_transform(df[num_cols])
        return df

    def transform(self, df, train_df):
        df = df.copy()
        df = df.reindex(columns=train_df.columns, fill_value=0)
        num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in [self.TARGET, "junction"]]
        df[num_cols] = self.scaler.transform(df[num_cols])
        return df


class EDA:
    """
    Produces two EDA plot files:
      eda_overview.png — distribution, top-15 boxplot, hourly avg, raw vs smoothed
      eda_temporal.png — hourly and day-of-week patterns
    """

    TARGET = "vehicleCount"

    def __init__(self, df_raw):
        self.df = df_raw.copy()

        if "TIMESTAMP" in self.df.columns:
            self.df["TIMESTAMP"] = pd.to_datetime(self.df["TIMESTAMP"])
            self.df["hour"] = self.df["TIMESTAMP"].dt.hour
            self.df["day_of_week"] = self.df["TIMESTAMP"].dt.dayofweek
            self.df["is_weekend"] = (self.df["day_of_week"] >= 5).astype(int)
        elif "Hour" in self.df.columns:
            self.df["hour"] = self.df["Hour"]
            if "Day" in self.df.columns:
                day_map = {"Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3, "Friday": 4, "Saturday": 5, "Sunday": 6}
                self.df["day_of_week"] = self.df["Day"].map(day_map).fillna(0).astype(int)
                self.df["is_weekend"] = (self.df["day_of_week"] >= 5).astype(int)

    def run(self, out_dir="."):
        self._print_statistics()
        self._plot_overview(out_dir)
        self._plot_temporal(out_dir)

    def _print_statistics(self):
        print(f"\nTarget: {self.TARGET}")
        print(self.df[self.TARGET].describe().round(2).to_string())

        if "junction" in self.df.columns:
            print("\nVehicle counts by junction (first 10):")
            print(self.df.groupby("junction")[self.TARGET].agg(["count", "mean", "std", "min", "max"]).round(2).head(10).to_string())

        skew = self.df[self.TARGET].skew()
        skew_label = "right-skewed" if skew > 1 else "approx. normal"
        print(f"\nSkewness: {skew:.3f} ({skew_label})\n")

    def _plot_overview(self, out_dir):
        fig, axes = plt.subplots(2, 2, figsize=(14, 9))
        fig.suptitle("EDA Overview", fontsize=13, fontweight="bold")

        # Distribution of vehicle counts
        axes[0, 0].hist(self.df[self.TARGET], bins=50, color="steelblue", edgecolor="white")
        axes[0, 0].set_title("Vehicle Count Distribution")
        axes[0, 0].set_xlabel("Vehicles")
        axes[0, 0].set_ylabel("Frequency")

        # Boxplot limited to top 15 junctions — all 449 is absolutely unreadable sob
        if "junction" in self.df.columns:
            top15 = (self.df.groupby("junction")[self.TARGET].mean().nlargest(15).index.tolist())
            df_top = self.df[self.df["junction"].isin(top15)].copy()
            ordered = (df_top.groupby("junction")[self.TARGET].mean().sort_values(ascending=False).index.tolist())
            df_top["junction"] = pd.Categorical(df_top["junction"], categories=ordered, ordered=True)
            df_top.sort_values("junction", inplace=True)
            df_top.boxplot(column=self.TARGET, by="junction", ax=axes[0, 1], showfliers=False)
            axes[0, 1].set_xlabel("Junction")
            axes[0, 1].set_ylabel("vehicleCount")
            axes[0, 1].tick_params(axis="x", rotation=45)
            plt.sca(axes[0, 1])
            plt.title("Top 15 Junctions by Mean Traffic")

        # Average vehicles per hour
        if "hour" in self.df.columns:
            hourly = self.df.groupby("hour")[self.TARGET].mean()
            axes[1, 0].plot(hourly.index, hourly.values, color="steelblue", lw=2, marker="o", ms=4)
            axes[1, 0].set_title("Avg Vehicles per 5-Min Interval by Hour")
            axes[1, 0].set_xlabel("Hour")
            axes[1, 0].set_ylabel("Avg Vehicles")

        # Raw vs rolling average for the busiest junction
        if "junction" in self.df.columns:
            busiest = self.df.groupby("junction")[self.TARGET].mean().idxmax()
            one = self.df[self.df["junction"] == busiest].head(500)
            axes[1, 1].plot(range(len(one)), one[self.TARGET], alpha=0.5, color="steelblue", lw=1, label="Raw")
            axes[1, 1].plot(range(len(one)), one[self.TARGET].rolling(12, min_periods=1).mean(), color="coral", lw=2, label="Rolling avg")
            axes[1, 1].set_title(f"Raw vs Smoothed — Junction {busiest}")
            axes[1, 1].set_xlabel("Timestep")
            axes[1, 1].legend(fontsize=8)

        plt.tight_layout()
        plt.savefig(f"{out_dir}/eda_overview.png", dpi=150, bbox_inches="tight")
        plt.close()

    def _plot_temporal(self, out_dir):
        if "hour" not in self.df.columns:
            return

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        fig.suptitle("Temporal Traffic Patterns", fontsize=13, fontweight="bold")

        hourly = self.df.groupby("hour")[self.TARGET].mean()
        axes[0].plot(hourly.index, hourly.values, color="steelblue", lw=2, marker="o", ms=4)
        axes[0].set_title("Avg Vehicles per 5-Min Interval by Hour")
        axes[0].set_xlabel("Hour")
        axes[0].set_ylabel("Avg Vehicles")
        axes[0].set_xticks(range(0, 24))
        axes[0].tick_params(axis="x", rotation=45)

        dow = self.df.groupby("day_of_week")[self.TARGET].mean()
        axes[1].bar(range(7), dow, color="teal")
        axes[1].set_xticks(range(7))
        axes[1].set_xticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
        axes[1].set_title("Avg Vehicles by Day of Week")
        axes[1].set_ylabel("Avg Vehicles")

        plt.tight_layout()
        plt.savefig(f"{out_dir}/eda_temporal.png", dpi=150, bbox_inches="tight")
        plt.close()



class LSTMModel(nn.Module):
    """
    Two-layer LSTM for traffic flow prediction.

    LSTM for sequential traffic data and to follow paper.
    """

    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        # Use only the final timestep's hidden state for prediction
        return self.fc(out[:, -1, :]).squeeze(-1)


def build_sequences(df, target, seq_len):
    """
    Build sliding-window input/output sequences for LSTM training.
    """
    feature_cols = [c for c in df.columns if c != target]
    X_all, y_all = [], []

    df = df.sort_index()
    vals = df[feature_cols].values.astype(np.float32)
    tvals = df[target].values.astype(np.float32)

    # Normalise target to [0,1] so the LSTM trains more stably
    t_min, t_max = tvals.min(), tvals.max()
    if t_max > t_min:
        tvals = (tvals - t_min) / (t_max - t_min)

    for i in range(seq_len, len(vals)):
        X_all.append(vals[i - seq_len: i])
        y_all.append(tvals[i])

    return np.array(X_all), np.array(y_all)


class FederatedClient:
    """
    One FL client representing a single road junction. Each client only its own junction's rows.
    """

    TARGET = "vehicleCount"

    def __init__(self, client_id, df_junction, device):
        self.client_id = client_id
        self.device    = device

        X, y = build_sequences(df_junction, self.TARGET, SEQ_LEN)

        if len(X) < 10:
            raise ValueError(f"Client {client_id} has insufficient data ({len(X)} sequences)")

        split = int(0.8 * len(X))
        self.n_features = X.shape[2]
        self.n_samples = split  # used by FedAvg to weight this client's contribution

        self.train_loader = TorchLoader(TensorDataset(torch.tensor(X[:split]), torch.tensor(y[:split])), batch_size=BATCH_SIZE, shuffle=True)

        self.test_loader = TorchLoader(TensorDataset(torch.tensor(X[split:]), torch.tensor(y[split:])), batch_size=BATCH_SIZE)

        self.model = LSTMModel(self.n_features).to(device)
        print(f"  Client {client_id}: {split} train / {len(X)-split} test sequences")

    def set_weights(self, state_dict):
        """Receive global weights from server at the start of each round."""
        self.model.load_state_dict(copy.deepcopy(state_dict))

    def get_weights(self):
        """Return local weights to server after training."""
        return copy.deepcopy(self.model.state_dict())

    def train(self):
        """Train locally on private data, no raw data leaves this client."""
        self.model.train()
        optimiser = torch.optim.Adam(self.model.parameters(), lr=LEARNING_RATE)
        loss_fn = nn.MSELoss()

        for _ in range(LOCAL_EPOCHS):
            for xb, yb in self.train_loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimiser.zero_grad()
                loss_fn(self.model(xb), yb).backward()
                optimiser.step()

    def evaluate(self):
        """Evaluate on local test set and return metrics."""
        self.model.eval()
        preds, trues = [], []

        with torch.no_grad():
            for xb, yb in self.test_loader:
                preds.extend(self.model(xb.to(self.device)).cpu().numpy())
                trues.extend(yb.numpy())

        preds, trues = np.array(preds), np.array(trues)
        return {
            "rmse": np.sqrt(mean_squared_error(trues, preds)),
            "mae": mean_absolute_error(trues, preds),
            "r2": r2_score(trues, preds),
            "preds": preds,
            "trues": trues,
        }


class FederatedServer:
    """
    Central server implementing FedAvg.

    Each round:
    - Broadcast global weights to all clients
    - Clients train locally
    - Server aggregates: w_global = sum(n_k / N * w_k)
    - Repeat
    """

    def __init__(self, n_features, device):
        self.global_model = LSTMModel(n_features).to(device)
        self.device = device

    def broadcast(self, clients):
        gw = self.global_model.state_dict()
        for c in clients:
            c.set_weights(gw)

    def aggregate(self, clients):
        """Weighted average of client models proportional to data size."""
        state_dicts = [c.get_weights() for c in clients]
        total_samples = sum(c.n_samples for c in clients)
        weights = [c.n_samples / total_samples for c in clients]

        new_state = {
            key: sum(w * sd[key].float() for w, sd in zip(weights, state_dicts))
            for key in state_dicts[0]
        }
        self.global_model.load_state_dict(new_state)

    def run(self, clients):
        history = []
        print(f"\nFederated Learning — {FL_ROUNDS} rounds, {LOCAL_EPOCHS} local epochs\n")

        for r in range(1, FL_ROUNDS + 1):
            self.broadcast(clients)
            for c in clients:
                c.train()
            self.aggregate(clients)

            results = [c.evaluate() for c in clients]
            avg_rmse = np.mean([m["rmse"] for m in results])
            avg_r2 = np.mean([m["r2"] for m in results])
            history.append({"round": r, "rmse": avg_rmse, "r2": avg_r2})

            print(f"Round {r}: " +
                  "  ".join([f"Client {c.client_id} RMSE={m['rmse']:.3f}"
                              for c, m in zip(clients, results)]) +
                  f"  | Avg R2={avg_r2:.3f}")

        return history


class ResultsPlotter:
    """Saves prediction plot and prints final summary."""

    def plot_predictions(self, clients, out_dir="."):
        n = len(clients)
        fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
        fig.suptitle("Predicted vs Actual — Final Round", fontsize=12, fontweight="bold")

        if n == 1:
            axes = [axes]

        for ax, client in zip(axes, clients):
            res = client.evaluate()
            k   = min(150, len(res["preds"]))
            ax.plot(res["trues"][:k], color="steelblue", lw=1.5, label="Actual")
            ax.plot(res["preds"][:k], color="coral", lw=1.5, linestyle="--", label="Predicted")
            ax.set_title(f"Client {client.client_id}")
            ax.set_xlabel("Timestep")
            ax.set_ylabel("Normalised Vehicle Count")
            ax.legend(fontsize=8)

        plt.tight_layout()
        plt.savefig(f"{out_dir}/fl_predictions.png", dpi=150, bbox_inches="tight")
        plt.close()

    def print_summary(self, clients, history):
        print(f"\n{'─'*45}")
        print(f"  Round-by-Round (Avg across clients)")
        print(f"  {'Round':<8} {'RMSE':>8} {'R2':>8}")
        for m in history:
            print(f"  {m['round']:<8} {m['rmse']:>8.4f} {m['r2']:>8.4f}")
        print(f"{'─'*45}")
        print(f"  Final Results (Round {history[-1]['round']})")
        print(f"  {'Client':<12} {'RMSE':>8} {'MAE':>8} {'R2':>8}")
        for client in clients:
            m = client.evaluate()
            print(f"  Client {client.client_id:<5} "
                  f"{m['rmse']:>8.4f} {m['mae']:>8.4f} {m['r2']:>8.4f}")
        print(f"{'─'*45}\n")


if __name__ == "__main__":

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {DEVICE}\n")

    # Load
    loader = DataLoader()
    train_df, test_df = loader.load()

    # EDA — run on raw data before any preprocessing
    EDA(train_df).run(out_dir=OUT_DIR)

    # Preprocess
    pre = Preprocessor()
    train_df = pre.clean(train_df)
    train_df = pre.feature_engineering(train_df)
    test_df = pre.clean(test_df)
    test_df = pre.feature_engineering(test_df)
    train_df = pre.fit_transform(train_df)
    test_df = pre.transform(test_df, train_df)

    # Build clients using the N_CLIENTS busiest junctions
    print(f"\nBuilding {N_CLIENTS} FL clients...")
    top_junctions = train_df.groupby("junction")["vehicleCount"].mean().nlargest(N_CLIENTS).index.tolist()

    clients = []
    for jid in top_junctions:
        data = train_df[train_df["junction"] == jid].drop(columns=["junction"])
        clients.append(FederatedClient(int(jid), data, DEVICE))

    # Federated Learning
    server = FederatedServer(clients[0].n_features, DEVICE)
    history = server.run(clients)

    # Results
    plotter = ResultsPlotter()
    plotter.plot_predictions(clients, out_dir=OUT_DIR)
    plotter.print_summary(clients, history)

    print("Done.")