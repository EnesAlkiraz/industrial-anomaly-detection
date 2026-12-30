"""Autoencoder tabanlı anomali tespit modellerini eğitir ve karşılaştırır.

Aynı mimari ve aynı başlangıç ağırlıklarıyla üç model (MSE, MAE, Huber)
eğitilir. Doğrulama kümesindeki ortak yeniden oluşturma hatası en düşük
olan model, ölçekleyici ve eşik değeriyle birlikte kaydedilir.
"""

import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")  # Tekrarlanabilir sonuçlar için

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "factory_dataset.csv"
RESULTS_PATH = BASE_DIR / "results.csv"
HISTORY_PATH = BASE_DIR / "training_history.csv"
PLOTS_DIR = BASE_DIR / "plots"
MODEL_PATH = BASE_DIR / "anomaly_model.keras"
SCALER_PATH = BASE_DIR / "scaler.joblib"
CONFIG_PATH = BASE_DIR / "config.json"

FEATURES = ["Temperature", "Vibration", "Pressure", "Motor_RPM", "Current", "Working_Hours"]
LABEL = "Is_Anomaly"
EXCLUDED_COLUMNS = ["Record_ID", "Machine_ID", "Is_Anomaly", "Maintenance_Note", "Archived_Task"]

SEED = 42
VAL_RATIO = 0.10
TEST_RATIO = 0.20
LEARNING_RATE = 0.001
EPOCHS = 20
BATCH_SIZE = 32
HUBER_DELTA = 1.0
THRESHOLD_PERCENTILE = 95
REFERENCE_SAMPLES = 10

# (katman adı, nöron sayısı, aktivasyon)
ARCHITECTURE = [
    ("encoder_1", 64, "relu"),
    ("encoder_2", 32, "relu"),
    ("encoder_3", 16, "relu"),
    ("Bottleneck", 3, "relu"),
    ("decoder_1", 16, "relu"),
    ("decoder_2", 32, "relu"),
    ("decoder_3", 64, "relu"),
    ("output", len(FEATURES), "linear"),
]

EXPERIMENTS = {
    "Model A": ("MSE", keras.losses.MeanSquaredError),
    "Model B": ("MAE", keras.losses.MeanAbsoluteError),
    "Model C": ("Huber", lambda: keras.losses.Huber(delta=HUBER_DELTA)),
}


# --------------------------------------------------------------------------
# Veri hazırlama
# --------------------------------------------------------------------------
def load_dataset(path=DATASET_PATH):
    if not path.exists():
        raise FileNotFoundError(
            f"{path.name} bulunamadı. Önce 'python generate_dataset.py' çalıştırın."
        )
    dataset = pd.read_csv(path)
    missing = [col for col in [*FEATURES, LABEL] if col not in dataset.columns]
    if missing:
        raise ValueError(f"Veri setinde eksik sütunlar var: {', '.join(missing)}")
    return dataset


def split_dataset(dataset):
    """Normal kayıtları %70/%10/%20 böler, anomalileri yalnızca teste ekler."""
    normal = dataset.loc[dataset[LABEL] == 0, FEATURES].to_numpy(dtype=np.float64)
    anomalies = dataset.loc[dataset[LABEL] == 1, FEATURES].to_numpy(dtype=np.float64)

    n_val = round(len(normal) * VAL_RATIO)
    n_test = round(len(normal) * TEST_RATIO)

    x_train_val, x_test_normal = train_test_split(normal, test_size=n_test, random_state=SEED)
    x_train, x_val = train_test_split(x_train_val, test_size=n_val, random_state=SEED)

    x_test = np.vstack([x_test_normal, anomalies])
    y_test = np.concatenate([np.zeros(len(x_test_normal), int), np.ones(len(anomalies), int)])
    return x_train, x_val, x_test, y_test


def scale_data(x_train, x_val, x_test):
    """Ölçekleyiciyi yalnızca eğitim verisine uydurur."""
    scaler = StandardScaler().fit(x_train)
    scaled = [scaler.transform(part).astype(np.float32) for part in (x_train, x_val, x_test)]
    return scaler, *scaled


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
def build_autoencoder():
    inputs = keras.Input(shape=(len(FEATURES),), name="input")
    x = inputs
    for name, units, activation in ARCHITECTURE:
        x = keras.layers.Dense(units, activation=activation, name=name)(x)
    return keras.Model(inputs, x, name="autoencoder")


def calculate_parameters():
    """Her Dense katmanı için (girdi x nöron) ağırlık + nöron kadar bias."""
    rows = []
    n_inputs = len(FEATURES)
    for name, units, _ in ARCHITECTURE:
        rows.append((name, n_inputs, units, n_inputs * units + units))
        n_inputs = units
    return rows, sum(row[-1] for row in rows)


def verify_parameters(model):
    rows, manual_total = calculate_parameters()
    print("\nMatematiksel parametre hesabı (girdi x nöron + bias):")
    for name, n_inputs, units, params in rows:
        print(f"  {name:<11}: {n_inputs:>2} x {units:>2} + {units:>2} = {params}")
    print(f"  Toplam     : {manual_total}\n")

    model.summary(print_fn=lambda line, **_: print(line))

    keras_total = model.count_params()
    if manual_total != keras_total:
        raise AssertionError(f"Parametre sayısı uyuşmuyor: {manual_total} != {keras_total}")
    print(f"Doğrulandı: hesaplanan = model.summary() = {keras_total} parametre")
    return manual_total


def reconstruct(model, x):
    """predict.py ile aynı çıkarım yolu kullanılır."""
    return np.asarray(model(np.asarray(x, dtype=np.float32), training=False))


def reconstruction_error(x, x_hat):
    """Tüm modeller için ortak hata ölçütü: örnek başına MSE."""
    return np.mean(np.square(x - x_hat), axis=1)


def train_model(name, loss_fn, initial_weights, x_train, x_val):
    keras.utils.set_random_seed(SEED)  # Her modelde aynı karıştırma sırası
    model = build_autoencoder()
    model.set_weights(initial_weights)
    if not all(np.array_equal(a, b) for a, b in zip(model.get_weights(), initial_weights)):
        raise AssertionError(f"{name}: başlangıç ağırlıkları farklı.")

    model.compile(optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE), loss=loss_fn)

    start = time.perf_counter()
    history = model.fit(
        x_train,
        x_train,
        validation_data=(x_val, x_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=True,
        verbose=0,
    ).history
    elapsed = time.perf_counter() - start

    print(
        f"{name}: train_loss={history['loss'][-1]:.4f}  "
        f"val_loss={history['val_loss'][-1]:.4f}  süre={elapsed:.2f} sn"
    )
    return model, history, elapsed


# --------------------------------------------------------------------------
# Değerlendirme
# --------------------------------------------------------------------------
def find_threshold(model, x_val):
    """Eşik yalnızca doğrulama kümesinden belirlenir."""
    val_errors = reconstruction_error(x_val, reconstruct(model, x_val))
    return float(np.percentile(val_errors, THRESHOLD_PERCENTILE)), float(val_errors.mean())


def evaluate_model(model, threshold, x_test, y_test):
    x_hat = reconstruct(model, x_test)
    errors = reconstruction_error(x_test, x_hat)
    y_pred = (errors > threshold).astype(int)
    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1_Score": f1_score(y_test, y_pred, zero_division=0),
        "MSE": float(np.mean(np.square(x_test - x_hat))),
        "MAE": float(np.mean(np.abs(x_test - x_hat))),
    }
    return metrics, errors, y_pred


def run_experiments(x_train, x_val, x_test, y_test):
    keras.utils.set_random_seed(SEED)
    initial_weights = build_autoencoder().get_weights()

    runs = []
    for name, (loss_name, make_loss) in EXPERIMENTS.items():
        model, history, elapsed = train_model(name, make_loss(), initial_weights, x_train, x_val)
        threshold, val_error = find_threshold(model, x_val)
        metrics, errors, y_pred = evaluate_model(model, threshold, x_test, y_test)
        runs.append({
            "name": name,
            "loss_name": loss_name,
            "model": model,
            "history": history,
            "threshold": threshold,
            "val_error": val_error,
            "errors": errors,
            "y_pred": y_pred,
            "row": {
                "Model": name,
                "Loss": loss_name,
                **metrics,
                "Training_Time_s": elapsed,
                "Threshold": threshold,
                "Train_Loss": history["loss"][-1],
                "Val_Loss": history["val_loss"][-1],
                "Val_Reconstruction_MSE": val_error,
            },
        })
    return runs


def select_best(runs):
    """Seçim yalnızca doğrulama kümesindeki ortalama ortak hataya göre yapılır."""
    return min(runs, key=lambda run: run["val_error"])


# --------------------------------------------------------------------------
# Grafikler
# --------------------------------------------------------------------------
def save_figure(fig, filename):
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / filename, dpi=120)
    plt.close(fig)


def plot_losses(runs):
    fig, axes = plt.subplots(1, len(runs), figsize=(15, 4.5))
    epochs = range(1, EPOCHS + 1)
    for ax, run in zip(axes, runs):
        ax.plot(epochs, run["history"]["loss"], marker="o", ms=3, label="Eğitim kaybı")
        ax.plot(epochs, run["history"]["val_loss"], marker="s", ms=3, label="Doğrulama kaybı")
        ax.set_title(f"{run['name']} ({run['loss_name']})")
        ax.set_xlabel("Epoch")
        ax.set_xticks([1, *range(5, EPOCHS + 1, 5)])
        ax.set_ylabel(f"{run['loss_name']} kaybı")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("Eğitim ve Doğrulama Kayıpları")
    save_figure(fig, "loss_curves.png")


def plot_confusion_matrices(runs, y_test):
    fig, axes = plt.subplots(1, len(runs), figsize=(15, 4.5))
    for ax, run in zip(axes, runs):
        matrix = confusion_matrix(y_test, run["y_pred"], labels=[0, 1])
        ConfusionMatrixDisplay(matrix, display_labels=["Normal", "Anomali"]).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format="d"
        )
        ax.set_title(f"{run['name']} ({run['loss_name']})")
        ax.set_xlabel("Tahmin")
        ax.set_ylabel("Gerçek")
    fig.suptitle("Confusion Matrix (Test Kümesi)")
    save_figure(fig, "confusion_matrices.png")


def plot_error_distributions(runs, y_test):
    fig, axes = plt.subplots(1, len(runs), figsize=(15, 4.5))
    for ax, run in zip(axes, runs):
        errors = np.maximum(run["errors"], 1e-6)
        bins = np.logspace(np.log10(errors.min()), np.log10(errors.max()), 40)
        ax.hist(errors[y_test == 0], bins=bins, alpha=0.7, color="tab:blue", label="Normal")
        ax.hist(errors[y_test == 1], bins=bins, alpha=0.7, color="tab:red", label="Anomali")
        ax.axvline(run["threshold"], color="black", ls="--", label=f"Eşik = {run['threshold']:.3f}")
        ax.set_xscale("log")
        ax.set_title(f"{run['name']} ({run['loss_name']})")
        ax.set_xlabel("Yeniden oluşturma hatası (MSE, log ölçek)")
        ax.set_ylabel("Kayıt sayısı")
        ax.legend()
    fig.suptitle("Yeniden Oluşturma Hatası Dağılımı (Test Kümesi)")
    save_figure(fig, "reconstruction_error_distribution.png")


# --------------------------------------------------------------------------
# Kaydetme ve doğrulama
# --------------------------------------------------------------------------
def save_reports(runs):
    results = pd.DataFrame([run["row"] for run in runs])
    results.round(6).to_csv(RESULTS_PATH, index=False)

    history = pd.concat(
        pd.DataFrame({
            "Model": run["name"],
            "Loss": run["loss_name"],
            "Epoch": range(1, EPOCHS + 1),
            "Train_Loss": run["history"]["loss"],
            "Val_Loss": run["history"]["val_loss"],
        })
        for run in runs
    )
    history.round(6).to_csv(HISTORY_PATH, index=False)
    return results


def save_artifacts(best, scaler, reference_raw, n_train, total_params):
    """En iyi modeli kaydeder ve yeniden yükleme sonrası çıktıları karşılaştırır."""
    model = best["model"]
    reference_scaled = scaler.transform(reference_raw).astype(np.float32)
    before = reconstruct(model, reference_scaled)
    errors_before = reconstruction_error(reference_scaled, before)

    model.save(MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)

    iterations_per_epoch = math.ceil(n_train / BATCH_SIZE)
    config = {
        "selected_model": best["name"],
        "loss_function": best["loss_name"],
        "huber_delta": HUBER_DELTA,
        "selection_criterion": "Doğrulama kümesinde en düşük ortalama yeniden oluşturma hatası (MSE)",
        "val_reconstruction_mse": best["val_error"],
        "threshold": best["threshold"],
        "threshold_percentile": THRESHOLD_PERCENTILE,
        "error_metric": "mse",
        "features": FEATURES,
        "total_parameters": total_params,
        "hyperparameters": {
            "optimizer": "Adam",
            "learning_rate": LEARNING_RATE,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "seed": SEED,
        },
        "iterations": {
            "per_epoch": iterations_per_epoch,
            "per_model": iterations_per_epoch * EPOCHS,
            "total": iterations_per_epoch * EPOCHS * len(EXPERIMENTS),
        },
        "reload_check": {
            "inputs": reference_raw.tolist(),
            "outputs_before_save": before.astype(np.float64).tolist(),
            "errors_before_save": errors_before.astype(np.float64).tolist(),
        },
    }
    CONFIG_PATH.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    reloaded_model = keras.models.load_model(MODEL_PATH, compile=False)
    reloaded_scaler = joblib.load(SCALER_PATH)
    reloaded_threshold = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))["threshold"]

    reloaded_scaled = reloaded_scaler.transform(reference_raw).astype(np.float32)
    after = reconstruct(reloaded_model, reloaded_scaled)
    errors_after = reconstruction_error(reloaded_scaled, after)

    same_outputs = np.array_equal(before, after)
    same_labels = np.array_equal(errors_before > best["threshold"], errors_after > reloaded_threshold)
    if not (same_outputs and same_labels):
        raise AssertionError("Kaydetme öncesi ve yeniden yükleme sonrası tahminler eşleşmiyor.")
    print("Doğrulandı: kaydetme öncesi ve yeniden yükleme sonrası tahminler birebir aynı.")


def main():
    keras.utils.set_random_seed(SEED)

    dataset = load_dataset()
    print(f"Kullanılan özellikler : {', '.join(FEATURES)}")
    print(f"Hariç tutulan sütunlar: {', '.join(EXCLUDED_COLUMNS)}")

    x_train_raw, x_val_raw, x_test_raw, y_test = split_dataset(dataset)
    scaler, x_train, x_val, x_test = scale_data(x_train_raw, x_val_raw, x_test_raw)

    print(f"\nEğitim kümesi   : {len(x_train)} normal")
    print(f"Doğrulama kümesi: {len(x_val)} normal")
    print(f"Test kümesi     : {(y_test == 0).sum()} normal + {(y_test == 1).sum()} anomali")
    print(f"Eğitim girdisi (X_train) boyutu: {x_train.shape}")
    print(f"Eğitim hedefi  (X_train) boyutu: {x_train.shape}")

    total_params = verify_parameters(build_autoencoder())

    iterations = math.ceil(len(x_train) / BATCH_SIZE) * EPOCHS
    print(
        f"\nİterasyon: model başına {iterations}, "
        f"{len(EXPERIMENTS)} model için toplam {iterations * len(EXPERIMENTS)}"
    )
    print(f"Huber Loss delta = {HUBER_DELTA}\n")

    runs = run_experiments(x_train, x_val, x_test, y_test)
    results = save_reports(runs)
    print("\nKarşılaştırma tablosu:")
    print(results.round(4).to_string(index=False))

    PLOTS_DIR.mkdir(exist_ok=True)
    plot_losses(runs)
    plot_confusion_matrices(runs, y_test)
    plot_error_distributions(runs, y_test)

    best = select_best(runs)
    print(
        f"\nSeçilen model: {best['name']} ({best['loss_name']}), "
        f"doğrulama MSE = {best['val_error']:.4f}, eşik = {best['threshold']:.4f}"
    )
    save_artifacts(best, scaler, x_val_raw[:REFERENCE_SAMPLES], len(x_train), total_params)
    print(
        f"Kaydedilen dosyalar: {MODEL_PATH.name}, {SCALER_PATH.name}, {CONFIG_PATH.name}, "
        f"{RESULTS_PATH.name}, {HISTORY_PATH.name}, {PLOTS_DIR.name}/"
    )


if __name__ == "__main__":
    main()
