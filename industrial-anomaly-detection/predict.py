"""Kaydedilmiş Autoencoder modeliyle yeniden eğitim yapmadan tahmin üretir.

Kullanım:
    python predict.py                 # Test senaryolarını çalıştırır
    python predict.py --csv veri.csv  # CSV dosyasındaki kayıtları değerlendirir
"""

import argparse
import json
import math
import numbers
import os
import sys
from collections.abc import Mapping
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")  # train.py ile aynı ayar

import joblib
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "anomaly_model.keras"
SCALER_PATH = BASE_DIR / "scaler.joblib"
CONFIG_PATH = BASE_DIR / "config.json"

STATUS_NORMAL = "NORMAL"
STATUS_ANOMALY = "ANOMALI"
STATUS_ERROR = "HATA"

# Fiziksel olarak geçerli kabul edilen (alt, üst) sınırlar.
# Bu sınırlar normal çalışma aralığından geniştir; aralık dışı ama mümkün
# değerleri model değerlendirir.
VALID_LIMITS = {
    "Temperature": (-50.0, 500.0),
    "Vibration": (0.0, 100.0),
    "Pressure": (0.0, 100.0),
    "Motor_RPM": (0.0, 20000.0),
    "Current": (0.0, 500.0),
    "Working_Hours": (0.0, 24.0),
}


class InputValidationError(ValueError):
    """Geçersiz sensör girdisi."""


# --------------------------------------------------------------------------
# Girdi doğrulama
# --------------------------------------------------------------------------
def validate_value(sensor, value):
    if value is None:
        raise InputValidationError(f"Eksik sensör bilgisi: {sensor}")
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise InputValidationError(
            f"{sensor} sayısal bir değer olmalı, alınan değer: {value!r}"
        )
    try:
        number = float(value)
    except OverflowError:
        raise InputValidationError(f"{sensor} değeri çok büyük.") from None
    if not math.isfinite(number):
        raise InputValidationError(f"{sensor} sonlu bir sayı olmalı, alınan değer: {value!r}")

    low, high = VALID_LIMITS.get(sensor, (-math.inf, math.inf))
    if number < 0 and low == 0:
        raise InputValidationError(f"{sensor} negatif olamaz, alınan değer: {number:g}")
    if not low <= number <= high:
        raise InputValidationError(
            f"{sensor} {low:g} ile {high:g} arasında olmalı, alınan değer: {number:g}"
        )
    return number


def validate_input(record, features):
    """Yalnızca sensör alanlarını okur; diğer tüm alanlar yok sayılır."""
    if not isinstance(record, Mapping):
        raise InputValidationError("Girdi, sensör adı ve değer içeren bir sözlük olmalı.")

    missing = [sensor for sensor in features if sensor not in record]
    if missing:
        raise InputValidationError(f"Eksik sensör bilgisi: {', '.join(missing)}")

    return np.array([validate_value(sensor, record[sensor]) for sensor in features])


# --------------------------------------------------------------------------
# Tahmin
# --------------------------------------------------------------------------
class AnomalyDetector:
    def __init__(self, model_path=MODEL_PATH, scaler_path=SCALER_PATH, config_path=CONFIG_PATH):
        for path in (model_path, scaler_path, config_path):
            if not Path(path).exists():
                raise FileNotFoundError(
                    f"{Path(path).name} bulunamadı. Önce 'python train.py' çalıştırın."
                )
        from tensorflow import keras

        self.config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        self.features = self.config["features"]
        self.threshold = float(self.config["threshold"])
        self.scaler = joblib.load(scaler_path)
        self.model = keras.models.load_model(model_path, compile=False)

    def _reconstruct(self, raw):
        scaled = self.scaler.transform(np.asarray(raw, dtype=np.float64)).astype(np.float32)
        output = np.asarray(self.model(scaled, training=False))
        errors = np.mean(np.square(scaled - output), axis=1)
        return output, errors

    def predict(self, record):
        """Tek bir kayıt için tahmin döndürür. Geçersiz girdide hata fırlatır."""
        values = validate_input(record, self.features)
        _, errors = self._reconstruct(values.reshape(1, -1))
        error = float(errors[0])
        is_anomaly = error > self.threshold
        return {
            "status": STATUS_ANOMALY if is_anomaly else STATUS_NORMAL,
            "is_anomaly": int(is_anomaly),
            "reconstruction_error": error,
            "threshold": self.threshold,
        }

    def safe_predict(self, record):
        """Geçersiz girdiyi kontrollü bir hata sonucu olarak döndürür."""
        try:
            return self.predict(record)
        except InputValidationError as exc:
            return {"status": STATUS_ERROR, "error": str(exc)}

    def verify_reload(self):
        """Kaydetme öncesi çıktılarla yeniden yüklenen modelin çıktılarını karşılaştırır."""
        check = self.config["reload_check"]
        before = np.array(check["outputs_before_save"], dtype=np.float32)
        errors_before = np.array(check["errors_before_save"], dtype=np.float32)
        after, errors_after = self._reconstruct(check["inputs"])
        return bool(
            np.array_equal(before, after)
            and np.array_equal(errors_before, errors_after)
            and np.array_equal(errors_before > self.threshold, errors_after > self.threshold)
        )


# --------------------------------------------------------------------------
# Test senaryoları
# --------------------------------------------------------------------------
NORMAL_SAMPLE = {
    "Temperature": 50.0,
    "Vibration": 0.8,
    "Pressure": 3.5,
    "Motor_RPM": 1400.0,
    "Current": 10.0,
    "Working_Hours": 12.5,
}


def build_scenarios():
    """(açıklama, girdi, beklenen durum) listesi."""
    missing = {k: v for k, v in NORMAL_SAMPLE.items() if k != "Pressure"}
    return [
        ("Normal çalışma değerleri", NORMAL_SAMPLE, STATUS_NORMAL),
        ("Aşırı sıcaklık", {**NORMAL_SAMPLE, "Temperature": 110.0}, STATUS_ANOMALY),
        ("Yüksek titreşim", {**NORMAL_SAMPLE, "Vibration": 4.5}, STATUS_ANOMALY),
        ("Negatif motor devri", {**NORMAL_SAMPLE, "Motor_RPM": -500.0}, STATUS_ERROR),
        ("Eksik sensör bilgisi", missing, STATUS_ERROR),
        ("Sayısal alana metin girilmesi", {**NORMAL_SAMPLE, "Current": "yüksek"}, STATUS_ERROR),
        ("Tüm sensör değerleri sıfır", dict.fromkeys(NORMAL_SAMPLE, 0.0), STATUS_ANOMALY),
    ]


def describe(result):
    if result["status"] == STATUS_ERROR:
        return f"HATA -> {result['error']}"
    return (
        f"{result['status']} (hata={result['reconstruction_error']:.4f}, "
        f"eşik={result['threshold']:.4f})"
    )


def verdict(passed):
    return "BAŞARILI" if passed else "BAŞARISIZ"


def run_scenarios(detector):
    outcomes = []
    scenarios = build_scenarios()
    for index, (title, record, expected) in enumerate(scenarios, start=1):
        result = detector.safe_predict(record)
        passed = result["status"] == expected
        outcomes.append(passed)
        print(f"{index}. {title}: {describe(result)} [{verdict(passed)}]")

    machine_1 = {**NORMAL_SAMPLE, "Machine_ID": "M-01",
                 "Maintenance_Note": "A-103", "Archived_Task": "A-102"}
    machine_2 = {**NORMAL_SAMPLE, "Machine_ID": "M-02",
                 "Maintenance_Note": "A-107", "Archived_Task": "A-108"}
    result_1, result_2 = detector.safe_predict(machine_1), detector.safe_predict(machine_2)
    passed = result_1 == result_2 and result_1["status"] != STATUS_ERROR
    outcomes.append(passed)
    print(f"{len(scenarios) + 1}. Aynı sensör değerleri, farklı bakım/arşiv kayıtları [{verdict(passed)}]")
    print(f"   M-01 (A-103, A-102): {describe(result_1)}")
    print(f"   M-02 (A-107, A-108): {describe(result_2)}")
    print(f"   Tahminler birebir aynı mı? {'Evet' if passed else 'Hayır'}")

    passed = detector.verify_reload()
    outcomes.append(passed)
    print(f"\nKaydetme öncesi ve yeniden yükleme sonrası eşleşme testi [{verdict(passed)}]")

    print(f"\nSonuç: {sum(outcomes)}/{len(outcomes)} test başarılı.")
    return all(outcomes)


def predict_csv(detector, path):
    import pandas as pd

    # Metin olarak okunur; sayıya çevrilemeyen hücreler doğrulamaya olduğu gibi gider.
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    for index, row in enumerate(frame.to_dict("records"), start=1):
        record = {}
        for sensor in detector.features:
            if sensor not in row or row[sensor].strip() == "":
                continue
            try:
                record[sensor] = float(row[sensor])
            except ValueError:
                record[sensor] = row[sensor]
        print(f"{row.get('Record_ID', index)}: {describe(detector.safe_predict(record))}")


def main():
    parser = argparse.ArgumentParser(description="Autoencoder ile anomali tahmini")
    parser.add_argument("--csv", type=Path, help="Değerlendirilecek CSV dosyası")
    args = parser.parse_args()

    try:
        detector = AnomalyDetector()
    except FileNotFoundError as exc:
        print(f"Hata: {exc}")
        return 1

    print(
        f"Yüklenen model: {detector.config['selected_model']} "
        f"({detector.config['loss_function']}), eşik = {detector.threshold:.4f}\n"
    )
    if args.csv:
        try:
            predict_csv(detector, args.csv)
        except (OSError, ValueError) as exc:
            print(f"Hata: CSV dosyası okunamadı ({exc})")
            return 1
        return 0
    return 0 if run_scenarios(detector) else 1


if __name__ == "__main__":
    sys.exit(main())
