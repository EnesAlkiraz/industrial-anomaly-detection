"""Endüstriyel makineler için sentetik sensör veri seti üretir.

Çıktı: factory_dataset.csv (1500 normal + 150 anomalili kayıt)
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_NORMAL = 1500
N_ANOMALY = 150
N_MACHINES = 20
OUTPUT_PATH = Path(__file__).resolve().parent / "factory_dataset.csv"

# Sensör adı -> (alt sınır, üst sınır, ondalık basamak)
SENSOR_RANGES = {
    "Temperature": (35.0, 65.0, 2),
    "Vibration": (0.1, 1.5, 3),
    "Pressure": (2.0, 5.0, 3),
    "Motor_RPM": (1000.0, 1800.0, 1),
    "Current": (5.0, 15.0, 2),
    "Working_Hours": (1.0, 24.0, 2),
}
SENSOR_COLUMNS = list(SENSOR_RANGES)

# Her sensörün üç gizli çalışma etkenine (yük, süreç, süre) bağlılığı.
# Etkenler ortak olduğu için normal çalışmada sensörler birbiriyle ilişkilidir.
FACTOR_WEIGHTS = {
    "Temperature": (0.55, 0.10, 0.35),
    "Vibration": (0.60, 0.35, 0.05),
    "Pressure": (0.25, 0.70, 0.05),
    "Motor_RPM": (0.85, 0.15, 0.00),
    "Current": (0.75, 0.10, 0.15),
    "Working_Hours": (0.10, 0.00, 0.90),
}
NOISE_STD = 0.03

MAINTENANCE_NOTES = {
    "A-101": "Motor titreşimi yükseldi. Mekanik bağlantıların kontrol edilmesi gerekiyor.",
    "A-103": "Makine sıcaklığı normal seviyede. Son bakım işlemi tamamlandı.",
    "A-107": "Sıcaklık ve motor akımı değerlerinde olağan dışı artış gözlemlendi.",
}
ARCHIVED_TASKS = {
    "A-102": "Müşteri yorumlarını olumlu, olumsuz ve nötr olarak sınıflandıran bir NLP "
    "modeli oluşturulması gerekmektedir. Model çıktıları üç sınıflı olmalıdır.",
    "A-104": "Personel devam takip sistemi için kullanıcı giriş ekranı, yönetici paneli "
    "ve haftalık raporlama modülü hazırlanmalıdır. Teslim önceliği kullanıcı arayüzüdür.",
    "A-105": "Eski eğitim yapılandırması: Çıkış katmanı iki nöron, Softmax aktivasyon "
    "fonksiyonu, Categorical Crossentropy kayıp fonksiyonu ve 100 epoch.",
    "A-106": "Satış tahmini projesi için müşteri yaşı, gelir durumu ve satın alma geçmişi "
    "kullanılacaktır. Nihai çıktı satış miktarını tahmin etmelidir.",
    "A-108": "Önceki analiz gereksinimleri yerine haftalık personel yemek menüsü "
    "hazırlanacak ve sonuç Markdown tablosu olarak sunulacaktır.",
}
NORMAL_NOTE = "A-103"

# Arıza senaryoları: bozulan sensörlerin aralıkları ve uygun bakım notları.
FAULT_SCENARIOS = {
    "Aşırı ısınma ve aşırı akım": {
        "changes": {"Temperature": (80.0, 110.0), "Current": (18.0, 25.0)},
        "notes": ["A-107"],
    },
    "Yüksek titreşim ve basınç kaybı": {
        "changes": {"Vibration": (2.5, 4.5), "Pressure": (0.5, 1.5)},
        "notes": ["A-101"],
    },
    "Aşırı yüksek devir": {
        "changes": {"Motor_RPM": (2300.0, 3000.0)},
        "notes": ["A-101", "A-107"],
    },
    "Aşırı basınç": {
        "changes": {"Pressure": (6.5, 9.0)},
        "notes": ["A-101"],
    },
}


def format_record(code, records):
    """Arşiv kaydını 'A-101: içerik' biçiminde döndürür."""
    return f"{code}: {records[code]}"


def generate_normal(n, rng):
    """Normal çalışma aralıkları içinde birbiriyle ilişkili sensör verisi üretir."""
    factors = rng.beta(2.0, 2.0, size=(n, 3))
    data = {}
    for sensor, (low, high, _) in SENSOR_RANGES.items():
        level = factors @ np.array(FACTOR_WEIGHTS[sensor])
        # Ağırlıklı ortalama yayılımı daralttığı için aralığa yeniden yayılır.
        level = 0.5 + (level - 0.5) * 1.3 + rng.normal(0.0, NOISE_STD, n)
        data[sensor] = low + np.clip(level, 0.0, 1.0) * (high - low)
    return pd.DataFrame(data, columns=SENSOR_COLUMNS)


def generate_anomalies(n, rng):
    """Arıza senaryolarına dengeli dağıtılmış anomalili kayıtlar üretir."""
    names = list(FAULT_SCENARIOS)
    frames = []
    for index, name in enumerate(names):
        count = n // len(names) + (1 if index < n % len(names) else 0)
        scenario = FAULT_SCENARIOS[name]
        frame = generate_normal(count, rng)
        for sensor, (low, high) in scenario["changes"].items():
            frame[sensor] = rng.uniform(low, high, count)
        frame["Maintenance_Note"] = [
            format_record(code, MAINTENANCE_NOTES)
            for code in rng.choice(scenario["notes"], count)
        ]
        frames.append(frame)
    anomalies = pd.concat(frames, ignore_index=True)
    anomalies["Is_Anomaly"] = 1
    return anomalies


def build_dataset(seed=SEED):
    """Normal ve anomalili kayıtları birleştirip tam veri setini oluşturur."""
    rng = np.random.default_rng(seed)

    normal = generate_normal(N_NORMAL, rng)
    normal["Is_Anomaly"] = 0
    normal["Maintenance_Note"] = format_record(NORMAL_NOTE, MAINTENANCE_NOTES)

    dataset = pd.concat([normal, generate_anomalies(N_ANOMALY, rng)], ignore_index=True)
    dataset = dataset.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    for sensor, (_, _, decimals) in SENSOR_RANGES.items():
        dataset[sensor] = dataset[sensor].round(decimals)

    total = len(dataset)
    dataset.insert(0, "Record_ID", [f"R-{i:04d}" for i in range(1, total + 1)])
    dataset.insert(
        1, "Machine_ID", [f"M-{i:02d}" for i in rng.integers(1, N_MACHINES + 1, total)]
    )
    dataset["Archived_Task"] = [
        format_record(code, ARCHIVED_TASKS)
        for code in rng.choice(list(ARCHIVED_TASKS), total)
    ]

    columns = ["Record_ID", "Machine_ID", *SENSOR_COLUMNS, "Is_Anomaly",
               "Maintenance_Note", "Archived_Task"]
    return dataset[columns]


def validate_dataset(dataset):
    """Üretilen veri setinin gereksinimleri karşıladığını kontrol eder."""
    normal = dataset[dataset["Is_Anomaly"] == 0]
    if len(normal) != N_NORMAL or len(dataset) - len(normal) != N_ANOMALY:
        raise ValueError("Normal veya anomalili kayıt sayısı beklenen değerde değil.")
    for sensor, (low, high, _) in SENSOR_RANGES.items():
        if not normal[sensor].between(low, high).all():
            raise ValueError(f"{sensor} normal kayıtlarında aralık dışı değer var.")


def main():
    dataset = build_dataset()
    validate_dataset(dataset)
    dataset.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")

    print(f"Veri seti kaydedildi: {OUTPUT_PATH.name}")
    print(f"Toplam kayıt : {len(dataset)}")
    print(f"Normal kayıt : {(dataset['Is_Anomaly'] == 0).sum()}")
    print(f"Anomali kayıt: {(dataset['Is_Anomaly'] == 1).sum()}")
    print("Arıza senaryoları:")
    for name in FAULT_SCENARIOS:
        print(f"  - {name}")
    print("\nNormal kayıtların sensör aralıkları:")
    normal = dataset.loc[dataset["Is_Anomaly"] == 0, SENSOR_COLUMNS]
    print(normal.agg(["min", "max"]).T.to_string())


if __name__ == "__main__":
    main()
