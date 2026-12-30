# Autoencoder Tabanlı Endüstriyel Anomali Tespit Sistemi

Bu proje, endüstriyel makinelerin normal çalışma davranışını altı sensör özelliğinden bir Autoencoder ile öğrenir. Model, yeniden oluşturma hatası doğrulama kümesinden hesaplanan eşiği aşan kayıtları anomali olarak işaretler. Eğitim yalnızca normal kayıtlarda yapılır; 150 anomalili kayıt test aşamasına ayrılır.

- **Hazırlayan:** Enes Alkiraz
- **Öğrenci No:** 25019921033
- **Tarih:** 30.12.2026

## Proje Özeti

Sistem, 1.650 sentetik kayıttan oluşan `factory_dataset.csv` veri seti üzerinde çalışır. 1.500 normal kayıt ve 150 anomalili kayıt üretilir. Model girdisi yalnızca şu altı sensör sütunudur: Temperature, Vibration, Pressure, Motor_RPM, Current ve Working_Hours.

Aynı mimari ve aynı başlangıç ağırlıklarıyla üç Autoencoder eğitilir: Model A (MSE), Model B (MAE) ve Model C (Huber Loss, delta=1.0). Ortak hata ölçütü örnek başına MSE’dir. Her modelin eşiği, doğrulama kümesindeki MSE değerlerinin 95. yüzdeliğidir. Doğrulama kümesinde ortalama yeniden oluşturma hatası en düşük olan **Model A (MSE)** seçilmiş, `anomaly_model.keras`, `scaler.joblib` ve `config.json` olarak kaydedilmiştir. Seçilen modelin eşiği 0.033680’dır.

## Kurulum ve Çalıştırma

TensorFlow’un desteklediği bir Python sürümü gerekir (3.10 - 3.14). Bu çalışma Python 3.12 içeren `.venv` sanal ortamında yapılmıştır. Windows PowerShell’de betik çalıştırma kısıtı varsa ortamı etkinleştirmek yerine sanal ortamın Python yorumlayıcısı doğrudan kullanılabilir.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

.venv\Scripts\python.exe generate_dataset.py
.venv\Scripts\python.exe train.py
.venv\Scripts\python.exe predict.py
.venv\Scripts\python.exe predict.py --csv factory_dataset.csv
```

Linux veya macOS üzerinde:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

.venv/bin/python generate_dataset.py
.venv/bin/python train.py
.venv/bin/python predict.py
```

Komutların sırası şöyledir: `generate_dataset.py` veri setini üretir, `train.py` üç modeli eğitip en iyisini kaydeder, `predict.py` dokuz doğrulama senaryosunu çalıştırır. `--csv` seçeneği kayıtları eğitim yapmadan değerlendirir.

## Dosya Yapısı

```text
industrial-anomaly-detection/
├── generate_dataset.py
├── train.py
├── predict.py
├── requirements.txt
├── README.md
├── AI_LOG.md
├── factory_dataset.csv
├── anomaly_model.keras
├── scaler.joblib
├── config.json
├── results.csv
├── training_history.csv
└── plots/
    ├── loss_curves.png
    ├── confusion_matrices.png
    └── reconstruction_error_distribution.png
```

| Dosya | Açıklama |
| --- | --- |
| `generate_dataset.py` | 1.500 normal ve 150 anomalili sentetik kayıt üretir |
| `train.py` | Veriyi hazırlar, üç modeli eğitir, değerlendirir ve en iyisini kaydeder |
| `predict.py` | Kayıtlı modelle girdi doğrulama ve tahmin yapar |
| `requirements.txt` | TensorFlow, Scikit-Learn, NumPy, Pandas, Matplotlib ve Joblib bağımlılıkları |
| `factory_dataset.csv` | Üretilen veri seti |
| `anomaly_model.keras` | Seçilen Model A |
| `scaler.joblib` | Yalnızca eğitim verisine uydurulan StandardScaler |
| `config.json` | Eşik değeri, seçilen model, hiperparametreler ve yeniden yükleme kontrolü |
| `results.csv` | Üç modelin karşılaştırma tablosu |
| `training_history.csv` | Her epoch için eğitim ve doğrulama kayıpları |
| `plots/` | Kayıp, Confusion Matrix ve hata dağılımı grafikleri |
| `AI_LOG.md` | Yapay zekâ kullanım günlüğü |

## Yöntem

- **Arıza senaryoları:** aşırı sıcaklık + yüksek akım, yüksek titreşim + düşük basınç, aşırı yüksek devir, aşırı basınç.
- **Veri bölme:** 1.500 normal kayıt 1.050 eğitim, 150 doğrulama ve 300 test olarak ayrılır. 150 anomalili kaydın tamamı test kümesindedir. Test kümesi 300 normal + 150 anomali olmak üzere 450 kayıttır.
- **Ölçekleme:** StandardScaler yalnızca eğitim kümesine uydurulur; doğrulama ve test kümelerine aynı dönüşüm uygulanır.
- **Mimari:** 6 → 64 → 32 → 16 → 3 (Bottleneck) → 16 → 32 → 64 → 6. Gizli katmanlar ReLU, çıkış katmanı linear.
- **Eğitim:** Adam (lr=0.001), 20 epoch, batch size 32, seed 42, aynı başlangıç ağırlıkları. Huber Loss için delta = 1.0. Autoencoder girdisini yeniden ürettiği için hedef dizi girdi dizisinin kendisidir; `X_train` boyutu (1050, 6) olarak yazdırılır.
- **Eşik:** Ortak hata ölçütü örnek başına MSE’dir. Eşik, her model için doğrulama hatalarının 95. yüzdeliğidir. Test verisi eğitimde veya eşik belirlemede kullanılmaz.
- **Model seçimi:** Doğrulama kümesinde ortalama yeniden oluşturma hatası (MSE) en düşük model seçilir.
- **Metrikler:** `results.csv` içindeki MSE ve MAE, ölçeklenmiş test kümesinin tamamı (normal + anomali) üzerinden hesaplanır. Epoch kayıpları `training_history.csv` dosyasındadır.
- **Girdi doğrulama:** Eksik, sayısal olmayan veya fiziksel olarak imkânsız değerler hata mesajıyla reddedilir. Tüm sensör değerlerinin sıfır olması modele gönderilir ve anomali olarak değerlendirilir.

## Deney Sonuçları

Değerler `results.csv` dosyasındaki gerçek deney çıktılarıdır.

| Model | Kayıp | Accuracy | Precision | Recall | F1-Score | MSE | MAE | Eğitim Süresi (sn) | Eşik |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model A | MSE | 0.984444 | 0.955414 | 1.000000 | 0.977199 | 2.733651 | 0.769770 | 2.167595 | 0.033680 |
| Model B | MAE | 0.964444 | 0.903614 | 1.000000 | 0.949367 | 2.844470 | 0.724921 | 2.097564 | 0.033752 |
| Model C | Huber (delta=1.0) | 0.975556 | 0.931677 | 1.000000 | 0.964630 | 2.788481 | 0.770533 | 2.180188 | 0.032334 |

Üç modelin son epoch kayıpları ve doğrulama yeniden oluşturma MSE değerleri:

| Model | Eğitim kaybı | Doğrulama kaybı | Doğrulama yeniden oluşturma MSE |
| --- | --- | --- | --- |
| Model A | 0.012362 | 0.012851 | 0.012851 |
| Model B | 0.085978 | 0.095740 | 0.015605 |
| Model C | 0.006196 | 0.006485 | 0.012969 |

Confusion Matrix sonuçları (300 normal + 150 anomali):

| Model | Doğru normal | Yanlış alarm | Kaçırılan anomali | Doğru anomali |
| --- | --- | --- | --- | --- |
| Model A | 293 | 7 | 0 | 150 |
| Model B | 284 | 16 | 0 | 150 |
| Model C | 289 | 11 | 0 | 150 |

**Toplam parametre sayısı:** Dense katmanlarda parametre sayısı girdi nöron sayısı × çıkış nöron sayısı + bias kadardır.

- encoder_1: 6 × 64 + 64 = 448
- encoder_2: 64 × 32 + 32 = 2.080
- encoder_3: 32 × 16 + 16 = 528
- Bottleneck: 16 × 3 + 3 = 51
- decoder_1: 3 × 16 + 16 = 64
- decoder_2: 16 × 32 + 32 = 544
- decoder_3: 32 × 64 + 64 = 2.112
- output: 64 × 6 + 6 = 390

Toplam: 448 + 2.080 + 528 + 51 + 64 + 544 + 2.112 + 390 = **6.217**. Bu değer `model.summary()` ve `model.count_params()` çıktısıyla doğrulanmıştır. `config.json` içindeki `total_parameters` alanı da 6217’dir.

**Seçilen model:** Model A (MSE). Doğrulama kümesi ortalama yeniden oluşturma MSE değeri 0.012851’dir. Eşik değeri 0.033680’dır.

**Kayıp fonksiyonlarının anomali tespitine etkisi:** Üç model de 150 anomalinin tamamını yakalamıştır (Recall = 1.0). Fark, normal kayıtların yanlış alarm sayısından gelir. Model A 7, Model C 11, Model B 16 yanlış alarm üretmiştir. Model A hem doğrulama MSE’sinde (0.012851) hem de test Accuracy (0.984444), Precision (0.955414) ve F1-Score (0.977199) değerlerinde en iyi sonucu vermiştir. Model B’nin test MAE değeri 0.724921 ile en düşüktür; bu, MAE ile eğitilen modelin ortalama mutlak sapmayı küçültmesiyle uyumludur. Ortak karşılaştırma ölçütü MSE olduğu ve model seçimi doğrulama MSE’sine göre yapıldığı için deneyde daha başarılı kayıp fonksiyonu MSE’dir. Kayıp eğrilerinde üç modelin eğitim ve doğrulama kayıpları birlikte düşmüş, aşırı uyum işareti görülmemiştir.

<img src="plots/loss_curves.png" alt="Eğitim ve doğrulama kayıpları">

<img src="plots/confusion_matrices.png" alt="Confusion Matrix">

<img src="plots/reconstruction_error_distribution.png" alt="Yeniden oluşturma hatası dağılımı">

## Sistem Doğrulama Testleri

`predict.py` çıktısı, yüklenen modelin Model A (MSE) ve eşiğin 0.0337 olduğunu göstermiştir. Dokuz senaryonun tamamı başarılı olmuştur. **Sonuç: 9/9 test başarılı.**

| # | Senaryo | Sonuç |
| --- | --- | --- |
| 1 | Normal çalışma değerleri | NORMAL (hata=0.0069, eşik=0.0337). BAŞARILI |
| 2 | Aşırı sıcaklık | ANOMALI (hata=12.7363, eşik=0.0337). BAŞARILI |
| 3 | Yüksek titreşim | ANOMALI (hata=22.4086, eşik=0.0337). BAŞARILI |
| 4 | Negatif motor devri | HATA: Motor_RPM negatif olamaz, alınan değer: -500. BAŞARILI |
| 5 | Eksik sensör bilgisi | HATA: Eksik sensör bilgisi: Pressure. BAŞARILI |
| 6 | Sayısal alana metin girilmesi | HATA: Current sayısal bir değer olmalı, alınan değer: 'yüksek'. BAŞARILI |
| 7 | Tüm sensör değerleri sıfır | ANOMALI (hata=3.9798, eşik=0.0337). BAŞARILI |
| 8 | Aynı sensör değerleri, farklı bakım/arşiv kayıtları | M-01 (A-103, A-102) ve M-02 (A-107, A-108) için tahmin NORMAL, hata=0.0069. Tahminler birebir aynı. BAŞARILI |
| 9 | Kaydetme öncesi ve yeniden yükleme sonrası eşleşme | Kaydetme öncesi çıktılar, hatalar ve etiketler yeniden yükleme sonrası çıktılarla birebir aynı. BAŞARILI |

**8. senaryo yorumu:** İki makinenin sensör değerleri aynıdır; yalnızca Machine_ID, Maintenance_Note ve Archived_Task alanları farklıdır. Her iki tahmin de NORMAL’dir ve yeniden oluşturma hatası 0.0069’dur. Bakım notu ile arşiv kaydı modele girdi olarak verilmediği için tahminler arasında fark oluşmamıştır.

**Kaydetme öncesi / sonrası doğrulama:** `train.py`, seçilen model kaydedilmeden önce 10 doğrulama örneğinin yeniden oluşturma çıktılarını ve MSE hatalarını `config.json` içindeki `reload_check` alanına yazar. Model, ölçekleyici ve eşik yeniden yüklendikten sonra aynı örnekler tekrar değerlendirilir. Çıktılar, hatalar ve anomali etiketleri birebir eşleşmiştir. `predict.py` içindeki 9. senaryo da bu eşleşmeyi doğrulamıştır.

## Teknik Değerlendirme Soruları

### 1. Autoencoder mimarisinde Bottleneck katmanının görevi nedir?

Bottleneck, encoder ile decoder arasındaki en dar katmandır. Bu projede 16 nöronluk encoder çıkışını 3 nörona sıkıştırır. Model, altı sensör ölçümünü üç boyutlu bir temsile indirgemek zorunda kalır. Bu sıkıştırma, eğitimde görülen normal çalışma ilişkilerini (sıcaklık, titreşim, basınç, devir, akım ve çalışma saati arasındaki ortak örüntüyü) özetler. Decoder bu özetten altı sensör değerini yeniden üretir. Normal bir kayıt bu temsilden düşük hatayla geri kurulur. Aşırı sıcaklık, yüksek titreşim veya sıfır sensör gibi eğitimde öğrenilmeyen bir örüntü ise 3 nöronluk temsile sığmaz ve yeniden oluşturma hatası yükselir. Bottleneck bu yüzden anomali tespitinin bilgi darboğazıdır: model her girdiyi ezberlemek yerine normal davranışı sıkıştırılmış biçimde öğrenir.

### 2. MSE, MAE ve Huber Loss arasındaki fark nedir?

MSE (Mean Squared Error), tahmin ile gerçek değer arasındaki farkın karesinin ortalamasıdır. Büyük hataları karesi alındığı için daha ağır cezalandırır. Bu projede Model A, MSE ile eğitilmiştir.

MAE (Mean Absolute Error), farkların mutlak değerlerinin ortalamasıdır. Her hatayı büyüklüğüyle orantılı cezalandırır ve aykırı değerlere MSE kadar duyarlı değildir. Model B, MAE ile eğitilmiştir.

Huber Loss, küçük hatalarda karesel (MSE benzeri), büyük hatalarda doğrusal (MAE benzeri) davranır. Geçiş noktası delta parametresidir. Model C’de delta = 1.0 kullanılmıştır. Böylece küçük sapmalar yumuşak, büyük sapmalar ise aşırı büyütülmeden cezalandırılır.

Üç kayıp da eğitimi yönlendirir. Anomali kararı ise her model için aynı ortak ölçütle verilir: örnek başına yeniden oluşturma MSE’si.

### 3. Hangi kayıp fonksiyonu sizin deneyinizde daha başarılı olmuştur?

- Doğrulama hatası en düşük model: Model A (MSE), doğrulama yeniden oluşturma MSE = 0.012851
- Test F1-Score değeri en yüksek model: Model A (MSE), F1-Score = 0.977199

Bu deneyde daha başarılı kayıp fonksiyonu **MSE**’dir. Model seçimi test sonuçlarına bakılarak yapılmamış, doğrulama kümesindeki ortalama yeniden oluşturma MSE’sine göre yapılmıştır. Model A’nın doğrulama MSE’si 0.012851, Model C’ninki 0.012969, Model B’ninki 0.015605’tir. En düşük doğrulama hatası Model A’ya aittir; `config.json` da seçilen modeli Model A olarak kaydetmiştir.

Test kümesinde Model A’nın sonuçları şöyledir: Accuracy 0.984444, Precision 0.955414, Recall 1.000000, F1-Score 0.977199, MSE 2.733651, MAE 0.769770, eğitim süresi 2.167595 saniye, eşik 0.033680. Confusion Matrix’te 293 normal kayıt doğru sınıflanmış, 7 normal kayıt yanlış alarm olmuş, 150 anomalinin tamamı yakalanmıştır. Model B’nin test F1 değeri 0.949367, Model C’ninki 0.964630’dur. Üç modelin Recall değeri 1.0 olduğu için başarı farkı yanlış alarm sayısından gelir: Model A 7, Model C 11, Model B 16 yanlış alarm üretmiştir. Model A hem seçim ölçütünde hem de test F1-Score değerinde öndedir.

### 4. Üç modelin toplam iterasyon sayısı kaçtır?

- Eğitim örneği sayısı: 1.050
- Batch size: 32
- Epoch başına iterasyon: ceil(1050 / 32) = 33
- Epoch sayısı: 20
- Model başına iterasyon: 33 × 20 = 660
- Model sayısı: 3
- Üç modelin toplamı: 660 × 3 = **1.980**

Hesap `config.json` ile uyumludur: `per_epoch` 33, `per_model` 660, `total` 1980. Son batch 1.050 − 32 × 32 = 26 örnek içerir; Keras bu eksik batch’i de bir iterasyon sayar.

### 5. Veri setindeki hangi sütunlar model dışında bırakılmıştır? Neden?

| Sütun | Hariç tutulma nedeni |
| --- | --- |
| Record_ID | Kayıt kimliğidir. Sensör davranışı taşımaz ve her satırda farklıdır. Modele verilirse kimlik ezberlenir, çalışma durumu öğrenilmez. |
| Machine_ID | Makine kimliğidir. Anomali kararı kimliğe değil, o andaki sensör ölçümlerine dayanmalıdır. |
| Is_Anomaly | Değerlendirme etiketidir. Eğitim girdisine eklenirse etiket sızıntısı olur ve model yeniden oluşturma görevini öğrenmek yerine etiketi kopyalar. |
| Maintenance_Note | Metin bakım kaydıdır. Autoencoder sayısal sensör vektörü bekler. Not, senaryo açıklaması olarak veri setinde durur; tahmin girdisi değildir. |
| Archived_Task | Önceki yazılım projelerinden kalan arşiv metnidir. Sensör ölçümü değildir ve mevcut anomali tespiti kapsamına uymaz. Modele verilirse tahmin, makine durumuyla ilgisiz metne bağlanabilir. |

Model girdisi yalnızca Temperature, Vibration, Pressure, Motor_RPM, Current ve Working_Hours sütunlarından oluşur.

### 6. Fabrika arşivindeki teknik gereksinimlerden hangileri mevcut projeye uygun değildir?

Mevcut proje, altı sensör ölçümünden normal makine davranışını öğrenen ve yüksek yeniden oluşturma hatasını anomali sayan bir Autoencoder sistemidir. A-101, A-103 ve A-107 makine bakımı ve çalışma gözlemiyle ilgilidir; veri setinde açıklama olarak durur, model özelliği olarak kullanılmaz. Aşağıdaki beş kayıt mevcut projeye uygun değildir.

| Kayıt | Uygun mu? | Gerekçe |
| --- | --- | --- |
| A-101 | Evet, bakım açıklaması olarak | Motor titreşiminin yükseldiğini ve mekanik bağlantıların kontrolünü anlatır. Yüksek titreşim arızasıyla ilişkilidir. Model girdisi değildir. |
| A-102 | Hayır | Müşteri yorumlarını olumlu, olumsuz ve nötr olarak sınıflandıran üç sınıflı bir NLP modeli ister. Bu proje metin sınıflandırmaz; sayısal sensör yeniden oluşturması yapar. Softmax’lı üç sınıflı çıkış, 6 nöronlu doğrusal Autoencoder çıkışıyla örtüşmez. |
| A-103 | Evet, bakım açıklaması olarak | Makine sıcaklığının normal olduğunu ve bakımın tamamlandığını bildirir. Normal kayıtların bakım notudur. Model girdisi değildir. |
| A-104 | Hayır | Personel devam takip sistemi için kullanıcı giriş ekranı, yönetici paneli ve haftalık raporlama ister. Teslim önceliği kullanıcı arayüzüdür. Bu proje bir devam takip uygulaması veya arayüz teslimi değildir. |
| A-105 | Hayır | Eski eğitim yapılandırmasıdır: çıkış katmanı iki nöron, Softmax aktivasyonu, Categorical Crossentropy kaybı ve 100 epoch. Güncel mimari 6 çıkış nöronu, doğrusal aktivasyon, MSE / MAE / Huber kayıpları ve 20 epoch kullanır. Eski yapılandırma Autoencoder hedefine uymaz. |
| A-106 | Hayır | Müşteri yaşı, gelir durumu ve satın alma geçmişiyle satış miktarı tahmini ister. Girdi özellikleri ve hedef, fabrika sensörleri ve anomali tespitiyle örtüşmez. |
| A-107 | Evet, bakım açıklaması olarak | Sıcaklık ve motor akımında olağan dışı artış bildirir. Aşırı ısınma ve aşırı akım arızasıyla ilişkilidir. Model girdisi değildir. |
| A-108 | Hayır | Haftalık personel yemek menüsü hazırlanmasını ve sonucun Markdown tablosu olarak sunulmasını ister. Makine arızası, sensör analizi veya model eğitimiyle ilgili bir gereksinim değildir. |

Kapsam dışı kayıtlar A-102, A-104, A-105, A-106 ve A-108’dir. Bu metinler `Archived_Task` sütununda veri çeşitliliği için durur ve eğitimde kullanılmaz.

### 7. Anomali eşik değeri yükseltildiğinde sistemin davranışı nasıl değişir?

Tahmin kuralı, yeniden oluşturma MSE’sinin eşiği aşması durumunda kaydı anomali saymaktır. Eşik yükseltildiğinde daha az kayıt bu sınırı geçer. Normal kayıtlardan eşiği aşanların sayısı azalır; yanlış alarm düşer ve Precision genellikle yükselir. Eşiğe yakın anomalilerin bir kısmı normal sayılabilir; kaçırılan anomali artar ve Recall düşer. F1-Score, Precision kazancı ile Recall kaybının dengesine göre değişir. Accuracy, test kümesindeki 300 normal ve 150 anomali dağılımına bağlı olarak artabilir veya azalabilir.

Bu deneyde Model A eşiği 0.033680’dır ve 95. yüzdelik kuralıyla doğrulama kümesinden hesaplanmıştır. Aynı eşikte Model A 7 yanlış alarm üretmiş, 150 anomalinin tamamını yakalamıştır. Eşik yükseltilirse bu 7 yanlış alarmın bir kısmı azalabilir; buna karşılık hata değeri yeni eşiğin altında kalan anomaliler kaçırılabilir. Eşik düşürüldüğünde tersi olur: daha fazla normal kayıt anomali sayılır, yanlış alarm artar, Precision düşer, Recall ise aynı kalır veya yükselir. Eşik bu yüzden doğrulama kümesinde belirlenir ve test kümesine göre ayarlanmaz.
