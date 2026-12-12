# Diyabet hastalarında 30 gün içinde hastaneye yeniden yatışın tahmini

**BIL361 Veri Bilimine Giriş · Dönem Projesi · Grup 08**
İstanbul Medeniyet Üniversitesi · Dr. Tamer Uçar

## Araştırma sorusu

Diyabet tanılı hastaların 30 gün içinde hastaneye yeniden yatmasıyla en güçlü ilişkili yatış ve tedavi özellikleri hangileridir ve bu yeniden yatış, taburcu anında bilinen bilgilerden ne kadar doğru tahmin edilebilir?

- **Hedef değişken:** `readmitted` → `readmit_30` (`<30` = 1, diğerleri = 0)
- **Görev türü:** İkili sınıflandırma

## Sonuç (özet)

| Test kümesi (19.867 yatış, hiç görülmemiş hastalar) | F1 | Duyarlılık | Kesinlik | ROC-AUC |
|---|---|---|---|---|
| Random Forest (seçilen) | 0,277 | 0,491 | 0,193 | 0,664 |

- En güçlü ilişkili iki özellik: **önceki yıl hastane başvuruları** ve **taburcu yeri**.
- Model tek hasta için hüküm vermez, sıralama yapar: en riskli %10'da gerçek yeniden yatış oranı %26,6 (genel oranın 2,3 katı).

Final notebook'u Colab'da aç: <https://colab.research.google.com/github/ErtekBora/BIL361_Grup_08/blob/main/BIL361_Grup08_Notebook.ipynb>

## Veri

**Diabetes 130-US Hospitals for Years 1999–2008** — [UCI Machine Learning Repository #296](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)

- Lisans: Creative Commons Attribution 4.0 International (CC BY 4.0)
- Atıf: Strack, B., DeShazo, J. P., Gennings, C., Olmo, J. L., Ventura, S., Cios, K. J., & Clore, J. N. (2014). Impact of HbA1c measurement on hospital readmission rates: Analysis of 70,000 clinical database patient records. *BioMed Research International*, 2014, 781670.
- 101.766 yatış (satır), 50 sütun, 71.518 farklı hasta

`data/raw/` altındaki dosyalar UCI'den indirildiği gibidir; **değiştirilmez**.

## Klasör yapısı

```
BIL361_Grup_08/
├── data/
│   ├── raw/                       ← ham veri (değiştirilmez)
│   │   ├── diabetic_data.csv
│   │   └── IDS_mapping.csv
│   └── interim/                   ← ara çıktılar
│       ├── diabetes_clean.csv     ← #2'nin çıktısı, #3–#7 bunu okur
│       ├── ids_mapping_tidy.csv   ← IDS_mapping.csv'nin düzenli (uzun) hali
│       ├── egitim_test_ayrimi.csv ← #5: her yatışın eğitim/test kümesi (hasta bazlı)
│       └── test_kumesi.csv        ← #6: #7'nin değerlendireceği test kümesi (öznitelikler dahil)
├── models/
│   └── secilen_model.joblib       ← #6: seçilen model (ön işleme + Random Forest Pipeline'ı)
├── notebooks/
│   ├── 01_tanima_temizlik.ipynb   ← #1, #2
│   ├── 02_kesif_cikarim.ipynb     ← #3, #4
│   ├── 03_modelleme.ipynb         ← #5, #6
│   └── 04_degerlendirme_etik.ipynb← #7
├── BIL361_Grup08_Notebook.ipynb   ← #8: final notebook (13 başlık, dört ara notebook'un birleşimi)
├── BIL361_Grup08_Notebook.html    ← #8: final notebook'un çıktılarıyla birlikte dışa aktarımı
├── requirements.txt
└── README.md
```

## Görev dağılımı

| Rol | Üye | Issue | Notebook aşaması |
|---|---|---|---|
| A | @ErtekBora | #1, #2 | 1. Problem tanımı · 2. Veri tanıma · 3. Temizlik |
| B | @Burakcanoztolan | #3, #4 | 4. Keşifsel analiz · 5. İstatistiksel çıkarım |
| C | @ishakturk | #5, #6 | 6. Modelleme · 7. Doğrulama (CV) |
| D | @YagizhanCan | #7, #8 | 7. Test · 8. Etik · 9. Sonuç · final teslim |

## Seçilen modeli ve test kümesini okuma (#7)

```python
import joblib, pandas as pd

paket = joblib.load('../models/secilen_model.joblib')   # aynı scikit-learn sürümüyle: paket['sklearn_surumu']
test = pd.read_csv('../data/interim/test_kumesi.csv', keep_default_na=False, na_values=[''],
                   dtype={'admission_type_id': str, 'discharge_disposition_id': str, 'admission_source_id': str})
model = paket['model']
X_test, y_test = test[paket['oznitelikler']], test[paket['hedef']]
```

Ayrıntılar: `notebooks/03_modelleme.ipynb`, bölüm 6.13.

## Temizlenmiş veriyi okuma (`diabetes_clean.csv`)

```python
import pandas as pd

df = pd.read_csv('../data/interim/diabetes_clean.csv',
                 keep_default_na=False, na_values=[''],
                 dtype={'diag_1': str, 'diag_2': str, 'diag_3': str})
```

- `keep_default_na=False` **şart**: aksi halde `A1Cresult`/`max_glu_serum` içindeki kategoriler yanlış okunabilir.
- `diag_1/2/3` metin olarak okunmalı (`V57`, `E909` gibi kodlar var).
- `admission_type_id`, `discharge_disposition_id`, `admission_source_id` **sayı gibi görünen kategorilerdir**; Pipeline'da kategorik sütun olarak ele alınmalı, ölçeklenmemeli.
- `readmitted` (orijinal 3 sınıflı hedef) yalnızca keşif içindir; **modele girmez** (hedefin kendisidir, sızıntı yaratır).
- `encounter_id`, `patient_nbr` modele girmez; `patient_nbr` yalnızca grup bazlı ayrımda kullanılır.

## Çalışma kuralları

- `.ipynb` dosyaları git'te kötü çakışır → herkes **kendi notebook'unda** çalışır, başkasınınkini düzenlemez.
- Video ve slaytlar repoya girmez (yalnızca Classroom).
- Ölçekleme, kodlama ve istatistikle doldurma yalnızca #5'teki Pipeline içinde, yalnızca eğitim verisine uydurulur.

## Kurulum

```bash
pip install -r requirements.txt
```
