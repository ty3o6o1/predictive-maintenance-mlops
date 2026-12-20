# ⚙️ Predictive Maintenance – Makine Arızası Tahmin Sistemi

Bu proje, endüstriyel makinelerden alınan sensör verilerini analiz ederek olası arızaları önceden tahmin etmek amacıyla geliştirilmiş uçtan uca bir **MLOps** uygulamasıdır.

**AI4I 2020 Predictive Maintenance** veri seti üzerinde veri analizi, özellik mühendisliği ve makine öğrenmesi modeli eğitimi gerçekleştirilmiş; deney ve model yönetimi **MLflow Model Registry**, veri versiyonlama **DVC**, tahmin servisi **FastAPI**, kullanıcı arayüzü **Streamlit** ve tüm servislerin tek komutla orkestrasyonu **Docker Compose** ile sağlanmıştır.

---

## 🎯 Proje Amacı

Makine sensörlerinden elde edilen sıcaklık, tork, devir hızı ve takım aşınması gibi verileri işleyerek arıza riskini önceden tespit etmek; bakım süreçlerini destekleyip plansız duruşların azaltılmasına katkı sağlamaktır.

---

## 🛠️ Kullanılan Teknolojiler

- **Programlama Dili:** Python 3.11
- **Makine Öğrenmesi:** Scikit-learn, Skops
- **Veri Analizi ve Görselleştirme:** Pandas, NumPy, Matplotlib, Seaborn
- **Deney Takibi ve Model Yönetimi:** MLflow & MLflow Model Registry (`@champion`)
- **Veri Versiyonlama:** DVC (Data Version Control)
- **API Servisi:** FastAPI, Uvicorn, Pydantic
- **Kullanıcı Arayüzü:** Streamlit
- **Konteynerleştirme ve Orkestrasyon:** Docker, Docker Compose
- **Versiyon Kontrolü:** Git & GitHub
- **Veri Seti:** AI4I 2020 Predictive Maintenance Dataset

---

## ✨ Proje Özellikleri

- **Keşifsel Veri Analizi (EDA):** Sensör dağılımları, korelasyon analizleri ve arıza türlerinin incelenmesi.
- **Özellik Mühendisliği:** Ham sensör verilerinden sıcaklık farkı (`temp_diff_k`) ve güç (`power_w`) gibi yeni özniteliklerin türetilmesi.
- **Modelleme ve Optimizasyon:** Dengesiz veri setine uygun şekilde Random Forest algoritmasının eğitilmesi ve hiperparametre optimizasyonu (Grid Search & Cross-Validation).
- **Model Değerlendirme:** Accuracy, Balanced Accuracy, Precision, Recall ve F1-Score metrikleriyle performans analizi.
- **MLflow Entegrasyonu:** Deneylerin, parametrelerin, metriklerin ve modellerin kayıt altına alınması; üretim modelinin `@champion` etiketiyle sunulması.
- **DVC ile Veri Takibi:** Veri setinin Git reposunu şişirmeden versiyonlanması.
- **FastAPI Tahmin Servisi:** Pydantic doğrulamalı REST API ile anlık arıza olasılığı tahmini.
- **Streamlit Arayüzü:** Sensör değerlerinin girilip model tahmininin ve API durumunun canlı görüntülendiği web arayüzü.
- **Docker Compose ile Tek Komut Kurulum:** MLflow, FastAPI ve Streamlit servislerinin ortak Docker ağı, `healthcheck` ve kalıcı `volume` (bind mount) yapısıyla birlikte çalıştırılması.

---

## 📁 Proje Yapısı

```text
predictive-maintenance-mlops/
├── api/
│   ├── main.py              # FastAPI tahmin servisi ve /health uç noktası
│   ├── Dockerfile           # API konteyner tarifi
│   └── requirements.txt     # API bağımlılıkları
├── frontend/
│   ├── app.py               # Streamlit kullanıcı arayüzü
│   ├── Dockerfile           # Arayüz konteyner tarifi
│   └── requirements.txt     # Arayüz bağımlılıkları
├── mlflow_server/
│   └── Dockerfile           # MLflow sunucu konteyner tarifi
├── data/
│   └── ai4i2020.csv.dvc     # DVC ile takip edilen veri seti metadatası
├── notebooks/               # Veri analizi ve model eğitimi notebook'ları
├── reports/                 # EDA ve değerlendirme grafikleri
├── .dvc/                    # DVC yapılandırması
├── .dockerignore            # Docker build filtresi
├── .gitignore               # Git filtresi
├── docker-compose.yml       # 3 servisli Docker Compose yapılandırması
└── README.md                # Proje dokümantasyonu
```

---

## 🧩 Sistem Mimarisi ve Servisler

1. **MLflow (`pm-mlflow` – Port `5000`):** Deney kayıtlarını (`mlflow.db`) ve model dosyalarını (`mlartifacts/`) kalıcı volume üzerinden sunar.
2. **FastAPI (`pm-api` – Port `8000`):** MLflow Registry üzerinden `predictive-maintenance-rf@champion` modelini yükler. Başlıca uç noktalar:
   - `GET /health` – Servis ve yüklü model bilgisi
   - `POST /predict` – Sensör verileriyle arıza tahmini ve olasılık hesabı
   - `GET /docs` – Etkileşimli Swagger API dokümantasyonu
3. **Streamlit (`pm-frontend` – Port `8501`):** Compose iç ağı (`http://api:8000`) üzerinden API ile haberleşir, kullanıcıya canlı tahmin arayüzü sunar.

---

## 🚀 Nasıl Çalıştırılır?

### 1. Projeyi klonlayın
```bash
git clone [https://github.com/ty3o6o1/predictive-maintenance-mlops.git](https://github.com/ty3o6o1/predictive-maintenance-mlops.git)
cd predictive-maintenance-mlops
```

### 2. Tüm sistemi Docker Compose ile başlatın
Docker Desktop'ın açık olduğundan emin olduktan sonra tek komutla tüm servisleri ayağa kaldırın:
```bash
docker compose up -d --build
```

Servislerin sağlıklı (`healthy`) çalıştığını kontrol etmek için:
```bash
docker compose ps
```

### 3. Servislere erişin

| Servis | Adres |
| :--- | :--- |
| **Streamlit Arayüzü** | http://localhost:8501 |
| **FastAPI Swagger (Docs)** | http://localhost:8000/docs |
| **FastAPI Sağlık Kontrolü** | http://localhost:8000/health |
| **MLflow Arayüzü** | http://localhost:5000 |

### 4. Servisleri durdurmak için
```bash
docker compose down
```

---

## 📌 Veri Seti

Projede **UCI Machine Learning Repository** üzerinde yer alan **AI4I 2020 Predictive Maintenance Dataset** kullanılmıştır.