# DANTZIG42 TSP: Genetik Algoritma ve Karınca Kolonisi Optimizasyonu Karşılaştırması

Evrimsel Hesaplama ara sınavı (take-home) projesi. 42 şehirli simetrik DANTZIG42 Gezgin Satıcı Problemi üzerinde, sıfırdan kodlanmış iki algoritma eşit uygunluk değerlendirmesi (FE) bütçesi altında karşılaştırılır:

- **Genetik Algoritma (GA):** permütasyon temsili, turnuva seçimi, Order Crossover (OX), inversion mutasyonu, elitizm
- **Karınca Kolonisi Optimizasyonu (ACO):** Ant System, simetrik feromon matrisi, η = 1/d, buharlaşma ve Q/L feromon bırakma

Karşılaştırılan ölçütler: çözüm kalitesi, yakınsama hızı, sağlamlık, parametre hassasiyeti ve hesaplama verimliliği.

## Veri seti
| Dosya | İçerik | Kullanım |
|---|---|---|
| `data/intercityDistance.txt` | 42×42 simetrik mesafe matrisi | **Tüm tur maliyetleri** |
| `data/cityData.txt` | şehir no (1–42), X, Y | **Yalnızca** rota görselleştirmesi |

Amaç fonksiyonu (kapalı tur, minimizasyon): `f(π) = Σ D[π_i, π_{i+1}] + D[π_42, π_1]`.
Kodun içinde şehirler 0 tabanlı, raporlanan rotalarda 1 tabanlı numaralanır. Veri dosyaları yüklenirken doğrulanır (boyut, simetri, sıfır köşegen, pozitiflik, NaN/sonsuz kontrolü, tekil ID'ler). Sağlanan matris TSPLIB `dantzig42` ile birebir aynıdır. Yayımlanmış optimum değeri olan 699 yalnızca raporlamada kullanılır.

## Dizin yapısı
```
DANTZIG42_TSP/
├── data/                  veri dosyaları (orijinal içerik korunur)
├── src/
│   ├── data_loader.py     veri yükleme ve doğrulama
│   ├── objective.py       amaç fonksiyonu, bağımsız doğrulama, FE sayacı, kenar kümeleri
│   ├── genetic_algorithm.py
│   ├── ant_colony.py
│   ├── experiments.py     smoke testi, ayar ve nihai deneyler
│   ├── analysis.py        istatistikler, seçim kuralı, yakınsama, rota çeşitliliği
│   ├── visualization.py   şekiller (PDF + 300 dpi PNG)
│   └── tsp_solver.py      komut satırı giriş noktası
├── tests/                 pytest test paketi
├── configs/experiment.json  sabitlenmiş deney yapılandırması
├── docs/experiment_protocol.md
└── results/{statistics,histories,routes,figures}/
```

## Kurulum
Python 3.9 veya üstü gerekir (geliştirme Python 3.13.9 ile yapılmıştır).
```bash
python -m pip install -r requirements.txt
```
Gerekli paketler: NumPy, Matplotlib, pytest.

## Çalıştırma (proje kök dizininde)
```bash
python src/tsp_solver.py --smoke      # hızlı doğruluk/performans kontrolü (bilimsel sonuçlara dahil değil)
python src/tsp_solver.py --run-all    # 18 ayar koşusu -> parametre seçimi -> 10 nihai koşu -> analiz -> şekiller
python src/tsp_solver.py --verify     # kayıtlı tüm sonuçların bağımsız doğrulaması
python -m pytest -q                   # otomatik testler
```
Ek komutlar: `--analyze` istatistikleri kayıtlı koşulardan yeniden hesaplar, `--figures` şekilleri yeniden üretir. Tamamlanmış pahalı aşamalar (`tuning_runs.csv`, `selected_parameters.json`, `final_runs.csv`) yeniden çalıştırılmaz. Bilinçli olarak yeniden çalıştırmak için `--force` eklenir. Tüm yollar projenin konumuna göre çözüldüğü için komutlar Windows'ta da proje kökünden çalışır. 28 koşunun tamamı bir dizüstü bilgisayarda yaklaşık 1 dakika sürer.

## Deney protokolü (özet)
Ayrıntılar `docs/experiment_protocol.md` dosyasındadır.
- **Ortak bütçe:** koşu başına 24 570 FE. GA: 150 + 165×148, ACO: 585×42. 1 FE, tam bir turun bir kez değerlendirilmesidir. Elitler yeniden sayılmaz ve erken durdurma yoktur.
- **Hassasiyet analizi (tek faktörlü):** ayar tohumları {11, 33, 55}. GA için p_m ∈ {0.15, 0.25, 0.35}, ACO için ρ ∈ {0.20, 0.30, 0.50}. Toplam 18 koşu.
- **Seçim kuralı:** en düşük ortalama maliyet; eşitlikte daha düşük örneklem ss; o da eşitse aday sırası.
- **Nihai değerlendirme:** ayrık tohumlar {7, 21, 42, 77, 99}, algoritma başına 5 koşu. Toplam 10 koşu.
- Varsayılan parametreler: GA için P=150, p_c=0.85, p_m=0.25, k=4, elitizm=2. ACO için m=42, α=1, β=4, ρ=0.30, Q=100, τ₀=1.

## Sonuçların konumu
| Dosya | İçerik |
|---|---|
| `results/statistics/tuning_runs.csv`, `final_runs.csv` | ham koşu kayıtları (rota, maliyet, doğrulanmış maliyet, FE, süre, durum) |
| `results/statistics/sensitivity_summary.csv`, `selected_parameters.json` | hassasiyet özeti ve seçim |
| `results/statistics/summary_stats.csv`, `summary.json` | nihai istatistikler, ortam bilgisi, veri SHA-256 özetleri |
| `results/statistics/convergence_checkpoints.csv`, `route_diversity.csv` | yakınsama kontrol noktaları, kenar-Jaccard benzerlikleri |
| `results/histories/` | nihai koşuların nesil/iterasyon geçmişi (`*_history.csv`) ve her FE sonrası en iyi maliyet izi (`*_trace.npy`) |
| `results/routes/` | en iyi GA/ACO rotaları (1 tabanlı) ve bağımsız doğrulanmış maliyetleri |
| `results/figures/` | 6 şekil, PDF ve PNG biçiminde |
