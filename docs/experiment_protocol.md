# Deney Protokolü — DANTZIG42 üzerinde GA ve ACO

*Bu protokol bilimsel deneyler çalıştırılmadan önce yazılıp sabitlenmiştir (22.12.2026). Sonuçlar görüldükten sonra değiştirilmemiştir.*

## 1. Problem ve veri
- Örnek: DANTZIG42, 42 şehirli simetrik TSP.
- Maliyet: yalnızca `data/intercityDistance.txt` (42×42) matrisi. Koordinatlar (`data/cityData.txt`) yalnızca rota çizimi için kullanılır.
- Amaç fonksiyonu (kapalı tur, minimizasyon): f(π) = Σ_{i=1..41} D[π_i, π_{i+1}] + D[π_42, π_1].
- Doğrulama bulguları: matris simetrik, köşegeni sıfır, köşegen dışı değerleri pozitif tamsayı (3–192); şehir ID'leri 1–42 tekil. Matris metrik değildir (üçgen eşitsizliği bazı üçlülerde ihlal edilir).
- SHA-256: `intercityDistance.txt` = 67a9b0c2…c231, `cityData.txt` = 4c42bda4…6e62.

## 2. Referans optimum (yalnızca raporlama için)
- Sağlanan matris ve koordinatlar, TSPLIB `dantzig42` (EXPLICIT / LOWER_DIAG_ROW) verisiyle birebir aynıdır (programla karşılaştırıldı).
- Yayımlanmış optimum: 699 (TSPLIB; Waterloo TSP tarihçe sayfası, GAMS `tsp42` modeli). Veri dosyası sırasındaki tur da bu matriste 699 maliyetlidir.
- Optimum ve veri dosyası sırası algoritmalarda **hiçbir şekilde** kullanılmaz (başlatma, sonlandırma, yönlendirme yok). Yalnızca optimallik açığı ve rota benzerliği raporlamasında kullanılır.

## 3. Algoritmalar
**GA** (nesilsel): permütasyon kodlama, rastgele başlangıç popülasyonu, turnuva seçimi (k=4, iadesiz), Order Crossover (OX; p_c=0.85, her çiftten iki çocuk), inversion mutasyonu (çocuk başına p_m olasılıkla), elitizm (en iyi 2 birey önbellekteki uygunluklarıyla aktarılır). Yerel arama yok.

**ACO** (Ant System): simetrik feromon matrisi τ₀=1.0, η_ij = 1/D_ij, rastgele başlangıç şehri, yalnızca ziyaret edilmemiş şehirler arasından P(i,j) ∝ τ^α η^β ile rulet seçimi, buharlaşma τ ← (1−ρ)τ, ardından her karınca turundaki her kenara (kapanış kenarı dahil) Δτ = Q/L. Elitist karınca, yerel arama yok.

## 4. Varsayılan parametreler
| GA | değer | ACO | değer |
|---|---|---|---|
| popülasyon | 150 | karınca sayısı | 42 |
| nesil | 165 | iterasyon | 585 |
| p_c | 0.85 | α | 1.0 |
| p_m | 0.25 | β | 4.0 |
| turnuva | 4 | ρ | 0.30 |
| elitizm | 2 | Q | 100.0 |

## 5. Hesaplama bütçesi
- 1 FE = tam bir aday turun amaç fonksiyonuyla bir kez değerlendirilmesi.
- Ortak bütçe: **24 570 FE** = 150 + 165×148 (GA) = 585×42 (ACO).
- GA: başlangıç popülasyonu (150) + nesil başına tam 148 yeni çocuk; elitlerin önbellekteki uygunlukları tekrar sayılmaz. ACO: oluşturulan her tur 1 FE.
- FE sayacı gerçek değerlendirmeleri sayar; bütçe aşımı hata üretir. Koşum sonrası doğrulama ve çizim bütçeye dahil değildir. Erken durdurma yoktur.
- Smoke testine göre 28 koşunun tamamı birkaç dakika sürdüğünden azaltılmış bütçe (12 138 FE) **kullanılmamıştır**.

## 6. Tohumlar ve deney tasarımı
- Rastgele sayı üreteci: NumPy `default_rng`; GA'da `SeedSequence(seed).spawn(4)` ile başlatma/seçim/çaprazlama/mutasyon için bağımsız akışlar; ACO'da `SeedSequence(seed)`.
- **Hassasiyet analizi (tek-faktör):** ayar tohumları [11, 33, 55]; GA p_m ∈ {0.15, 0.25, 0.35}; ACO ρ ∈ {0.20, 0.30, 0.50}; diğer parametreler sabit. 2×3×3 = 18 koşu.
- **Seçim kuralı:** en düşük ortalama nihai maliyet → eşitlikte daha düşük örneklem standart sapması (ddof=1) → hâlâ eşitse önceden tanımlı aday sırası. Seçim `results/statistics/selected_parameters.json` dosyasına nihai koşulardan önce yazılır.
- **Nihai değerlendirme:** ayrık tohumlar [7, 21, 42, 77, 99]; algoritma başına 5 koşu = 10 koşu. Hiçbir tohum değiştirilmez/atlanmaz.
- Toplam: 28 bilimsel koşu. Smoke testleri tablolara girmez.

## 7. Ölçütler
- Nihai maliyet istatistikleri: min, maks, ortalama, medyan, örneklem ss (ddof=1), değişim katsayısı, çalışma süresi ort./ss, FE/s.
- Yakınsama: her FE sonrası en-iyi-maliyet izi kaydedilir; %25/%50/%75/%100 bütçe noktalarındaki (6142, 12285, 18427, 24570 FE) değerler; normalize alan = FE 1..B aralığındaki ortalama en-iyi maliyet (düşük daha iyi; "yakınsama verimliliği", ROC-AUC değildir).
- Sağlamlık: ss, CV, en iyi–en kötü farkı; nihai rotaların yönsüz kenar kümeleri üzerinden ikili Jaccard benzerliği (kapanış kenarı dahil; döndürme/ters çevirme eşdeğer).
- Optimallik açığı (%) = 100 × (maliyet − 699) / 699.
- Yalnızca betimsel karşılaştırma; 5 koşuyla istatistiksel anlamlılık iddiası yapılmaz.
