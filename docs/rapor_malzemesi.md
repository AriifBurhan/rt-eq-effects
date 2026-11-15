# Rapor malzemesi ve demo senaryosu

Bu dosya raporu yazarken kullanılacak ham malzemedir: ne yapıldı, hangi yöntem, hangi sonuçlar. Sayıların hepsi `python -m analysis.run_all` çıktısından (`results/*.csv`) alındı.

**Dikkat:** Gecikme ve underrun değerleri bulut ortamında ses kartı olmadan ölçüldü (sadece işlemci yükü). Gerçek değerler için sunum bilgisayarında şu komutu çalıştırın ve aşağıdaki "TODO" yazan yerleri `results/latency.csv`'deki sayılarla doldurun:

```
python -m analysis.run_all --file audio/test.wav --device
```

---

## 1. Graphic Equalizer

**Ne yaptık**
- 10 bantlı oktav ekolayzer: merkezler 31.25 Hz … 16 kHz (31.25·2^k), her bant −12 … +12 dB.
- Her bant bir RBJ "Audio EQ Cookbook" peaking biquad'ı:
  - A = 10^(G/40), w0 = 2πf0/fs, α = sin(w0)/(2Q)
  - Merkezde kazanç tam G dB, DC'de ve Nyquist'te 0 dB.
  - G = 0 iken pay = payda olduğu için filtre tam olarak hiçbir şey yapmaz.
- 10 biquad kaskad bağlı (`scipy.signal.sosfilt`). Toplam yanıt çarpım, yani dB cinsinden toplam. Kanal başına filtre durumu (`zi`) bloklar arasında korunuyor.
- Kazanç ve Q değişimleri 20 ms'lik tek kutuplu yumuşatıcıyla (`ParamSmoother`) yumuşatılıyor. Katsayılar blok başında güncelleniyor, `zi` sıfırlanmıyor; böylece tıkırtı olmuyor.

**Bantlar arası etkileşim (band interaction) düzeltmesi**
- Sorun: komşu bantların çan eğrileri üst üste biniyor, bu yüzden toplam yanıt kaydırıcı değerlerinden sapıyor.
- Yöntem: etkileşim matrisi ve iteratif iyileştirme.
  - `B[m,k]` = k. bandın m. bant merkezindeki yanıtı (prototip kazanç 12 dB), kazanca bölünmüş.
  - Önce doğrusal çözüm: `g = B⁻¹·t`.
  - Sonra iyileştirme adımları: `g ← g + B⁻¹·(t − r(g))`. Bu sabit Jacobian'lı Newton benzeri bir yöntem ve 2–4 adımda yakınsıyor.
- Neden bu yöntem: tek başına matris çözümü yaklaşık kalıyor (0.1–0.8 dB hata), çünkü çan eğrisinin şekli kazançla biraz değişiyor. Matrissiz iterasyon ise yavaş yakınsıyor veya salınıyor.
- Güvenlik: filtre kazançları ±24 dB ile sınırlı ve şimdiye kadarki en iyi çözüm saklanıyor. Böylece düzeltme hiçbir zaman düzeltmesizden kötü olmuyor; Q = 0.5'te bazı hedefler fiziksel olarak ulaşılamıyor.
- Gerçek zaman: düzeltme sadece kaydırıcı değişince, sonraki bloğun başında bir kez hesaplanıyor (~0.15 ms).

**Sonuçlar: bant merkezlerinde hata (`results/eq_correction.csv`)**

| Ayar | Düzeltmesiz maks. / ort. (dB) | Düzeltmeli maks. / ort. (dB) |
|---|---|---|
| Tek bant +12 dB (1 kHz) | 2.52 / 0.63 | 0.004 / 0.002 |
| Bas yükseltme (31–125 Hz +12) | 5.05 / 1.53 | 0.004 / 0.001 |
| Sırayla ±12 dB | 4.62 / 3.44 | 0.003 / 0.002 |
| Rock | 0.85 / 0.51 | 0.005 / 0.003 |
| Vocal | 0.91 / 0.48 | 0.004 / 0.002 |
| Rastgele | 3.20 / 1.43 | 0.004 / 0.001 |

- Bant merkezlerinin arasında IIR hâlâ çan eğrilerinin toplamı. Hedef eğriden (kaydırıcıları log ekseninde birleştiren doğrular) sapma düzeltmeyle 0.6–3.0 dB arasında; en kötüsü sırayla ±12 dB ayarı.
- 16 kHz bandı Nyquist (22.05 kHz) yakınında sağa doğru sıkışık. Bunun sebebi bilinear dönüşüm: yanıt Nyquist'te tekrar 0 dB'ye dönmek zorunda.

**IIR ve doğrusal fazlı FIR karşılaştırması (`results/eq_comparison.csv`)**
- FIR: aynı hedef eğri, `firwin2` (pencereleme yöntemi, Hamming penceresi), FFT ile overlap-add işleme. Sadece offline.

| | Merkez hata maks. (Rock / ±12) | Grup gecikmesi | Derece | Çarpma/örnek | Süre / 512 blok |
|---|---|---|---|---|---|
| IIR, düzeltmeli | 0.005 / 0.003 dB | çoğu frekansta ~0 (medyan ≈ 0 ms) | 20 | 50 | ~35 µs |
| FIR 1025 | 1.45 / 15.9 dB | 11.6 ms, sabit | 1024 | 1025 | ~68 µs |
| FIR 4097 | 0.52 / 3.67 dB | 46.4 ms, sabit | 4096 | 4097 | ~132 µs |

- FIR'ın frekans çözünürlüğü yaklaşık fs/L: 1025 katsayıda ~43 Hz. Bu yüzden 31, 63 ve 125 Hz bantlarını ayıramıyor.
- IIR'ın grup gecikmesi sadece yükseltilmiş bas bantlarının çevresinde büyüyor: Rock'ta en fazla 2.9 ms, sırayla ±12'de 31 Hz'te 31 ms. O bölgede bir periyot zaten 32 ms.
- Sonuç: gerçek zaman için düzeltmeli IIR. Doğrusal fazlı FIR her frekansı (L−1)/2 örnek geciktiriyor ve bas doğruluğu için çok uzun olması gerekiyor.

## 2. Real-Time Implementation

**Ne yaptık**
- Blok tabanlı işlemci sözleşmesi:
  - Her modül `(N, C)` `float32` blok alıyor.
  - Durumunu (filtre belleği, gecikme hattı, LFO fazı) bloklar arasında taşıyor.
  - Parametreleri GUI thread'inden sadece hedef değer olarak alıyor.
- Blok eşdeğerliği testi: aynı sinyal tek seferde ve 64 / 512 / 1000 / rastgele (1, 2, 3, 7, …) bloklarla işleniyor, fark < 1e-5 olmalı. 9 işlemcinin hepsi geçiyor (`pytest`: 234 test, Python 3.12 ve 3.13).
- Zincir: EQ → distortion → chorus → flanger → echo → reverb → output. Varsayılan durumda sesi değiştirmiyor; test ediliyor.
- `OutputStage`: yumuşatılmış çıkış kazancı ve −1 dBFS tavanlı tepe limiter.
  - Atak anlık: look-ahead olmadan tavanı garanti etmenin tek yolu.
  - Bırakma 100 ms.
  - Zarf özyinelemesi (`env[n] = max(|x[n]|, r·env[n−1])`) log alanında `np.maximum.accumulate` ile hesaplanıyor; Python döngüsü yok.
- `AudioEngine` (sounddevice / PortAudio):
  - Dosya önceden belleğe okunuyor.
  - Callback'te sadece blok kesme, `chain.process`, süre ölçümü (`perf_counter`) ve underrun sayımı var.
  - Mikrofon girişi `sd.Stream` ile.
- Gecikme = cihaz (`stream.latency`) + N/fs.
  - sounddevice varsayılan olarak `latency='high'` (~35 ms) kullanıyor; motor `'low'` kullanıyor. Örnek: 128'lik blokta cihaz gecikmesi 34.8 ms'den 8.7 ms'ye indi.

**Sonuçlar: işlemci yükü, bütün modüller açık (`results/latency.csv`)**

| Blok | N/fs | Ortalama RTF | Maks. RTF | Cihaz gecikmesi | Toplam gecikme | Underrun |
|---|---|---|---|---|---|---|
| 128 | 2.9 ms | 0.195 | 1.14 | TODO | TODO | TODO |
| 256 | 5.8 ms | 0.108 | 0.33 | TODO | TODO | TODO |
| 512 | 11.6 ms | 0.089 | 0.16 | TODO | TODO | TODO |
| 1024 | 23.2 ms | 0.065 | 0.13 | TODO | TODO | TODO |

- Gecikme blok boyutuyla doğru orantılı.
- RTF küçük bloklarda daha yüksek: her blokta sabit bir Python çağrı maliyeti var.
- Maksimum RTF küçük bloklarda çok daha kötü: birkaç ms'lik bir işletim sistemi veya Python takılması, 2.9 ms'lik bloğun büyük kısmını yiyor. 128'de maksimum RTF 1'i aşıyor, yani underrun riski var. Önerilen blok boyutu: 256 (mikrofon) / 512 (dosya, GUI demo).
- **Çıtırtı nedeni olarak bulunan GIL çakışması:**
  - Yoğun bir Python thread'i (ör. GUI çizimi) callback'i en fazla 5 ms bekletebiliyor (Python'un varsayılan thread değiştirme aralığı).
  - Testte 512'lik blokların 90/90'ı geç kaldı.
  - Motor akış çalışırken `sys.setswitchinterval(0.0005)` ayarlıyor; bununla geç kalan blok 0 oldu (128'de 4096 blokta 1).

## 3. Audio Effects

**Ne yaptık**
- Ortak dairesel tampon (`dsp/effects/delayline.py`):
  - Uzunluğu 2'nin kuvveti, indeksler `& mask` ile sarılıyor.
  - Kesirli gecikmede doğrusal interpolasyon kullanılıyor.
  - Geri beslemeli gecikme blok içinde parçalara (chunk) bölünerek vektörize hesaplanıyor: her parça en fazla D_min − 1 örnek, böylece okunan bütün örnekler geçmişte kalıyor. Örnek başına Python döngüsü yok.
- **Echo:** `d[n] = x[n−D] + fb·d[n−D]`, `y = x + mix·d`. En fazla 2000 ms. `delay_ms` 150 ms'lik yumuşatmayla değişiyor: tıkırtı yerine kısa bir perde kayması (Doppler) oluşuyor. Ani değişimde örnekler arası en büyük fark 0.46, yumuşatılmışta 0.05.
- **Chorus:**
  - Gecikme `D(n) = delay + depth·(1 + sin φ)/2`, yani 10–40 ms.
  - Geri besleme yok; `y = (1−mix)·x + mix·wet`.
  - LFO fazı örnek örnek ilerliyor ve `reset()` ile sıfırlanıyor. Sağ kanalın LFO'su 90° kaydırılmış, stereo genişlik için.
- **Flanger:** 0.5–10 ms gecikme ve geri besleme (−0.9 … 0.9). Gecikmiş kopya, f = (k+½)/D frekanslarında çentikler (comb notch) oluşturuyor; LFO bu çentikleri gezdiriyor. Testte gürültü spektrumunda 15 dB'den derin çentikler ölçüldü.
- **Schroeder reverb:**
  - 4 paralel comb filtre: 1557, 1617, 1491, 1422 örnek; karşılıklı asal.
  - 2 seri all-pass filtre: 225 ve 556 örnek, g = 0.7.
  - Comb kazancı `g = 10^(−3d/(fs·RT60))`.
  - Damping: comb geri beslemesinde 1. derece alçak geçiren filtre.
  - Sağ kanalda gecikmeler 23 örnek uzun; kanallar arası korelasyon < 0.5.
- **Distortion:** `tanh(g·x)`, ardından 1. derece alçak geçiren ton filtresi, sonra mix ve level. Teorik olarak çıkış hiçbir zaman `level`'ı aşmıyor; testle de doğrulandı.

**Sonuçlar**
- RT60, Schroeder geriye entegrasyonu ile ölçüldü (T30, −5 … −35 dB). Kaynak: `results/reverb_rt60.csv`.
  - Damping 0'da ölçülen değer ayarlananla aynı: 0.5 → 0.50 s, 1.5 → 1.50 s, 4.0 → 4.01 s (hata < %1).
  - Damping 0.3'te %13–16, damping 0.7'de %14–22 daha kısa. Tizler daha hızlı sönüyor, bu yüzden geniş bantlı RT60 düşüyor.
- 512'lik stereo blok başına süre (`results/effects_timing.csv`, ortanca; hedef < 2 ms):

| Efekt | Süre | RTF |
|---|---|---|
| Echo | 0.11 ms | 0.010 |
| Chorus | 0.15 ms | 0.013 |
| Flanger | 0.19 ms | 0.016 |
| Reverb | 0.32 ms | 0.029 |
| Distortion | 0.07 ms | 0.006 |

- Grafikler:
  - `effects_ir_*.png`: impuls yanıtları.
  - `effects_spectrogram_*.png`: efekt öncesi ve sonrası spektrogramlar.
  - `effects_reverb_edc.png`: enerji sönüm eğrileri.
  - `effects_distortion_curve.png`: tanh ile sert kırpmanın karşılaştırması.

## 4. User Interface

**Ne yaptık** (`gui/app.py`, `python main.py`)
- Tkinter ve matplotlib.
- EQ paneli:
  - 10 dikey kaydırıcı, Q kaydırıcısı, Correction ve On kutuları, Reset düğmesi.
  - Kaydırıcı oynadıkça toplam yanıt eğrisi güncelleniyor (`GraphicEQ.frequency_response`).
- Efekt panelleri `chain.param_specs()`'ten otomatik oluşturuluyor: etiket, birim, min, max, varsayılan. Her modülün bir On/Off kutusu var. Yeni bir parametre GUI kodu değişmeden görünür.
- Çıkış paneli: kazanç, limiter ve tepe göstergesi (dBFS; −6 dB'de sarı, −1.5 dB'de kırmızı).
- Kaynak ve oynatma:
  - Dosya veya mikrofon, Play / Stop.
  - Blok boyutu (128 / 256 / 512 / 1024) çalarken değiştirilebiliyor; dosya kaldığı yerden devam ediyor.
  - Preset menüsü (8 preset).
  - A/B: bütün zincir bypass ediliyor, geri alınca eski durum geri yükleniyor.
- Canlı spektrum: `engine.last_output_block`'tan ~20 fps. Matplotlib "blitting" ile sadece eğri yeniden çiziliyor; GUI thread'i GIL'i kısa tutuyor.
- Durum çubuğu: RTF, maksimum RTF, underrun sayısı ve gecikme (`engine.stats()`).
- Kurallar:
  - GUI sadece `chain.set_param / get_param / param_specs / load_preset` ve `AudioEngine` arayüzünü kullanıyor.
  - Kaydırıcı callback'leri sadece hedef değeri değiştiriyor, ağır iş ses thread'inde blok başında yapılıyor.
- Test: sanal ekranda (Xvfb) ses çalarken otomatik denendi. Kapsam: 8 preset, her modülü açıp kapama, 4 blok boyutu, A/B ve 300 rastgele kaydırıcı hareketi. Hata veya akış kesintisi olmadı.

**Zipper noise:**
- Bütün sürekli parametreler yumuşatılıyor (ParamSmoother, 20 ms; echo gecikmesi 150 ms).
- EQ ve reverb katsayıları blok başında değişiyor; 1024'lük blokta adımlar 23 ms aralıklı ama küçük.
- Testlerde kazanç değişiminin ilk bloğunda sıçrama yok.

## 5. Canlı demo senaryosu (3 dakika)

Hazırlık: aynı 3 test parçası (ör. rock, vokal ağırlıklı pop, akustik/klasik), blok boyutu 512, ses seviyesi önceden ayarlı.

| Süre | Ne gösterilir | Ne anlatılır |
|---|---|---|
| 0:00–0:20 | `python main.py`, rock parçası, Preset "Flat", Play | Zincir, varsayılanda sesi değiştirmez. Durum çubuğu: RTF ve gecikme. |
| 0:20–0:50 | 63 Hz ve 8 kHz kaydırıcılarını yavaşça +6 dB'ye getir, sonra "Rock" preseti | Biquad kaskadı. Eğri anında güncellenir, yumuşatma sayesinde tıkırtı yok. |
| 0:50–1:15 | Correction aç/kapa (Rock veya ±12'ye yakın bir ayar) | Bantlar arası etkileşim, eğrideki fark; noktalar kaydırıcı değerleri. |
| 1:15–1:35 | A/B düğmesi birkaç kez | Orijinal ve işlenmiş ses karşılaştırması. |
| 1:35–2:05 | Vokal parçası, "Concert Hall", sonra RT60'ı 1 s → 3 s | Schroeder reverb, RT60 = 60 dB sönüm süresi. |
| 2:05–2:30 | "Guitar Crunch" (distortion + echo), drive'ı artır | tanh yumuşak kırpma, echo tekrarları feedback ile azalıyor. |
| 2:30–2:50 | Flanger aç (rate 0.25 Hz), sonra chorus | LFO ile gezen çentikler (jet sesi) ve chorus'un "kalınlık" etkisi. |
| 2:50–3:00 | Blok boyutu 128 → 1024, durum çubuğu | Blok boyutu ↔ gecikme ↔ işlemci yükü dengesi. |

Yedek plan: ses kartı sorun çıkarırsa `offline.py` ile önceden işlenmiş dosyaları çalın, grafikleri gösterin.
