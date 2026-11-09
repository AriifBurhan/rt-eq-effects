# Real-Time Graphic Equalizer and Audio Effects Processor

Gerçek zamanlı çalışan 10 bantlı grafik ekolayzer ve ses efektleri işlemcisi (EE dönem projesi).

Bu dosya projenin **ortak sözleşmesidir**. İki kişi ve iki ayrı Claude Code oturumu aynı kurallarla kod yazsın diye hazırlandı. Buradaki kurallar değişecekse önce iki kişi anlaşır, sonra README güncellenir, en son kod değişir.

---

## 1. Ekip ve sorumluluklar

| | Kişi 1 | Kişi 2 |
| --- | --- | --- |
| İsim | ____________ | ____________ |
| Ana konu | Ekolayzer + gerçek zamanlı altyapı | Efektler + arayüz (GUI) |
| Yazdığı dosyalar | `dsp/common.py`, `dsp/eq.py`, `dsp/eq_fir.py`, `dsp/output.py`, `dsp/chain.py`, `realtime/engine.py`, `offline.py`, `analysis/eq_accuracy.py`, `analysis/latency.py`, `tests/conftest.py`, `tests/test_contract.py` | `dsp/effects/*.py`, `gui/app.py`, `presets/presets.json`, `analysis/effects_ir.py`, `tests/test_effects.py` |
| Ortak | `README.md`, `CLAUDE.md`, `analysis/plot_style.py`, `tests/signals.py`, rapor, sunum | |

**Kural:** Kimse diğerinin dosyasını değiştirmez. Değişiklik gerekiyorsa diğerine söylenir. `dsp/common.py` ortak çekirdektir. Kişi 1 bu dosyayı ilk gün aşağıdaki haliyle oluşturur, sonra iki kişi anlaşmadan değiştirilmez.

---

## 2. Ortam

- **Python 3.11+** (ikiniz de aynı ana sürümü kullanın)
- Kütüphaneler (`requirements.txt`):
  ```
  numpy
  scipy
  sounddevice
  soundfile
  matplotlib
  pytest
  ```
- GUI: `tkinter` (Python ile birlikte gelir) + matplotlib (canlı spektrum için)
- Kurulum:
  ```bash
  python -m venv .venv
  source .venv/bin/activate      # Windows: .venv\Scripts\activate
  pip install -r requirements.txt
  ```

---

## 3. Klasör yapısı

```
rt-eq-effects/
├── README.md              # bu dosya (ortak sözleşme)
├── CLAUDE.md              # Claude Code'un her oturumda okuduğu kurallar
├── requirements.txt
├── main.py                # GUI'yi başlatır (Kişi 2)
├── offline.py             # dosya → dosya işleme, blok blok (Kişi 1)
├── dsp/
│   ├── __init__.py
│   ├── common.py          # sabitler, ParamSpec, ParamSmoother, Processor (ORTAK)
│   ├── eq.py              # GraphicEQ, IIR biquad (Kişi 1)
│   ├── eq_fir.py          # FIR ekolayzer, sadece offline karşılaştırma (Kişi 1)
│   ├── output.py          # OutputStage: çıkış kazancı + limiter (Kişi 1)
│   ├── chain.py           # ProcessingChain (Kişi 1)
│   └── effects/
│       ├── __init__.py
│       ├── distortion.py  # Distortion (Kişi 2)
│       ├── modulation.py  # Chorus, Flanger (Kişi 2)
│       ├── echo.py        # Echo (Kişi 2)
│       └── reverb.py      # SchroederReverb (Kişi 2)
├── realtime/
│   └── engine.py          # AudioEngine: sounddevice akışı (Kişi 1)
├── gui/
│   └── app.py             # tkinter arayüzü (Kişi 2)
├── presets/
│   └── presets.json       # hazır ayarlar (Kişi 2)
├── analysis/
│   ├── plot_style.py      # ortak grafik stili (ORTAK)
│   ├── eq_accuracy.py     # Kişi 1
│   ├── latency.py         # Kişi 1
│   └── effects_ir.py      # Kişi 2
├── tests/
│   ├── signals.py         # ortak test sinyalleri (ORTAK)
│   ├── conftest.py        # Kişi 1
│   ├── test_contract.py   # her işlemciye uygulanan sözleşme testleri (Kişi 1)
│   └── test_effects.py    # efektlere özgü testler (Kişi 2)
├── audio/                 # test müzikleri (git'e eklenmez, Drive'dan paylaşılır)
└── results/figures/       # rapor grafikleri (PNG)
```

---

## 4. Ses formatı (değişmez kurallar)

| Kural | Değer |
| --- | --- |
| Örnekleme hızı | `FS = 44100` Hz |
| Varsayılan blok boyutu | `BLOCK_SIZE = 512` örnek (≈ 11.6 ms). Kod **her N ≥ 1** için çalışmalı |
| Kanal sayısı | `N_CHANNELS = 2` (stereo). Kanallar birbirinden bağımsız işlenir |
| Blok şekli | `numpy.ndarray`, şekil `(N, C)`, yani satır = örnek, sütun = kanal |
| Veri tipi | Giriş/çıkış `float32`. İçeride `float64` kullanılabilir. Çıkış yine `float32` |
| Değer aralığı | −1.0 … +1.0 (0 dBFS = 1.0) |
| Mono dosya | Okunurken 2 kanala kopyalanır (`offline.py` ve `engine.py` bunu yapar) |

---

## 5. İşlemci sözleşmesi

Her modül (`GraphicEQ`, `Echo`, `SchroederReverb`, …) `dsp/common.py` içindeki `Processor` sınıfından türetilir ve şu kurallara uyar:

1. `__init__(self, fs=FS, n_channels=N_CHANNELS)`: Önce `super().__init__(fs, n_channels)`, sonra iç durum kurulur, en sonda `self.reset()` çağrılır.
2. `param_specs()` (classmethod): Modülün bütün parametrelerini `ParamSpec` listesi olarak döndürür. **GUI kaydırıcıları buradan otomatik oluşturur.** Yani GUI, efektlerin içini bilmek zorunda değildir.
3. `set_param(name, value)`: Base sınıfta hazırdır. Değeri sınırlar, kaydeder ve `on_param_change` metodunu çağırır.
4. `on_param_change(name, value)`: **Sadece** hedef değerleri günceller (smoother hedefi, `self._dirty = True` gibi). Ağır hesap (katsayı hesaplama vb.) burada **yapılmaz**. Bu metot GUI thread'inden çağrılır.
5. `reset()`: Tüm iç durumu sıfırlar: filtre durumları, gecikme hatları, LFO fazı. Smoother'lar mevcut parametre değerine oturtulur.
6. `_process(x) -> y`: Bir bloğu işler. Şu kurallara uyar:
   - Girişi **yerinde değiştirmez** (`x` salt okunur kabul edilir)
   - Aynı şekilde `(N, C)` `float32` döndürür
   - `print`, dosya okuma/yazma, `sleep` veya kilit (lock) kullanmaz. Bu fonksiyon ses thread'inde çalışır.
   - Mümkün olduğunca vektörize çalışır. Örnek başına Python döngüsü sadece geri beslemeli gecikme hatlarında kabul edilir. Gerekirse `scipy.signal.lfilter` / `sosfilt` kullanılır.
   - `_dirty` bayrağı varsa katsayılar blok başında yeniden hesaplanır.
7. **Blok eşdeğerliği:** Aynı sinyali tek seferde işlemek ile 64, 512, 1000 gibi farklı boyutlarda bloklara bölüp işlemek **aynı sonucu** vermeli (fark < 1e-5). `tests/test_contract.py` bunu her işlemci için otomatik kontrol eder. Bu test geçiyorsa modül gerçek zamanlı zincire sorunsuz girer.
8. `bypass = True` ise `process` girişi aynen döndürür (base sınıf halleder).

### Parametre birimleri ve isimleri

| Tür | Birim | İsim kalıbı | Örnek |
| --- | --- | --- | --- |
| Kazanç | dB | `*_db` | `band_3_gain_db`, `drive_db` |
| Zaman | ms (reverb süresi için s) | `*_ms`, `*_s` | `delay_ms`, `rt60_s` |
| Frekans | Hz | `*_hz` | `rate_hz`, `tone_hz` |
| Oran | 0–1 | `mix`, `feedback` | `mix = 0.3` |
| Aç/kapa | 0 veya 1 | düz isim | `correction = 1` |

Parametrelere zincir üzerinden **`"modül.parametre"`** yolu ile erişilir: `chain.set_param("eq.band_3_gain_db", 6.0)`, `chain.set_param("echo.bypass", 1)`.

---

## 6. Ortak çekirdek: `dsp/common.py`

Kişi 1 bu dosyayı **ilk gün aynen** oluşturur ve push eder. Kişi 2 bunu çektikten sonra işe başlar.

```python
"""Shared core: constants, parameter specs, smoothing and the Processor base class.
Changing this file requires agreement of both team members."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FS = 44100
BLOCK_SIZE = 512
N_CHANNELS = 2
DTYPE = np.float32


def db_to_lin(db):
    return 10.0 ** (np.asarray(db, dtype=np.float64) / 20.0)


def lin_to_db(x, floor_db: float = -120.0):
    return np.maximum(20.0 * np.log10(np.maximum(np.abs(x), 1e-12)), floor_db)


@dataclass(frozen=True)
class ParamSpec:
    name: str
    minimum: float
    maximum: float
    default: float
    unit: str = ""   # "dB", "ms", "s", "Hz" or ""
    label: str = ""  # text shown in the GUI


class ParamSmoother:
    """One-pole parameter smoothing that gives identical results for any block split."""

    def __init__(self, value: float, fs: int = FS, time_ms: float = 20.0):
        self.coef = float(np.exp(-1.0 / (fs * time_ms / 1000.0)))
        self.current = float(value)
        self.target = float(value)

    def set_target(self, value: float) -> None:
        self.target = float(value)

    def reset(self, value: float) -> None:
        self.current = float(value)
        self.target = float(value)

    def next_block(self, n: int) -> np.ndarray:
        """Return n smoothed values (float64) and advance the state."""
        k = np.arange(1, n + 1, dtype=np.float64)
        ramp = self.target + (self.current - self.target) * self.coef ** k
        self.current = float(ramp[-1])
        return ramp

    @property
    def settled(self) -> bool:
        return abs(self.current - self.target) < 1e-9


class Processor:
    """Base class for every block-based DSP module."""

    name = "processor"

    def __init__(self, fs: int = FS, n_channels: int = N_CHANNELS):
        self.fs = fs
        self.n_channels = n_channels
        self.bypass = False
        self._specs = {s.name: s for s in self.param_specs()}
        self._params = {s.name: float(s.default) for s in self.param_specs()}

    @classmethod
    def param_specs(cls) -> list[ParamSpec]:
        return []

    def set_param(self, name: str, value: float) -> None:
        if name == "bypass":
            self.bypass = bool(value)
            return
        spec = self._specs[name]  # unknown name -> KeyError on purpose
        value = float(np.clip(value, spec.minimum, spec.maximum))
        self._params[name] = value
        self.on_param_change(name, value)

    def get_param(self, name: str) -> float:
        return self._params[name]

    def on_param_change(self, name: str, value: float) -> None:
        """Called from the GUI thread: only update targets / set flags here."""

    def reset(self) -> None:
        """Clear all internal state (filter states, delay lines, LFO phase)."""

    def process(self, x: np.ndarray) -> np.ndarray:
        if self.bypass:
            return x
        y = self._process(x)
        return np.asarray(y, dtype=DTYPE)

    def _process(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError
```

---

## 7. İşlem zinciri

```
Giriş (dosya / mikrofon)
  → eq (GraphicEQ)
  → distortion → chorus → flanger → echo → reverb
  → output (OutputStage: kazanç + limiter, tavan −1 dBFS)
  → Ses kartı / çıkış dosyası
```

`dsp/chain.py`:

```python
class ProcessingChain:
    ORDER = ["eq", "distortion", "chorus", "flanger", "echo", "reverb", "output"]

    def __init__(self, fs=FS, n_channels=N_CHANNELS): ...      # bütün modülleri oluşturur
    def process(self, x) -> np.ndarray: ...                    # ORDER sırasıyla
    def set_param(self, path: str, value: float) -> None: ...  # "echo.mix"
    def get_param(self, path: str) -> float: ...
    def param_specs(self) -> dict[str, list[ParamSpec]]: ...   # GUI bunu okur
    def load_preset(self, values: dict[str, float]) -> None: ...
    def reset(self) -> None: ...
```

Varsayılan durumda efektler (`distortion`, `chorus`, `flanger`, `echo`, `reverb`) **bypass**'tadır. Ekolayzerin bütün bantları 0 dB'dir. Yani varsayılan zincir sesi değiştirmez.

**Seviye kuralı:** Ekolayzer +12 dB'ye kadar yükseltebilir. Sesin 1.0'ı aşmasını sadece `output` modülündeki limiter engeller. Hiçbir modül kendi içinde kırpma (clip) yapmaz. Tek istisna distortion, çünkü kırpma onun işi.

---

## 8. Modül özellikleri ve parametreleri

### Kişi 1

**`GraphicEQ`** (`name = "eq"`): 10 bant, oktav aralıklı, RBJ "Audio EQ Cookbook" peaking biquad kaskadı, `scipy.signal.sosfilt` + kanal başına `zi` durumu.
- Merkez frekansları: 31.25, 62.5, 125, 250, 500, 1000, 2000, 4000, 8000, 16000 Hz
- `band_0_gain_db` … `band_9_gain_db`: −12 … +12 dB, varsayılan 0
- `q`: 0.5 … 4.0, varsayılan 1.41
- `correction`: 0/1, varsayılan 1. Bantlar arası etkileşim düzeltmesi açık/kapalı.
- Kazançlar smoother ile yumuşatılır. Katsayılar, değişen kazançlar için blok başında yeniden hesaplanır.
- Ekstra metot: `frequency_response(freqs) -> dB`. Analiz ve GUI'deki eğri için kullanılır.

**`FIRGraphicEQ`** (`dsp/eq_fir.py`): Aynı hedef yanıt, doğrusal fazlı FIR. Sadece offline karşılaştırma içindir, zincirde yer almaz.

**`OutputStage`** (`name = "output"`):
- `gain_db`: −24 … +12, varsayılan 0
- `limiter`: 0/1, varsayılan 1. Tavan −1 dBFS, look-ahead yok, hızlı atak / yavaş bırakma.

### Kişi 2

**`Distortion`** (`name = "distortion"`): `tanh` yumuşak kırpma + ton filtresi (1. derece alçak geçiren).
- `drive_db` 0 … 40 (12) · `tone_hz` 500 … 12000 (4000) · `mix` 0 … 1 (1.0) · `level_db` −24 … 0 (−6)

**`Chorus`** (`name = "chorus"`): LFO ile modüle edilen gecikme, kesirli gecikme için doğrusal interpolasyon.
- `rate_hz` 0.1 … 3 (0.8) · `depth_ms` 0.5 … 10 (3) · `delay_ms` 10 … 30 (20) · `mix` 0 … 1 (0.5)

**`Flanger`** (`name = "flanger"`):
- `rate_hz` 0.05 … 5 (0.25) · `depth_ms` 0.1 … 5 (2) · `delay_ms` 0.5 … 5 (1) · `feedback` −0.9 … 0.9 (0.5) · `mix` 0 … 1 (0.5)

**`Echo`** (`name = "echo"`): Dairesel tampon (circular buffer), geri beslemeli gecikme. Maksimum gecikme 2000 ms.
- `delay_ms` 1 … 2000 (350) · `feedback` 0 … 0.9 (0.35) · `mix` 0 … 1 (0.3)

**`SchroederReverb`** (`name = "reverb"`): 4 paralel comb + 2 seri all-pass filtre. Comb kazançları RT60'tan hesaplanır: `g = 10^(-3·d/(fs·RT60))`.
- `rt60_s` 0.2 … 5 (1.5) · `damping` 0 … 1 (0.3) · `mix` 0 … 1 (0.25)

**LFO kuralı:** LFO fazı örnek sayacından hesaplanır. Rastgelelik ve sistem saati kullanılmaz. Böylece blok eşdeğerliği testi geçer.

---

## 9. Gerçek zamanlı motor (`realtime/engine.py`)

```python
class AudioEngine:
    def __init__(self, chain, fs=FS, block_size=BLOCK_SIZE): ...
    def start_file(self, path: str, loop: bool = True): ...  # dosyadan çal
    def start_input(self, device=None): ...                   # mikrofon/enstrüman girişi
    def stop(self): ...
    def stats(self) -> dict: ...  # {"rtf": ..., "underruns": ..., "latency_ms": ...}
    last_output_block: np.ndarray  # GUI'deki canlı spektrum bunu okur
```

- `sounddevice` callback'i içinde sadece `chain.process` çağrılır ve süre ölçülür.
- **RTF (real-time factor)** = blok işleme süresi / blok süresi. RTF < 1 ise sistem yetişiyor demektir. Hedef: ortalama < 0.3.
- **Underrun** = `status.output_underflow` sayısı.
- **Latency** = `stream.latency` (cihaz) + `block_size / fs`.

---

## 10. Hazır ayarlar (`presets/presets.json`)

```json
{
  "Flat": {},
  "Rock": {"eq.band_1_gain_db": 4, "eq.band_2_gain_db": 3, "eq.band_7_gain_db": 3, "eq.band_8_gain_db": 4},
  "Vocal": {"eq.band_4_gain_db": 2, "eq.band_5_gain_db": 4, "eq.band_6_gain_db": 3, "eq.band_1_gain_db": -3},
  "Concert Hall": {"reverb.bypass": 0, "reverb.rt60_s": 2.5, "reverb.mix": 0.3}
}
```

Anahtarlar `"modül.parametre"` yoludur. Bir preset yüklenmeden önce `load_preset` bütün parametreleri varsayılan değerlerine döndürür.

---

## 11. Testler

```bash
pytest -q
```

- `tests/signals.py` (ortak): `impulse(n)`, `sine(freq, dur)`, `sweep(f0=20, f1=20000, dur=5)`, `white_noise(dur, seed=0)`, `stereo(x)`. Hepsi deterministik ve `float32` döner.
- `tests/test_contract.py` (Kişi 1): `ALL_PROCESSORS` listesindeki **her** sınıf için:
  - çıkış şekli ve tipi `(N, C)` / `float32` mı
  - giriş yerinde değişmiyor mu
  - sessizlik girince sonlu çıkış veriyor mu (NaN/inf yok)
  - bypass girişi aynen döndürüyor mu
  - **blok eşdeğerliği** (bölüm 5, madde 7)
  - `param_specs` içindeki her parametre min/max değerlerinde hatasız çalışıyor mu
- `tests/test_effects.py` (Kişi 2): Efektlere özgü testler. Örneğin echo'nun impuls yanıtında ilk tekrar `delay_ms` noktasında mı, reverb kuyruğu RT60'a uyuyor mu.

**Yeni bir işlemci yazan kişi, sınıfını `tests/conftest.py` içindeki `ALL_PROCESSORS` listesine ekler.** `main` dalında `pytest` her zaman geçmelidir.

---

## 12. Git çalışma düzeni

- Depo: GitHub'da tek bir depo, `main` dalı korunur.
- Dal isimleri: `kisi1/eq`, `kisi1/engine`, `kisi2/echo`, `kisi2/gui` …
- Bir iş bitince: `pytest` → commit → push → Pull Request → diğer kişi kısaca bakar → merge.
- Commit mesajları kısa ve İngilizce olsun: `eq: add band interaction correction`
- `audio/`, `.venv/`, `__pycache__/` `.gitignore`'a eklenir. Test müzikleri Drive'dan paylaşılır. İkiniz de **aynı 3 parçayı** kullanın.
- Her hafta en az bir kez `main` birleştirilir ve zincir birlikte dinlenir.

---

## 13. Grafik ve rapor kuralları

- Bütün grafikler `analysis/plot_style.py` içindeki `apply_style()` ile çizilir: aynı font, boyut ve renkler.
- Frekans ekseni logaritmik, 20 Hz – 20 kHz, etiket `Frequency (Hz)`. Genlik ekseni etiketi `Magnitude (dB)`.
- Kayıt: `results/figures/<konu>_<açıklama>.png`, 300 dpi.
- Ortak terimler: **block size** ("buffer size" değil), **latency**, **real-time factor (RTF)**, **underrun**, **band interaction**.

---

## 14. Yapay zekâ (Claude Code) ile çalışma kuralları

- Claude Code her oturumda `CLAUDE.md` dosyasını otomatik okur. O dosya da bu README'ye yönlendirir.
- Claude'a **sadece kendi dosyalarınızı** yazdırın. Ortak dosyalarda değişiklik gerekiyorsa önce ekip arkadaşınıza sorun.
- Claude bu sözleşmeyle çelişen bir şey önerirse (farklı blok şekli, farklı parametre birimi vb.) kabul etmeyin. README'yi hatırlatın.
- Claude'un yazdığı her modülü anladığınızdan emin olun. Sunumda "bunu nasıl yaptınız?" diye sorulacak. Claude'a "bu kodu bana adım adım açıkla" demekten çekinmeyin.
