# Windows uygulaması (RT-EQ.exe)

Proje, PyInstaller ile çift tıklanarak açılan bir Windows uygulamasına paketlenir. Karşı bilgisayarda Python kurulu olması gerekmez.

## Hazır uygulamayı indirmek

1. GitHub'da depo → **Actions** → **Windows build** → en son başarılı (yeşil) çalıştırma.
2. Sayfanın altındaki **Artifacts** bölümünden **RT-EQ-windows**'u indir ve zip'i aç.
3. `RT-EQ\RT-EQ.exe`'ye çift tıkla. `_internal` klasörü exe'nin yanında kalmalı; klasörü bütün olarak taşı.

İlk açılışta Windows SmartScreen "Windows bilgisayarınızı korudu" diyebilir. Bunun sebebi exe'nin imzasız olması: **Daha fazla bilgi → Yine de çalıştır**.

Masaüstü kısayolu: `RT-EQ.exe`'ye sağ tık → **Diğer seçenekleri göster → Gönder → Masaüstü (kısayol oluştur)**.

## Kendi bilgisayarında derlemek

`packaging\build_windows.bat` dosyasına çift tıkla. Sanal ortamı kurar, exe'yi derler ve paketlenmiş uygulamayı test eder. Sonuç: `dist\RT-EQ\RT-EQ.exe`.

## Sorun olursa

- Açılışta hata olursa bir pencerede gösterilir ve `%LOCALAPPDATA%\RT-EQ\error.log` dosyasına yazılır.
- Uyarılar ve ses thread'indeki hatalar `%LOCALAPPDATA%\RT-EQ\output.log` dosyasına yazılır.
- Paketin bütün parçalarını denetlemek için: `RT-EQ.exe --selftest sonuc.txt`. Bu komut kütüphaneleri, ses DLL'lerini (PortAudio, libsndfile), presetleri, işlem zincirini ve arayüzü kontrol eder.

## Dosyalar

| Dosya | Görevi |
|---|---|
| `launcher.py` | exe'nin giriş noktası: arayüzü açar, hata penceresi ve log, `--selftest` |
| `rt_eq.spec` | PyInstaller tarifi: hangi dosya ve modüllerin pakete gireceği, ikon, konsolsuz pencere |
| `build_windows.bat` | Yerel derleme |
| `make_icon.py`, `icon.ico` | Uygulama ikonu |
| `../.github/workflows/build-windows.yml` | Her push'ta GitHub'ın Windows makinesinde test, derleme, self-test ve indirilebilir zip |

Not: `dsp/chain.py` efekt modüllerini isimle yüklediği için PyInstaller onları kendisi bulamaz. `rt_eq.spec` bu listeyi `MODULE_CLASSES`'tan alır; zincire yeni bir modül eklenince ayrıca bir şey yapmak gerekmez.
