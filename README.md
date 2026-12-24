# 📊 US Stock Multi-Agent Analyzer v1

Multi-agent AI system untuk analisa saham US, powered by **Claude (Anthropic)**.

## 🤖 Agent Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   DATA LAYER                            │
│         yfinance + pandas_ta + NewsAPI                  │
└────────────────────┬────────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────────┐
│              ANALYST TEAM (Parallel)                    │
│  📈 Fundamental  📉 Technical  📰 News  💬 Sentiment    │
└────────────────────┬────────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────────┐
│               RESEARCHER DEBATE                         │
│         🐂 Bull Researcher ↔ 🐻 Bear Researcher         │
└────────────────────┬────────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────────┐
│              ⚖️ RISK JUDGE (Final Decision)              │
│    BUY/HOLD/SELL + Entry Plan + Stop Loss + Targets     │
└─────────────────────────────────────────────────────────┘
```

## 🩺 Fundamental Health Monitor & 🛒 Sinyal DCA

Untuk portofolio jangka panjang (10+ tahun). Halaman **Portfolio** menampilkan:

- **Health check 11 indikator** per saham (`health.py`): pertumbuhan revenue, perlambatan growth,
  gross & operating margin vs historis, FCF, laba bersih, dilusi saham, utang/cash runway,
  interest coverage, piutang vs revenue, dan revisi estimasi EPS analis.
  Status: 🟢 Sehat · 🟡 Waspada · 🟠 Waspada berat (≥ 3 tanda 🟡) · 🔴 Fundamental Rusak
  (minimal satu cek 🔴 — tinjau ulang tesis). Tombol 🔄 Refresh data mengabaikan cache 6 jam.
- **Fase perusahaan otomatis**: 🚀 *Fase Growth* (FCF/laba negatif tapi revenue tumbuh ≥ 20%) dinilai
  dari kecukupan growth (≥ 25% YoY sehat, < 15% merah), ekspektasi growth analis, tren cash burn &
  kerugian (harus mengecil), dilusi (batas 5%/10%) dan cash runway — bukan dihukum karena FCF negatif.
  🏛️ *Mapan* dinilai dengan standar profitabilitas biasa; 🐢 *Rugi, growth lambat* (rugi & growth < 20%)
  dinilai dengan standar mapan sehingga FCF/laba negatif dihitung sebagai kelemahan.
- **WMA Scanner** juga menampilkan kolom Health, Sinyal DCA, Fase & Isu Fundamental, filter ⑤ Fundamental
  Health, dan peringatan *value trap* untuk saham di entry zone yang fundamentalnya rusak. Kolom DCF
  (Posisi DCF, Upside ke DCF Moderat, DCF Bear/Moderat/Bull, Implied Growth) dan filter ⑥ Valuasi DCF
  (Harga ≤ DCF Moderat / ≤ DCF Bull).
- **Sinyal DCA**: menggabungkan kesehatan fundamental dengan penurunan harga
  (drawdown dari high 52 minggu, posisi vs MA200, return 1 bulan).
  🟢🟢 DCA Agresif · 🟢 Zona DCA · 🟡 DCA hati-hati · ⚪ DCA rutin · ⛔ Stop DCA.
- **Cek siklus & valuasi** (ala Buffett, *laba normal*): dari laporan 10-K SEC hingga 10 tahun,
  laba normal = revenue TTM × median margin bersih. Jika margin operasi jauh di atas median 10 tahun
  dan laba operasi pernah anjlok ≥ 40% (bisnis bersiklus), atau P/E laba normal > 35×, sinyal DCA
  dibatasi maksimal 🟢 Zona DCA (⚪ DCA rutin jika > 50× atau puncak siklus + mahal). Cek ini tidak
  mengubah status fundamental, dan tidak dipakai untuk fase growth.
- **DCF berbasis revenue, 3 skenario** (`valuation.py`) untuk semua saham — termasuk fase growth dan
  perusahaan yang SBC-nya > laba. Setiap asumsi punya sumber & alasan yang ditampilkan:
  - *Revenue*: estimasi analis tahun fiskal ini & depan (bear = terendah, moderat = rata-rata,
    bull = tertinggi), lalu melambat lurus ke 3% di tahun 10 (tanpa estimasi: CAGR 5 th).
  - *Margin operasi* (amortisasi akuisisi ditambahkan kembali, SBC tetap biaya): dari TTM menuju target —
    bear = median 10 th, moderat = TTM (setengah jalan ke median bila di puncak siklus, pulih ke median
    bila di bawahnya), bull = terbaik dari TTM/tahun terbaik/acuan sektor (+5 pp jika revenue tumbuh
    > 20%/th). Perusahaan rugi memakai acuan margin sektor dan diberi label *spekulatif*.
  - *Investasi untuk tumbuh*: histori capex − depresiasi + modal kerja per $ tambahan revenue.
  - *Diskonto*: Treasury 10 th + beta (disesuaikan ke 1) × 5%, dibatasi 7,5–13%.
  - *Reverse DCF*: growth revenue 5 th yang sudah tercermin di harga pada margin moderat.
  Harga > DCF moderat → sinyal DCA maksimal Zona DCA; > DCF bull → maksimal DCA rutin
  (tidak berlaku untuk saham spekulatif).
- **Halaman analisis satu saham** punya bagian *💰 Valuasi DCF*: kotak nilai, grafik posisi harga,
  tabel asumsi per skenario + daftar alasannya, tabel sensitivitas growth revenue × margin, dan data
  yang dipakai. Hasil DCF ikut menjadi konteks agen AI.

- **Harga vs EPS 5 tahun** (`eps.py`): satu grafik % kenaikan harga vs % kenaikan EPS
  disetahunkan dari titik awal yang sama (kuartal pertama dengan EPS positif), plus P/E awal vs
  sekarang. Jika EPS belum pernah positif, otomatis tampil dua panel dalam $. EPS triwulan diambil dari **SEC EDGAR** (diluted GAAP EPS dari 10-Q/10-K,
  Q4 = FY − Q1..Q3, disesuaikan stock split), cadangan: riwayat EPS Yahoo. Pilihan TTM (4 kuartal)
  atau run-rate (kuartal × 4). Disarankan: set `SEC_USER_AGENT` di Secrets dengan format SEC
  `"Nama email@anda.com"`; alasan jika SEC tidak dipakai ditampilkan di bawah grafik.

Holdings diatur di `portfolio.py`.

### Alert email mingguan otomatis
Workflow `.github/workflows/health-alert.yml` menjalankan `health_alert.py` setiap Senin pagi WIB
dan mengirim ringkasan ke email. Tambahkan di GitHub → Settings → Secrets and variables → Actions:
`SMTP_USER`, `SMTP_PASS` (Gmail App Password), dan opsional `ALERT_TO`.
Jalankan manual: `python health_alert.py --dry-run`.

Tes: `python -m pytest tests`

## 🚀 Deploy ke Streamlit Cloud

### 1. Upload ke GitHub
```bash
# Buat repo baru di GitHub, lalu:
git init
git add .
git commit -m "US Stock Analyzer v1"
git remote add origin https://github.com/USERNAME/us-stock-analyzer.git
git push -u origin main
```

### 2. Deploy di Streamlit Cloud
1. Buka [share.streamlit.io](https://share.streamlit.io)
2. Connect GitHub repo
3. Set `app.py` sebagai main file
4. Di **Secrets**, tambahkan:
   ```toml
   ANTHROPIC_API_KEY = "sk-ant-..."
   ```

### 3. Jalankan Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## 📦 Tech Stack
- **Frontend**: Streamlit
- **AI**: Claude Sonnet 5.6 (`claude-sonnet-5-6`) via Anthropic API — adaptive thinking, effort low (judge: medium), refusal fallback otomatis
- **Market Data**: yfinance
- **Technical Analysis**: pandas_ta
- **Charts**: Plotly

## 🔮 Roadmap v2+
- [ ] Memory system (simpan & review keputusan lama)
- [ ] Portfolio scan (analisa semua watchlist sekaligus)
- [ ] Earnings calendar integration
- [ ] PDF export report
- [ ] IDX stocks support
- [ ] Macro context (Fed, DXY, VIX)

## ⚠️ Disclaimer
For educational purposes only. Not financial advice.
