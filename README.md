# Dashboard BI: Retensi Pelanggan dan Pendapatan (Online Retail II)

Proyek akhir mata kuliah Business Intelligence. Sistem BI end-to-end berbasis dataset transaksi e-commerce: data mentah dibersihkan dan diprofilkan, dimodelkan ke star schema lewat proses ETL, dianalisis dengan RFM, churn, dan LTV, lalu ditampilkan di dashboard interaktif.

**Dashboard (live):** https://business-intelligence-cwp8hxqtgaqnxwvd3eppka.streamlit.app/

## Tujuan bisnis

Sebuah toko online ingin meningkatkan pendapatan dengan mempertahankan pelanggan yang sudah ada dan mengenali pelanggan paling bernilai, bukan hanya mencari pelanggan baru.

## Dataset

[Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (UCI Machine Learning Repository, lisensi CC BY 4.0). Transaksi toko online gift-ware berbasis di Inggris, 1 Desember 2009 sampai 9 Desember 2011, sekitar 1,07 juta baris.

File mentah tidak disimpan di repo ini karena ukurannya besar. Unduh dari tautan di atas, lalu taruh di `data/raw/online_retail_II.xlsx` kalau ingin menjalankan ulang seluruh alur.

## KPI

| Kode | KPI | Polaritas |
|---|---|---|
| KPI-FIN-01 | Pertumbuhan pendapatan bulanan (MoM) | Higher is better |
| KPI-FIN-02 | Average Order Value (AOV) | Higher is better |
| KPI-CUS-01 | Repeat Purchase Rate | Higher is better |
| KPI-CUS-02 | Churn Rate (tidak aktif lebih dari 90 hari) | Lower is better |
| KPI-CUS-03 | Kontribusi segmen Champions terhadap pendapatan | Higher is better |

Ambang RAG (hijau, kuning, merah) dan data lineage ada di tab **KPI Definition Sheet** pada dashboard.

## Alur pengolahan data

```
Excel mentah --(01)--> data bersih --(02)--> star schema --(03)--> RFM, churn, LTV, KPI --> app.py
```

| Skrip | Fungsi | Output |
|---|---|---|
| `sc/01_profiling_cleaning.py` | Profiling kualitas data dan cleansing | `data/processed/` |
| `sc/02_etl_star_schema.py` | ETL ke star schema (Fact_Sales, Dim_Date, Dim_Customer, Dim_Product, Dim_Country) | `data/warehouse/` |
| `sc/03_analysis.py` | RFM, churn, LTV, ringkasan KPI | `data/analysis/` |
| `app.py` | Dashboard Streamlit | n/a |

## Struktur repo

```
.
├── app.py                  # dashboard Streamlit
├── requirements.txt
├── sc/                     # skrip pengolahan data (01, 02, 03)
└── data/
    ├── warehouse/          # star schema (parquet)
    └── analysis/           # hasil RFM, KPI, tren bulanan
```

Folder `data/raw/` dan `data/processed/` tidak ikut di repo (lihat `.gitignore`).

## Menjalankan dashboard

```bash
pip install -r requirements.txt
streamlit run app.py
```

Dashboard membaca langsung `data/warehouse/` dan `data/analysis/` yang sudah ada di repo, jadi tidak perlu menjalankan skrip pengolahan dulu.

## Menjalankan ulang seluruh alur (opsional)

Dari folder utama repo, setelah file mentah ditaruh di `data/raw/`:

```bash
pip install pandas openpyxl pyarrow
python3 sc/01_profiling_cleaning.py
python3 sc/02_etl_star_schema.py
python3 sc/03_analysis.py
```

## Hasil utama

- Champions hanya sekitar 24% pelanggan tetapi menyumbang sekitar 60% total pendapatan.
- Segmen At Risk (pelanggan bernilai tinggi yang lama tidak membeli) adalah target utama kampanye win-back.
- Churn bergantung pada definisi: 50,7% (90 hari), 40,6% (180 hari), 32,6% (270 hari).
- Lonjakan September sampai November mencerminkan musim belanja akhir tahun.


## Sumber

Chen, D. (2019). Online Retail II [Dataset]. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/502/online+retail+ii
