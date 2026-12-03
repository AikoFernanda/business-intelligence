# %% [markdown]
# # 01 - Profiling dan Cleaning: Online Retail II
# Tujuan: memuat data mentah, mengukur kualitas data per dimensi, membersihkan,
# lalu menyimpan hasil bersih untuk tahap star schema/ETL dan dashboard.
#
# Cara pakai: buka di VS Code (cell dipisah `# %%`) atau Jupyter (File > Import),
# atau salin ke notebook .ipynb. Ubah RAW_PATH sesuai lokasi file di laptopmu.
#
# Install: pip install pandas openpyxl pyarrow

# %%
from pathlib import Path
import pandas as pd
import numpy as np

RAW_PATH = Path("data/raw/online_retail_II.xlsx")   # ganti sesuai nama file kalian
CACHE_PATH = Path("data/raw/online_retail_II_raw.parquet")  # cache supaya tidak baca Excel berulang
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SNAPSHOT_DATE = pd.Timestamp("2011-12-10")  # data berakhir 9 Des 2011

# %% [markdown]
# ## 1. Load data (dua sheet digabung, lalu di-cache)

# %%
if CACHE_PATH.exists():
    raw = pd.read_parquet(CACHE_PATH)
else:
    sheets = pd.read_excel(RAW_PATH, sheet_name=None)  # semua sheet sekaligus (lambat, sekali saja)
    print("Sheet ditemukan:", list(sheets.keys()))
    raw = pd.concat(sheets.values(), ignore_index=True)
    # Samakan nama kolom (versi UCI/Kaggle kadang beda nama)
    raw = raw.rename(columns={
        "Invoice": "InvoiceNo",
        "Price": "UnitPrice",
        "Customer ID": "CustomerID",
    })
    raw["InvoiceNo"] = raw["InvoiceNo"].astype(str)
    raw["StockCode"] = raw["StockCode"].astype(str)
    #  Description berisi tipe campuran (ada angka); paksa jadi string, NaN tetap NaN
    raw["Description"] = raw["Description"].astype("string")
    raw.to_parquet(CACHE_PATH, index=False)

df = raw.copy()
print(df.shape)
df.head()

# %% [markdown]
# ## 2. Profiling awal

# %%
print(df.dtypes)
print("\nRentang tanggal:", df["InvoiceDate"].min(), "->", df["InvoiceDate"].max())
df.describe(include="all").T

# %%
# Missing value per kolom (Completeness)
missing = pd.DataFrame({
    "n_missing": df.isna().sum(),
    "pct_missing": (df.isna().mean() * 100).round(2),
})
missing

# %%
# Temuan per dimensi kualitas data (angka ini masuk ke Bab 3 laporan)
n = len(df)
is_cancel = df["InvoiceNo"].str.upper().str.startswith("C")
non_product_codes = ["POST", "D", "DOT", "M", "BANK CHARGES", "AMAZONFEE",
                     "CRUK", "S", "B", "ADJUST", "ADJUST2", "TEST001", "TEST002"]
is_non_product = df["StockCode"].str.upper().isin(non_product_codes)

findings = pd.DataFrame([
    ("Completeness", "CustomerID kosong", df["CustomerID"].isna().sum()),
    ("Completeness", "Description kosong", df["Description"].isna().sum()),
    ("Uniqueness", "Baris duplikat penuh", df.duplicated().sum()),
    ("Validity", "Baris pembatalan (InvoiceNo berawalan C)", is_cancel.sum()),
    ("Validity", "Quantity <= 0", (df["Quantity"] <= 0).sum()),
    ("Validity", "UnitPrice <= 0", (df["UnitPrice"] <= 0).sum()),
    ("Validity", "StockCode non-produk (ongkir, biaya, dll.)", is_non_product.sum()),
    ("Consistency", "StockCode dengan >1 Description", (df.groupby("StockCode")["Description"].nunique() > 1).sum()),
    ("Accuracy", "Quantity > persentil 99,9 (outlier)", (df["Quantity"] > df["Quantity"].quantile(0.999)).sum()),
    ("Accuracy", "UnitPrice > persentil 99,9 (outlier)", (df["UnitPrice"] > df["UnitPrice"].quantile(0.999)).sum()),
], columns=["Dimensi", "Temuan", "Jumlah"])
findings["Persen_dari_total"] = (findings["Jumlah"] / n * 100).round(2)
findings

# %% [markdown]
# ## 3. Cleaning (setiap langkah dicatat jumlah barisnya)
# Keputusan ini wajib dijelaskan di laporan.
#
# 1. Pembatalan dipisah, tidak dibuang.
# 2. Baris UnitPrice <= 0 dan Quantity <= 0 (bukan pembatalan) dibuang.
# 3. StockCode non-produk dipisah dari analisis produk.
# 4. Duplikat penuh dihapus.
# 5. Baris tanpa CustomerID dipisah: tetap dipakai untuk total pendapatan, tidak untuk RFM/churn/LTV.

# %%
log = []
def step(name, frame):
    log.append({"langkah": name, "baris_tersisa": len(frame)})

work = df.copy()
step("Data mentah", work)

# Tipe data
work["InvoiceDate"] = pd.to_datetime(work["InvoiceDate"])
work["Description"] = work["Description"].str.strip().str.upper()
work["Country"] = work["Country"].str.strip()
work["CustomerID"] = work["CustomerID"].astype("Int64")  # tetap nullable
step("Standarisasi tipe dan teks", work)

# 1. Pisahkan pembatalan
cancel_mask = work["InvoiceNo"].str.upper().str.startswith("C")
df_cancel = work[cancel_mask].copy()
work = work[~cancel_mask]
step("Pisahkan pembatalan (disimpan terpisah)", work)

# 2. Buang harga/kuantitas tidak valid
work = work[(work["UnitPrice"] > 0) & (work["Quantity"] > 0)]
step("Buang UnitPrice <= 0 dan Quantity <= 0", work)

# 3. Buang StockCode non-produk
work = work[~work["StockCode"].str.upper().isin(non_product_codes)]
step("Buang StockCode non-produk", work)

# 4. Hapus duplikat penuh
work = work.drop_duplicates()
step("Hapus duplikat penuh", work)

# Kolom turunan
work["Revenue"] = work["Quantity"] * work["UnitPrice"]
work["InvoiceMonth"] = work["InvoiceDate"].dt.to_period("M").dt.to_timestamp()

# 5. Pisahkan berdasarkan CustomerID
df_sales_all = work.copy()                      # untuk total pendapatan
df_customer = work[work["CustomerID"].notna()].copy()  # untuk RFM/churn/LTV
step("Dengan CustomerID (untuk analisis pelanggan)", df_customer)

pd.DataFrame(log)

# %% [markdown]
# ## 4. Penanganan outlier (pelanggan grosir)
# Pendekatan: data tidak dibuang, hanya ditandai. Batas = persentil 99,5.
# Pilihan lain yang bisa kalian bahas di laporan: dicap (winsorize) atau dianalisis terpisah.

# %%
q_cap = df_customer["Quantity"].quantile(0.995)
r_cap = df_customer["Revenue"].quantile(0.995)
df_customer["is_outlier"] = (df_customer["Quantity"] > q_cap) | (df_customer["Revenue"] > r_cap)
df_sales_all["is_outlier"] = (df_sales_all["Quantity"] > q_cap) | (df_sales_all["Revenue"] > r_cap)
print("Batas Quantity:", q_cap, "| Batas Revenue:", r_cap)
print("Baris outlier:", df_customer["is_outlier"].sum())

# %% [markdown]
# ## 5. Pemeriksaan setelah cleaning

# %%
check = {
    "baris_penjualan_bersih": len(df_sales_all),
    "baris_dengan_customer": len(df_customer),
    "pelanggan_unik": df_customer["CustomerID"].nunique(),
    "invoice_unik": df_customer["InvoiceNo"].nunique(),
    "produk_unik": df_sales_all["StockCode"].nunique(),
    "negara_unik": df_sales_all["Country"].nunique(),
    "tanggal_awal": df_sales_all["InvoiceDate"].min(),
    "tanggal_akhir": df_sales_all["InvoiceDate"].max(),
    "total_revenue_GBP": round(df_sales_all["Revenue"].sum(), 2),
}
pd.Series(check)

# %%
# Pratinjau KPI cepat (untuk sanity check, bukan hasil akhir)
monthly = df_sales_all.groupby("InvoiceMonth")["Revenue"].sum()
print(monthly.pct_change().mul(100).round(1).tail(6))

aov = df_sales_all.groupby("InvoiceNo")["Revenue"].sum().mean()
orders_per_cust = df_customer.groupby("CustomerID")["InvoiceNo"].nunique()
repeat_rate = (orders_per_cust >= 2).mean() * 100
last_purchase = df_customer.groupby("CustomerID")["InvoiceDate"].max()
churn_rate = ((SNAPSHOT_DATE - last_purchase).dt.days > 90).mean() * 100
print(f"AOV: {aov:.2f} GBP | Repeat rate: {repeat_rate:.1f}% | Churn (>90 hari): {churn_rate:.1f}%")

# %% [markdown]
# ## 6. Simpan hasil
# File bersih dipakai tahap berikutnya (star schema/ETL, RFM, dashboard).

# %%
df_sales_all.to_parquet(OUT_DIR / "sales_clean.parquet", index=False)
df_customer.to_parquet(OUT_DIR / "sales_with_customer.parquet", index=False)
df_cancel.to_parquet(OUT_DIR / "cancellations.parquet", index=False)
findings.to_csv(OUT_DIR / "quality_findings.csv", index=False)
pd.DataFrame(log).to_csv(OUT_DIR / "cleaning_log.csv", index=False)
print("Tersimpan di", OUT_DIR.resolve())
