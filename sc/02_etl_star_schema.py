# %% [markdown]
# # 02 - ETL dan Star Schema: Online Retail II
# Input : data/processed/sales_clean.parquet (hasil skrip 01)
# Output: data/warehouse/ berisi Dim_Date, Dim_Customer, Dim_Product, Dim_Country, Fact_Sales
#
# Desain (Kimball 4 langkah):
#   1. Proses bisnis : transaksi penjualan online
#   2. Grain         : satu baris = satu item (baris produk) dalam satu invoice
#   3. Dimensi       : Date, Customer, Product, Country
#   4. Fakta         : quantity, unit_price, revenue
#
# Urutan muat: SEMUA DIMENSI DULU (surrogate key terbentuk), baru tabel fakta.
# Cara jalan (dari folder program/): python3 sc/02_etl_star_schema.py

# %%
from pathlib import Path
import pandas as pd

IN_PATH = Path("data/processed/sales_clean.parquet")
OUT_DIR = Path("data/warehouse")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## EXTRACT: baca data bersih dari staging (hasil cleaning)

# %%
sales = pd.read_parquet(IN_PATH)
sales["CustomerID"] = sales["CustomerID"].astype("Int64")
sales["date_key"] = sales["InvoiceDate"].dt.strftime("%Y%m%d").astype(int)
print("Baris sumber:", len(sales))

# %% [markdown]
# ## TRANSFORM + LOAD DIMENSI
# ### Dim_Date (satu baris per hari, mencakup seluruh rentang data)

# %%
dates = pd.date_range(sales["InvoiceDate"].min().normalize(),
                      sales["InvoiceDate"].max().normalize(), freq="D")
dim_date = pd.DataFrame({"full_date": dates})
dim_date["date_key"] = dim_date["full_date"].dt.strftime("%Y%m%d").astype(int)
dim_date["year"] = dim_date["full_date"].dt.year
dim_date["quarter"] = dim_date["full_date"].dt.quarter
dim_date["month"] = dim_date["full_date"].dt.month
dim_date["month_name"] = dim_date["full_date"].dt.month_name()
dim_date["year_month"] = dim_date["full_date"].dt.strftime("%Y-%m")
dim_date["day"] = dim_date["full_date"].dt.day
dim_date["day_of_week"] = dim_date["full_date"].dt.day_name()
dim_date["is_weekend"] = dim_date["full_date"].dt.dayofweek >= 5
dim_date = dim_date[["date_key", "full_date", "year", "quarter", "month", "month_name",
                     "year_month", "day", "day_of_week", "is_weekend"]]

# %% [markdown]
# ### Dim_Product (StockCode bisnis -> product_key buatan)
# Satu StockCode kadang punya beberapa deskripsi (temuan consistency),
# kita ambil deskripsi yang paling sering muncul.

# %%
desc = (sales.dropna(subset=["Description"])
             .groupby("StockCode")["Description"]
             .agg(lambda s: s.mode().iloc[0]))
dim_product = (pd.DataFrame({"StockCode": sorted(sales["StockCode"].unique())})
                 .merge(desc.rename("product_description"), on="StockCode", how="left"))
dim_product["product_description"] = dim_product["product_description"].fillna("UNKNOWN")
dim_product.insert(0, "product_key", range(1, len(dim_product) + 1))
dim_product = dim_product.rename(columns={"StockCode": "stock_code"})

# %% [markdown]
# ### Dim_Country

# %%
dim_country = pd.DataFrame({"country": sorted(sales["Country"].unique())})
dim_country.insert(0, "country_key", range(1, len(dim_country) + 1))

# %% [markdown]
# ### Dim_Customer
# - customer_key = 0 dipakai untuk transaksi TANPA CustomerID ("Unknown").
#   Ini praktik standar Kimball agar baris fakta tetap punya relasi ke dimensi.
# - Negara pelanggan diambil dari transaksi terakhirnya.

# %%
has_id = sales[sales["CustomerID"].notna()].sort_values("InvoiceDate")
cust = (has_id.groupby("CustomerID")
              .agg(first_purchase_date=("InvoiceDate", "min"),
                   last_purchase_date=("InvoiceDate", "max"),
                   main_country=("Country", "last"))
              .reset_index()
              .rename(columns={"CustomerID": "customer_id"}))
cust["customer_id"] = cust["customer_id"].astype("int64")
cust.insert(0, "customer_key", range(1, len(cust) + 1))

unknown = pd.DataFrame([{
    "customer_key": 0, "customer_id": -1,
    "first_purchase_date": pd.NaT, "last_purchase_date": pd.NaT,
    "main_country": "Unknown",
}])
dim_customer = pd.concat([unknown, cust], ignore_index=True)

# %% [markdown]
# ## TRANSFORM + LOAD FAKTA (dimension lookup: ganti kunci bisnis dengan surrogate key)

# %%
fact = sales.copy()
fact["customer_id"] = fact["CustomerID"]

fact = fact.merge(cust[["customer_id", "customer_key"]]
                  .assign(customer_id=lambda d: d["customer_id"].astype("Int64")),
                  on="customer_id", how="left")
fact["customer_key"] = fact["customer_key"].fillna(0).astype("int64")  # tanpa ID -> Unknown

fact = fact.merge(dim_product[["stock_code", "product_key"]],
                  left_on="StockCode", right_on="stock_code", how="left")
fact = fact.merge(dim_country, left_on="Country", right_on="country", how="left")

fact_sales = pd.DataFrame({
    "invoice_no": fact["InvoiceNo"],
    "invoice_datetime": fact["InvoiceDate"],
    "date_key": fact["date_key"],
    "customer_key": fact["customer_key"],
    "product_key": fact["product_key"],
    "country_key": fact["country_key"],
    "quantity": fact["Quantity"],
    "unit_price": fact["UnitPrice"],
    "revenue": fact["Revenue"],
    "is_outlier": fact["is_outlier"],
})
fact_sales.insert(0, "sales_key", range(1, len(fact_sales) + 1))

# %% [markdown]
# ## VALIDASI (bukti kualitas ETL untuk laporan)

# %%
checks = {
    "baris_sumber == baris_fakta": len(sales) == len(fact_sales),
    "tidak ada key kosong di fakta": fact_sales[["date_key", "customer_key", "product_key", "country_key"]].notna().all().all(),
    "semua date_key ada di Dim_Date": fact_sales["date_key"].isin(dim_date["date_key"]).all(),
    "semua customer_key ada di Dim_Customer": fact_sales["customer_key"].isin(dim_customer["customer_key"]).all(),
    "semua product_key ada di Dim_Product": fact_sales["product_key"].isin(dim_product["product_key"]).all(),
    "total revenue sumber == fakta": abs(sales["Revenue"].sum() - fact_sales["revenue"].sum()) < 0.01,
    "customer_key unik": dim_customer["customer_key"].is_unique,
    "product_key unik": dim_product["product_key"].is_unique,
}
for name, ok in checks.items():
    print(("OK   " if ok else "GAGAL"), name)
assert all(checks.values()), "Ada validasi yang gagal, periksa dulu sebelum lanjut."

summary = pd.DataFrame({
    "tabel": ["Fact_Sales", "Dim_Date", "Dim_Customer", "Dim_Product", "Dim_Country"],
    "jumlah_baris": [len(fact_sales), len(dim_date), len(dim_customer), len(dim_product), len(dim_country)],
})
print(summary.to_string(index=False))
print("Baris fakta tanpa CustomerID (customer_key = 0):", (fact_sales["customer_key"] == 0).sum())

# %% [markdown]
# ## LOAD: simpan ke data warehouse (dimensi dulu, fakta terakhir)

# %%
dim_date.to_parquet(OUT_DIR / "dim_date.parquet", index=False)
dim_customer.to_parquet(OUT_DIR / "dim_customer.parquet", index=False)
dim_product.to_parquet(OUT_DIR / "dim_product.parquet", index=False)
dim_country.to_parquet(OUT_DIR / "dim_country.parquet", index=False)
fact_sales.to_parquet(OUT_DIR / "fact_sales.parquet", index=False)
summary.to_csv(OUT_DIR / "dw_summary.csv", index=False)
print("Tersimpan di", OUT_DIR.resolve())
