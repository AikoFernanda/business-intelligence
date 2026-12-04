# %% [markdown]
# # 02 - ETL dan Star Schema: Online Retail II (versi pendapatan bersih)
# Input : data/processed/sales_clean.parquet   (penjualan bersih, hasil skrip 01)
#         data/processed/cancellations.parquet (pembatalan, hasil skrip 01)
# Output: data/warehouse/ berisi Dim_Date, Dim_Customer, Dim_Product, Dim_Country, Fact_Sales
#
# Desain (Kimball 4 langkah):
#   1. Proses bisnis : transaksi penjualan online (termasuk pembatalan)
#   2. Grain         : satu baris = satu item produk dalam satu invoice
#                      (invoice penjualan ATAU invoice pembatalan)
#   3. Dimensi       : Date, Customer, Product, Country
#   4. Fakta         : quantity, unit_price, revenue
#                      Pembatalan disimpan sebagai baris bernilai NEGATIF dengan
#                      transaction_type = "Cancellation", sehingga SUM(revenue) = pendapatan BERSIH.
#
# Urutan muat: SEMUA DIMENSI DULU (surrogate key terbentuk), baru tabel fakta.
# Cara jalan (dari folder program/): python3 sc/02_etl_star_schema.py

# %%
from pathlib import Path
import pandas as pd

SALES_PATH = Path("data/processed/sales_clean.parquet")
CANCEL_PATH = Path("data/processed/cancellations.parquet")
OUT_DIR = Path("data/warehouse")
OUT_DIR.mkdir(parents=True, exist_ok=True)

NON_PRODUCT_CODES = ["POST", "D", "DOT", "M", "BANK CHARGES", "AMAZONFEE",
                     "CRUK", "S", "B", "ADJUST", "ADJUST2", "TEST001", "TEST002"]
COLS = ["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate",
        "UnitPrice", "CustomerID", "Country", "Revenue", "is_outlier", "transaction_type"]

# %% [markdown]
# ## EXTRACT: baca penjualan dan pembatalan dari staging

# %%
sales = pd.read_parquet(SALES_PATH)
sales["CustomerID"] = sales["CustomerID"].astype("Int64")
sales["transaction_type"] = "Sale"

cancel = pd.read_parquet(CANCEL_PATH)
cancel["CustomerID"] = cancel["CustomerID"].astype("Int64")
print("Penjualan:", len(sales), "| Pembatalan mentah:", len(cancel))

# %% [markdown]
# ## TRANSFORM pembatalan (aturan sama dengan penjualan)
# - hanya baris bernilai negatif dengan harga valid
# - StockCode non-produk dibuang
# - duplikat dihapus
# - revenue = quantity (negatif) x harga

# %%
log = [("Pembatalan mentah", len(cancel))]
cancel = cancel[(cancel["Quantity"] < 0) & (cancel["UnitPrice"] > 0)]
log.append(("Quantity negatif dan harga valid", len(cancel)))
cancel = cancel[~cancel["StockCode"].str.upper().isin(NON_PRODUCT_CODES)]
log.append(("Buang StockCode non-produk", len(cancel)))
cancel = cancel.drop_duplicates()
log.append(("Hapus duplikat", len(cancel)))

cancel["Revenue"] = cancel["Quantity"] * cancel["UnitPrice"]
cancel["is_outlier"] = False
cancel["transaction_type"] = "Cancellation"
print(pd.DataFrame(log, columns=["langkah", "baris"]).to_string(index=False))

rows = pd.concat([sales[COLS], cancel[COLS]], ignore_index=True)
rows["date_key"] = rows["InvoiceDate"].dt.strftime("%Y%m%d").astype(int)
print("Baris sumber gabungan:", len(rows))

# %% [markdown]
# ## LOAD DIMENSI
# ### Dim_Date

# %%
dates = pd.date_range(rows["InvoiceDate"].min().normalize(),
                      rows["InvoiceDate"].max().normalize(), freq="D")
dim_date = pd.DataFrame({"full_date": dates})
dim_date["date_key"] = dim_date["full_date"].dt.strftime("%Y%m%d").astype(int)
dim_date["year"] = dim_date["full_date"].dt.year
dim_date["quarter"] = dim_date["full_date"].dt.quarter
dim_date["month"] = dim_date["full_date"].dt.month
dim_date["month_name"] = dim_date["full_date"].dt.month_name()
dim_date["year_month"] = dim_date["full_date"].dt.strftime("%Y-%m")
dim_date["day"] = dim_date["full_date"].dt.day
dim_date["day_of_week"] = dim_date["full_date"].dt.day_name()
dim_date["is_weekend"] = dim_date["full_date"].dt.day_of_week >= 5
dim_date = dim_date[["date_key", "full_date", "year", "quarter", "month", "month_name",
                     "year_month", "day", "day_of_week", "is_weekend"]]

# %% [markdown]
# ### Dim_Product
# Dibangun dari penjualan DAN pembatalan agar setiap baris fakta punya produk.
# Satu StockCode kadang punya beberapa deskripsi: diambil yang paling sering muncul.

# %%
desc = (rows.dropna(subset=["Description"])
            .groupby("StockCode")["Description"]
            .agg(lambda s: s.mode().iloc[0]))
dim_product = (pd.DataFrame({"StockCode": sorted(rows["StockCode"].unique())})
                 .merge(desc.rename("product_description"), on="StockCode", how="left"))
dim_product["product_description"] = dim_product["product_description"].fillna("UNKNOWN")
dim_product.insert(0, "product_key", range(1, len(dim_product) + 1))
dim_product = dim_product.rename(columns={"StockCode": "stock_code"})

# %% [markdown]
# ### Dim_Country

# %%
dim_country = pd.DataFrame({"country": sorted(rows["Country"].unique())})
dim_country.insert(0, "country_key", range(1, len(dim_country) + 1))

# %% [markdown]
# ### Dim_Customer
# Dibangun dari baris PENJUALAN saja (pelanggan harus pernah membeli).
# customer_key = 0 untuk transaksi tanpa CustomerID, atau pembatalan milik
# CustomerID yang tidak punya penjualan bersih di data ("Unknown").

# %%
has_id = rows[(rows["transaction_type"] == "Sale") & rows["CustomerID"].notna()].sort_values("InvoiceDate")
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
# ## LOAD FAKTA (dimension lookup)

# %%
fact = rows.copy()
fact["customer_id"] = fact["CustomerID"]
fact = fact.merge(cust[["customer_id", "customer_key"]]
                  .assign(customer_id=lambda d: d["customer_id"].astype("Int64")),
                  on="customer_id", how="left")

orphan_cancel = ((fact["customer_key"].isna()) & fact["CustomerID"].notna()
                 & (fact["transaction_type"] == "Cancellation")).sum()
print("Pembatalan milik CustomerID tanpa penjualan di data (-> Unknown):", orphan_cancel)
fact["customer_key"] = fact["customer_key"].fillna(0).astype("int64")

fact = fact.merge(dim_product[["stock_code", "product_key"]],
                  left_on="StockCode", right_on="stock_code", how="left")
fact = fact.merge(dim_country, left_on="Country", right_on="country", how="left")

fact_sales = pd.DataFrame({
    "invoice_no": fact["InvoiceNo"],
    "transaction_type": fact["transaction_type"],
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
# ## VALIDASI

# %%
sale_mask = fact_sales["transaction_type"] == "Sale"
checks = {
    "baris_sumber == baris_fakta": len(rows) == len(fact_sales),
    "tidak ada key kosong di fakta": fact_sales[["date_key", "customer_key", "product_key", "country_key"]].notna().all().all(),
    "semua date_key ada di Dim_Date": fact_sales["date_key"].isin(dim_date["date_key"]).all(),
    "semua customer_key ada di Dim_Customer": fact_sales["customer_key"].isin(dim_customer["customer_key"]).all(),
    "semua product_key ada di Dim_Product": fact_sales["product_key"].isin(dim_product["product_key"]).all(),
    "total revenue sumber == fakta": abs(rows["Revenue"].sum() - fact_sales["revenue"].sum()) < 0.01,
    "semua penjualan bernilai positif": (fact_sales.loc[sale_mask, "revenue"] > 0).all(),
    "semua pembatalan bernilai negatif": (fact_sales.loc[~sale_mask, "revenue"] < 0).all(),
    "customer_key unik": dim_customer["customer_key"].is_unique,
    "product_key unik": dim_product["product_key"].is_unique,
}
for name, ok in checks.items():
    print(("OK   " if ok else "GAGAL"), name)
assert all(checks.values()), "Ada validasi yang gagal, periksa dulu sebelum lanjut."

gross = fact_sales.loc[sale_mask, "revenue"].sum()
canc = fact_sales.loc[~sale_mask, "revenue"].sum()
print(f"\nPenjualan kotor : {gross:,.2f} GBP")
print(f"Pembatalan      : {canc:,.2f} GBP ({canc / gross * 100:.1f}% dari kotor)")
print(f"Pendapatan bersih: {gross + canc:,.2f} GBP")

summary = pd.DataFrame({
    "tabel": ["Fact_Sales", "Dim_Date", "Dim_Customer", "Dim_Product", "Dim_Country"],
    "jumlah_baris": [len(fact_sales), len(dim_date), len(dim_customer), len(dim_product), len(dim_country)],
})
print(summary.to_string(index=False))
print("Baris penjualan:", int(sale_mask.sum()), "| baris pembatalan:", int((~sale_mask).sum()))
print("Baris fakta tanpa CustomerID (customer_key = 0):", (fact_sales["customer_key"] == 0).sum())

# %% [markdown]
# ## LOAD: simpan (dimensi dulu, fakta terakhir)

# %%
dim_date.to_parquet(OUT_DIR / "dim_date.parquet", index=False)
dim_customer.to_parquet(OUT_DIR / "dim_customer.parquet", index=False)
dim_product.to_parquet(OUT_DIR / "dim_product.parquet", index=False)
dim_country.to_parquet(OUT_DIR / "dim_country.parquet", index=False)
fact_sales.to_parquet(OUT_DIR / "fact_sales.parquet", index=False)
summary.to_csv(OUT_DIR / "dw_summary.csv", index=False)
print("Tersimpan di", OUT_DIR.resolve())
