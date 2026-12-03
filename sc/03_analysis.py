# %% [markdown]
# # 03 - Analisis: RFM, Churn, LTV, dan KPI final
# Input : data/warehouse/*.parquet (hasil skrip 02)
# Output: data/analysis/ (dipakai langsung oleh dashboard Streamlit)
# Cara jalan (dari folder program/): python3 sc/03_analysis.py

# %%
from pathlib import Path
import numpy as np
import pandas as pd

WH = Path("data/warehouse")
OUT = Path("data/analysis")
OUT.mkdir(parents=True, exist_ok=True)

SNAPSHOT = pd.Timestamp("2011-12-10")  # sehari setelah transaksi terakhir (9 Des 2011)
CHURN_DAYS = 90                        # definisi utama; sensitivitas dicek di bawah

fact = pd.read_parquet(WH / "fact_sales.parquet")
dim_date = pd.read_parquet(WH / "dim_date.parquet")
dim_customer = pd.read_parquet(WH / "dim_customer.parquet")

# Gabungkan fakta dengan dimensi (inilah gunanya star schema)
fact = fact.merge(dim_date[["date_key", "year_month"]], on="date_key", how="left")
cust_fact = fact[fact["customer_key"] != 0].copy()   # hanya transaksi yang punya pelanggan
print("Baris fakta:", len(fact), "| dengan pelanggan:", len(cust_fact))

# %% [markdown]
# ## 1. Tren pendapatan bulanan dan MoM
# Bulan yang belum penuh (Des 2011, data berhenti 9 Des) ditandai dan TIDAK dipakai untuk MoM.

# %%
last_day = fact["invoice_datetime"].max().normalize()
monthly = (fact.groupby("year_month")
               .agg(revenue=("revenue", "sum"), orders=("invoice_no", "nunique"))
               .reset_index())
month_end = pd.to_datetime(monthly["year_month"] + "-01") + pd.offsets.MonthEnd(0)
monthly["is_complete"] = month_end <= last_day
monthly["mom_pct"] = np.where(monthly["is_complete"], monthly["revenue"].pct_change() * 100, np.nan)
monthly["mom_pct"] = monthly["mom_pct"].round(1)
monthly.to_csv(OUT / "monthly_revenue.csv", index=False)
print(monthly.tail(8).to_string(index=False))

# %% [markdown]
# ## 2. RFM per pelanggan
# - Recency: hari sejak pembelian terakhir (dari tanggal snapshot)
# - Frequency: jumlah invoice unik
# - Monetary: total revenue
# Skor 1-5. Recency dan Monetary memakai kuintil; Frequency memakai batas tetap
# (karena banyak pelanggan punya frekuensi sama sehingga kuintil tidak stabil).

# %%
rfm = (cust_fact.groupby("customer_key")
                .agg(last_purchase=("invoice_datetime", "max"),
                     first_purchase=("invoice_datetime", "min"),
                     frequency=("invoice_no", "nunique"),
                     monetary=("revenue", "sum"))
                .reset_index())
rfm["recency"] = (SNAPSHOT - rfm["last_purchase"]).dt.days

rfm["R"] = pd.qcut(rfm["recency"].rank(method="first"), 5, labels=[5, 4, 3, 2, 1]).astype(int)
rfm["M"] = pd.qcut(rfm["monetary"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
rfm["F"] = pd.cut(rfm["frequency"], bins=[0, 1, 2, 4, 9, np.inf], labels=[1, 2, 3, 4, 5]).astype(int)

def segment(row):
    r, f = row["R"], row["F"]
    if r >= 4 and f >= 4:
        return "Champions"
    if r >= 3 and f >= 3:
        return "Loyal Customers"
    if r >= 4 and f <= 2:
        return "New / Promising"
    if r <= 2 and f >= 3:
        return "At Risk"
    if r <= 2 and f <= 2:
        return "Lost / Hibernating"
    return "Need Attention"

rfm["segment"] = rfm.apply(segment, axis=1)
rfm["rfm_score"] = rfm["R"].astype(str) + rfm["F"].astype(str) + rfm["M"].astype(str)

total_rev_all = fact["revenue"].sum()
total_rev_cust = cust_fact["revenue"].sum()

seg = (rfm.groupby("segment")
          .agg(customers=("customer_key", "count"),
               revenue=("monetary", "sum"),
               avg_recency=("recency", "mean"),
               avg_frequency=("frequency", "mean"),
               avg_monetary=("monetary", "mean"))
          .reset_index())
seg["pct_customers"] = (seg["customers"] / seg["customers"].sum() * 100).round(1)
seg["pct_revenue_of_all"] = (seg["revenue"] / total_rev_all * 100).round(1)
seg["pct_revenue_of_customers"] = (seg["revenue"] / total_rev_cust * 100).round(1)
seg = seg.sort_values("revenue", ascending=False).round(1)
print(seg.to_string(index=False))

# %% [markdown]
# ## 3. Churn dan sensitivitas ambangnya

# %%
rows = []
for d in (90, 180, 270):
    rows.append({"ambang_hari": d, "churn_rate_pct": round((rfm["recency"] > d).mean() * 100, 1)})
churn_sens = pd.DataFrame(rows)
churn_sens.to_csv(OUT / "churn_sensitivity.csv", index=False)
print(churn_sens.to_string(index=False))

rfm["is_churned"] = rfm["recency"] > CHURN_DAYS

# %% [markdown]
# ## 4. LTV
# Rumus kuliah: LTV = Average Order Value x Purchase Frequency x Customer Lifespan.
# - AOV: rata-rata nilai per invoice (pelanggan teridentifikasi)
# - Purchase Frequency: rata-rata invoice per pelanggan per tahun
# - Lifespan: 1 / (1 - retensi tahunan). Retensi tahunan = persen pelanggan periode-1
#   yang membeli lagi di periode-2 (dua periode 12 bulan sebelum snapshot).

# %%
inv = cust_fact.groupby("invoice_no").agg(rev=("revenue", "sum")).reset_index()
aov_cust = inv["rev"].mean()

span_years = (cust_fact["invoice_datetime"].max() - cust_fact["invoice_datetime"].min()).days / 365.25
orders_per_cust = cust_fact.groupby("customer_key")["invoice_no"].nunique()
purchase_freq_year = orders_per_cust.mean() / span_years

p2_start = SNAPSHOT - pd.Timedelta(days=365)
p1_start = p2_start - pd.Timedelta(days=365)
p1_customers = set(cust_fact.loc[(cust_fact["invoice_datetime"] >= p1_start) &
                                 (cust_fact["invoice_datetime"] < p2_start), "customer_key"])
p2_customers = set(cust_fact.loc[cust_fact["invoice_datetime"] >= p2_start, "customer_key"])
retention = len(p1_customers & p2_customers) / max(len(p1_customers), 1)
lifespan_years = 1 / (1 - retention) if retention < 1 else np.nan
ltv = aov_cust * purchase_freq_year * lifespan_years

print(f"AOV pelanggan: {aov_cust:.2f} | Frekuensi/tahun: {purchase_freq_year:.2f} | "
      f"Retensi tahunan: {retention*100:.1f}% | Lifespan: {lifespan_years:.2f} tahun | LTV: {ltv:.2f} GBP")

# %% [markdown]
# ## 5. Ringkasan KPI final

# %%
orders_all = fact.groupby("invoice_no")["revenue"].sum()
champ = seg.loc[seg["segment"] == "Champions"]
complete = monthly[monthly["is_complete"]]

kpi = pd.DataFrame([
    ("KPI-FIN-01", "Pertumbuhan pendapatan bulanan (MoM), bulan penuh terakhir",
     complete["mom_pct"].iloc[-1], "%", f"bulan {complete['year_month'].iloc[-1]}"),
    ("KPI-FIN-02", "Average Order Value (semua penjualan)", round(orders_all.mean(), 2), "GBP", ""),
    ("KPI-CUS-01", "Repeat Purchase Rate", round((orders_per_cust >= 2).mean() * 100, 1), "%", ""),
    ("KPI-CUS-02", f"Churn Rate (> {CHURN_DAYS} hari)", round(rfm["is_churned"].mean() * 100, 1), "%", "lihat churn_sensitivity.csv"),
    ("KPI-CUS-03", "Kontribusi Champions terhadap total pendapatan",
     float(champ["pct_revenue_of_all"].iloc[0]) if len(champ) else np.nan, "%", ""),
    ("EXTRA-LTV", "Customer Lifetime Value", round(ltv, 2), "GBP", "AOV x frekuensi/tahun x lifespan"),
    ("EXTRA-RET", "Retensi tahunan", round(retention * 100, 1), "%", ""),
], columns=["kode", "kpi", "nilai", "satuan", "catatan"])
print(kpi.to_string(index=False))

# %% [markdown]
# ## 6. Simpan untuk dashboard

# %%
rfm_out = rfm.merge(dim_customer[["customer_key", "customer_id", "main_country"]], on="customer_key", how="left")
rfm_out.to_parquet(OUT / "customer_rfm.parquet", index=False)
rfm_out.to_csv(OUT / "customer_rfm.csv", index=False)
seg.to_csv(OUT / "segment_summary.csv", index=False)
kpi.to_csv(OUT / "kpi_summary.csv", index=False)
print("Tersimpan di", OUT.resolve())
