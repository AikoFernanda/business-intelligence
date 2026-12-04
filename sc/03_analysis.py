# %% [markdown]
# # 03 - Analisis: RFM, Churn, LTV, dan KPI final (versi pendapatan bersih)
# Input : data/warehouse/*.parquet (hasil skrip 02)
# Output: data/analysis/ (dipakai langsung oleh dashboard Streamlit)
# Cara jalan (dari folder program/): python3 sc/03_analysis.py
#
# Aturan hitung:
#   - Pendapatan (revenue) = BERSIH: penjualan dikurangi pembatalan
#   - Frequency, AOV, repeat rate, recency, churn memakai invoice PENJUALAN saja
#     (pembatalan bukan aktivitas membeli)

# %%
from pathlib import Path
import numpy as np
import pandas as pd

WH = Path("data/warehouse")
OUT = Path("data/analysis")
OUT.mkdir(parents=True, exist_ok=True)

SNAPSHOT = pd.Timestamp("2011-12-10")  # sehari setelah transaksi terakhir (9 Des 2011)
CHURN_DAYS = 90

fact = pd.read_parquet(WH / "fact_sales.parquet")
dim_date = pd.read_parquet(WH / "dim_date.parquet")
dim_customer = pd.read_parquet(WH / "dim_customer.parquet")

fact = fact.merge(dim_date[["date_key", "year_month"]], on="date_key", how="left")
is_sale = fact["transaction_type"] == "Sale"
sales = fact[is_sale]
cust_fact = fact[fact["customer_key"] != 0]          # penjualan + pembatalan milik pelanggan
cust_sales = cust_fact[cust_fact["transaction_type"] == "Sale"]

gross = sales["revenue"].sum()
canc = fact.loc[~is_sale, "revenue"].sum()
net = fact["revenue"].sum()
print(f"Baris fakta: {len(fact):,} | penjualan: {len(sales):,} | pembatalan: {(~is_sale).sum():,}")
print(f"Penjualan kotor {gross:,.0f} | Pembatalan {canc:,.0f} | Bersih {net:,.0f} GBP")

# %% [markdown]
# ## 1. Tren pendapatan bersih bulanan: MoM dan YoY
# Bulan belum penuh (Des 2011) ditandai dan tidak dipakai untuk MoM/YoY.

# %%
last_day = fact["invoice_datetime"].max().normalize()
monthly = (fact.groupby("year_month")["revenue"].sum().rename("revenue").reset_index())
orders = sales.groupby("year_month")["invoice_no"].nunique().rename("orders").reset_index()
monthly = monthly.merge(orders, on="year_month", how="left").sort_values("year_month").reset_index(drop=True)
month_end = pd.to_datetime(monthly["year_month"] + "-01") + pd.offsets.MonthEnd(0)
monthly["is_complete"] = month_end <= last_day
monthly["mom_pct"] = np.where(monthly["is_complete"], monthly["revenue"].pct_change() * 100, np.nan).round(1)
yoy = (monthly["revenue"] / monthly["revenue"].shift(12) - 1) * 100
monthly["yoy_pct"] = np.where(monthly["is_complete"], yoy, np.nan).round(1)
monthly.to_csv(OUT / "monthly_revenue.csv", index=False)
print(monthly.tail(14).to_string(index=False))

# %% [markdown]
# ## 2. RFM per pelanggan
# - Recency  : hari sejak pembelian (penjualan) terakhir
# - Frequency: jumlah invoice penjualan unik
# - Monetary : pendapatan BERSIH (penjualan dikurangi pembatalan)

# %%
freq = cust_sales.groupby("customer_key")["invoice_no"].nunique().rename("frequency")
last_p = cust_sales.groupby("customer_key")["invoice_datetime"].max().rename("last_purchase")
first_p = cust_sales.groupby("customer_key")["invoice_datetime"].min().rename("first_purchase")
mon = cust_fact.groupby("customer_key")["revenue"].sum().rename("monetary")
rfm = pd.concat([freq, last_p, first_p, mon], axis=1).reset_index()
rfm["recency"] = (SNAPSHOT - rfm["last_purchase"]).dt.days

n_nonpos = int((rfm["monetary"] <= 0).sum())
print("Pelanggan dengan nilai belanja bersih <= 0:", n_nonpos)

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
# LTV = AOV x Purchase Frequency x Customer Lifespan
# - AOV: pendapatan BERSIH pelanggan / jumlah invoice penjualan pelanggan
# - Purchase Frequency: rata-rata invoice penjualan per pelanggan per tahun
# - Lifespan: 1 / (1 - retensi tahunan), retensi dari aktivitas PENJUALAN

# %%
n_invoices_cust = cust_sales["invoice_no"].nunique()
aov_cust = cust_fact["revenue"].sum() / n_invoices_cust

span_years = (cust_sales["invoice_datetime"].max() - cust_sales["invoice_datetime"].min()).days / 365.25
orders_per_cust = cust_sales.groupby("customer_key")["invoice_no"].nunique()
purchase_freq_year = orders_per_cust.mean() / span_years

p2_start = SNAPSHOT - pd.Timedelta(days=365)
p1_start = p2_start - pd.Timedelta(days=365)
p1_customers = set(cust_sales.loc[(cust_sales["invoice_datetime"] >= p1_start) &
                                  (cust_sales["invoice_datetime"] < p2_start), "customer_key"])
p2_customers = set(cust_sales.loc[cust_sales["invoice_datetime"] >= p2_start, "customer_key"])
retention = len(p1_customers & p2_customers) / max(len(p1_customers), 1)
lifespan_years = 1 / (1 - retention) if retention < 1 else np.nan
ltv = aov_cust * purchase_freq_year * lifespan_years

print(f"AOV pelanggan (bersih): {aov_cust:.2f} | Frekuensi/tahun: {purchase_freq_year:.2f} | "
      f"Retensi tahunan: {retention*100:.1f}% | Lifespan: {lifespan_years:.2f} tahun | LTV: {ltv:.2f} GBP")

# %% [markdown]
# ## 5. Ringkasan KPI final
# AOV (KPI-FIN-02) = pendapatan penjualan (sebelum pembatalan) / jumlah invoice penjualan.

# %%
aov_all = gross / sales["invoice_no"].nunique()
champ = seg.loc[seg["segment"] == "Champions"]
complete = monthly[monthly["is_complete"]]
last_complete = complete.iloc[-1]

kpi = pd.DataFrame([
    ("KPI-FIN-01", "Pertumbuhan pendapatan bersih MoM, bulan penuh terakhir",
     last_complete["mom_pct"], "%", f"bulan {last_complete['year_month']}"),
    ("KPI-FIN-02", "Average Order Value (penjualan sebelum pembatalan)", round(aov_all, 2), "GBP", ""),
    ("KPI-CUS-01", "Repeat Purchase Rate", round((orders_per_cust >= 2).mean() * 100, 1), "%", ""),
    ("KPI-CUS-02", f"Churn Rate (> {CHURN_DAYS} hari)", round(rfm["is_churned"].mean() * 100, 1), "%", "lihat churn_sensitivity.csv"),
    ("KPI-CUS-03", "Kontribusi Champions terhadap pendapatan bersih",
     float(champ["pct_revenue_of_all"].iloc[0]) if len(champ) else np.nan, "%", ""),
    ("EXTRA-YOY", "Pertumbuhan pendapatan bersih YoY, bulan penuh terakhir",
     last_complete["yoy_pct"], "%", f"bulan {last_complete['year_month']} vs 12 bulan sebelumnya"),
    ("EXTRA-LTV", "Customer Lifetime Value", round(ltv, 2), "GBP", "AOV bersih x frekuensi/tahun x lifespan"),
    ("EXTRA-RET", "Retensi tahunan", round(retention * 100, 1), "%", ""),
    ("EXTRA-GROSS", "Penjualan kotor", round(gross, 2), "GBP", ""),
    ("EXTRA-CANC", "Total pembatalan", round(canc, 2), "GBP", f"{abs(canc) / gross * 100:.1f}% dari penjualan kotor"),
    ("EXTRA-NET", "Pendapatan bersih", round(net, 2), "GBP", ""),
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

# Cek kasus pelanggan 12346 (pesanan 74.215 unit yang dibatalkan)
chk = rfm_out[rfm_out["customer_id"] == 12346][["customer_id", "segment", "frequency", "monetary", "recency"]]
print("\nCek pelanggan 12346 (harusnya nilai belanja kecil, bukan ~77.000):")
print(chk.to_string(index=False))
print("Tersimpan di", OUT.resolve())
