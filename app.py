"""
Dashboard BI: Retensi Pelanggan dan Pendapatan (Online Retail II)

Jalankan lokal (dari folder yang berisi app.py dan data/):
    streamlit run app.py

Data yang dibaca (hasil skrip 02 dan 03):
    data/warehouse/*.parquet   -> star schema (Fact_Sales + dimensi)
    data/analysis/customer_rfm.parquet -> segmentasi RFM per pelanggan
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BASE = Path(__file__).resolve().parent
WH = BASE / "data" / "warehouse"
AN = BASE / "data" / "analysis"

CHURN_DAYS = 90
NO_ID = "Tanpa ID pelanggan"
SEGMENT_ORDER = ["Champions", "Loyal Customers", "At Risk", "New / Promising",
                 "Need Attention", "Lost / Hibernating", NO_ID]

# Warna: dasar netral, warna kontras hanya untuk sorotan/status (prinsip Materi 14)
C_BASE = "#5B7DB1"
C_MUTED = "#B8BFCC"
C_ALERT = "#E8833A"
RAG_COLORS = {"green": "#2E7D32", "yellow": "#F9A825", "red": "#C62828", "na": "#9E9E9E", "none": "#9E9E9E"}
RAG_LABELS = {"green": "Hijau (On Track)", "yellow": "Kuning (Warning)",
              "red": "Merah (Critical)", "na": "Tidak tersedia", "none": ""}

# Ambang RAG usulan kelompok (lihat KPI Definition Sheet di dokumen proyek)
THRESHOLDS = {
    "mom":    {"higher": True,  "green": 5,   "yellow": 0},
    "aov":    {"higher": True,  "green": 520, "yellow": 470},
    "repeat": {"higher": True,  "green": 75,  "yellow": 65},
    "churn":  {"higher": False, "green": 40,  "yellow": 50},
    "champ":  {"higher": True,  "green": 60,  "yellow": 50},
}


# ----------------------------------------------------------------------------
# Logika (fungsi murni, mudah diuji)
# ----------------------------------------------------------------------------
def rag_status(key, value):
    """Kembalikan 'green' / 'yellow' / 'red' / 'na' sesuai ambang KPI."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "na"
    t = THRESHOLDS[key]
    if t["higher"]:
        if value >= t["green"]:
            return "green"
        return "yellow" if value >= t["yellow"] else "red"
    if value <= t["green"]:
        return "green"
    return "yellow" if value <= t["yellow"] else "red"


def fmt_gbp(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    if abs(x) >= 1_000_000:
        return f"£{x/1_000_000:,.2f} jt"
    return f"£{x:,.0f}"


def monthly_table(f, start, end, last_day_all):
    """Pendapatan BERSIH per bulan + penanda bulan penuh (bulan terpotong filter/data tidak dihitung)."""
    m = f.groupby("year_month", observed=True)["revenue"].sum().rename("revenue").reset_index()
    m["year_month"] = m["year_month"].astype(str)
    o = (f[f["transaction_type"] == "Sale"]
         .groupby("year_month", observed=True)["invoice_no"].nunique().rename("orders").reset_index())
    o["year_month"] = o["year_month"].astype(str)
    m = m.merge(o, on="year_month", how="left").fillna({"orders": 0})
    m = m.sort_values("year_month").reset_index(drop=True)
    m_start = pd.to_datetime(m["year_month"] + "-01")
    m_end = m_start + pd.offsets.MonthEnd(0)
    limit = min(pd.Timestamp(end), last_day_all)
    m["is_complete"] = (m_start >= pd.Timestamp(start)) & (m_end <= limit)
    return m


def compute_kpis(f, monthly, end):
    """Hitung KPI dari data yang sudah difilter. Pendapatan bersih; AOV, repeat, churn dari penjualan."""
    out = {k: np.nan for k in ["mom", "yoy", "aov", "repeat", "churn", "champ"]}
    total_rev = f["revenue"].sum()
    if len(f) == 0 or total_rev == 0:
        return out

    sales = f[f["transaction_type"] == "Sale"]
    if len(sales):
        out["aov"] = sales.groupby("invoice_no", observed=True)["revenue"].sum().mean()

    complete = monthly[monthly["is_complete"]].reset_index(drop=True)
    if len(complete) >= 2:
        prev, last = complete["revenue"].iloc[-2], complete["revenue"].iloc[-1]
        out["mom"] = (last - prev) / prev * 100 if prev else np.nan
    if len(complete) >= 1:
        last_ym = complete["year_month"].iloc[-1]
        prev_year = (pd.Timestamp(last_ym + "-01") - pd.DateOffset(years=1)).strftime("%Y-%m")
        prev = complete.loc[complete["year_month"] == prev_year, "revenue"]
        if len(prev) and prev.iloc[0]:
            out["yoy"] = (complete["revenue"].iloc[-1] - prev.iloc[0]) / prev.iloc[0] * 100

    cs = sales[sales["customer_key"] != 0]
    if len(cs):
        per_c = cs.groupby("customer_key").agg(n=("invoice_no", "nunique"),
                                               last=("invoice_datetime", "max"))
        out["repeat"] = (per_c["n"] >= 2).mean() * 100
        snapshot = pd.Timestamp(end) + pd.Timedelta(days=1)
        out["churn"] = ((snapshot - per_c["last"]).dt.days > CHURN_DAYS).mean() * 100

    out["champ"] = f.loc[f["segment"] == "Champions", "revenue"].sum() / total_rev * 100
    return out


def card_html(title, value, status, note=""):
    color = RAG_COLORS[status]
    label_html = ('' if status == "none" else
                  f'<div style="font-size:0.78rem;color:{color};font-weight:600;">● {RAG_LABELS[status]}</div>')
    return (
        f'<div style="border-left:6px solid {color};padding:10px 14px;border-radius:6px;'
        f'background:rgba(128,128,128,0.08);min-height:112px;">'
        f'<div style="font-size:0.8rem;opacity:0.75;">{title}</div>'
        f'<div style="font-size:1.7rem;font-weight:700;line-height:1.3;">{value}</div>'
        f'{label_html}'
        f'<div style="font-size:0.72rem;opacity:0.65;">{note}</div></div>'
    )


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Memuat data...")
def load_data():
    fact = pd.read_parquet(WH / "fact_sales.parquet",
                           columns=["invoice_no", "transaction_type", "invoice_datetime", "date_key",
                                    "customer_key", "product_key", "country_key", "revenue"])
    dim_date = pd.read_parquet(WH / "dim_date.parquet", columns=["date_key", "year_month"])
    dim_country = pd.read_parquet(WH / "dim_country.parquet")
    dim_product = pd.read_parquet(WH / "dim_product.parquet", columns=["product_key", "product_description"])
    rfm = pd.read_parquet(AN / "customer_rfm.parquet")

    fact = (fact.merge(dim_date, on="date_key", how="left")
                .merge(dim_country, on="country_key", how="left")
                .merge(dim_product, on="product_key", how="left")
                .merge(rfm[["customer_key", "segment"]], on="customer_key", how="left"))
    fact["segment"] = fact["segment"].astype("object").fillna(NO_ID)
    for c in ["year_month", "country", "product_description", "segment", "transaction_type"]:
        fact[c] = fact[c].astype("category")
    return fact, rfm


# ----------------------------------------------------------------------------
# Tampilan
# ----------------------------------------------------------------------------
def style_fig(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), showlegend=False)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.2)")
    return fig


def trend_chart(monthly):
    colors = [C_BASE if ok else C_MUTED for ok in monthly["is_complete"]]
    labels = ["" if ok else " (bulan belum penuh)" for ok in monthly["is_complete"]]
    fig = go.Figure(go.Bar(
        x=monthly["year_month"], y=monthly["revenue"], marker_color=colors,
        customdata=np.column_stack([monthly["orders"], labels]),
        hovertemplate="<b>%{x}</b>%{customdata[1]}<br>Pendapatan bersih: £%{y:,.0f}"
                      "<br>Invoice penjualan: %{customdata[0]:,.0f}<extra></extra>"))
    fig.update_yaxes(title_text="Pendapatan (£)")
    fig.update_xaxes(tickangle=-45)
    return style_fig(fig)


def hbar(df, x, y, colors=None, xtitle=""):
    fig = go.Figure(go.Bar(
        x=df[x], y=df[y], orientation="h", marker_color=colors or C_BASE,
        hovertemplate="<b>%{y}</b><br>£%{x:,.0f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title_text=xtitle)
    return style_fig(fig)


def main():
    st.set_page_config(page_title="BI Dashboard: Online Retail II", layout="wide")
    st.title("Dashboard BI: Retensi Pelanggan dan Pendapatan")
    st.caption("Dataset Online Retail II (UCI), toko online gift-ware di Inggris, "
               "1 Des 2009 sampai 9 Des 2011. Nilai dalam poundsterling (£).")

    fact, rfm = load_data()
    min_d = fact["invoice_datetime"].min().date()
    max_d = fact["invoice_datetime"].max().date()
    last_day_all = fact["invoice_datetime"].max().normalize()

    # ---- Sidebar: slicer / filter global ----
    st.sidebar.header("Filter")
    picked = st.sidebar.date_input("Periode", value=(min_d, max_d), min_value=min_d, max_value=max_d)
    if not isinstance(picked, (tuple, list)) or len(picked) != 2:
        st.info("Pilih tanggal awal dan tanggal akhir pada filter Periode.")
        st.stop()
    start, end = pd.Timestamp(picked[0]), pd.Timestamp(picked[1])

    countries = sorted(fact["country"].dropna().unique().tolist())
    sel_countries = st.sidebar.multiselect("Negara (kosong = semua)", countries)

    f = fact[(fact["invoice_datetime"] >= start) &
             (fact["invoice_datetime"] < end + pd.Timedelta(days=1))]
    if sel_countries:
        f = f[f["country"].isin(sel_countries)]
    if len(f) == 0:
        st.warning("Tidak ada transaksi untuk filter ini.")
        st.stop()

    monthly = monthly_table(f, start, end, last_day_all)
    kpi = compute_kpis(f, monthly, end)

    st.sidebar.markdown("---")
    st.sidebar.caption(f"{len(f):,} baris transaksi terpilih.")
    st.sidebar.caption("Ambang RAG adalah usulan kelompok (lihat tab KPI Definition Sheet).")

    # ---- Baris 1: KPI card ----
    cols = st.columns(5)
    n_sale_inv = f.loc[f["transaction_type"] == "Sale", "invoice_no"].nunique()
    mom_note = ("bulan penuh terakhir" if np.isnan(kpi["yoy"])
                else f"bulan penuh terakhir | YoY {kpi['yoy']:+.1f}%")
    cards = [
        ("Pendapatan Bersih", fmt_gbp(f["revenue"].sum()), "none",
         f"{n_sale_inv:,} invoice penjualan, setelah pembatalan"),
        ("Pertumbuhan MoM", "n/a" if np.isnan(kpi["mom"]) else f"{kpi['mom']:+.1f}%",
         rag_status("mom", kpi["mom"]), mom_note),
        ("Average Order Value", fmt_gbp(kpi["aov"]), rag_status("aov", kpi["aov"]), "per invoice penjualan"),
        ("Repeat Purchase Rate", "n/a" if np.isnan(kpi["repeat"]) else f"{kpi['repeat']:.1f}%",
         rag_status("repeat", kpi["repeat"]), "pelanggan dengan 2+ invoice"),
        (f"Churn Rate ({CHURN_DAYS} hari)", "n/a" if np.isnan(kpi["churn"]) else f"{kpi['churn']:.1f}%",
         rag_status("churn", kpi["churn"]), "makin rendah makin baik"),
    ]
    for col, (t, v, s, n) in zip(cols, cards):
        col.markdown(card_html(t, v, s, n), unsafe_allow_html=True)

    st.markdown("")
    champ_status = rag_status("champ", kpi["champ"])
    st.markdown(card_html("Kontribusi Champions terhadap total pendapatan",
                          "n/a" if np.isnan(kpi["champ"]) else f"{kpi['champ']:.1f}%",
                          champ_status, "KPI-CUS-03"), unsafe_allow_html=True)

    st.markdown("---")

    # ---- Baris 2: tren + negara ----
    c1, c2 = st.columns([3, 2])
    with c1:
        complete = monthly[monthly["is_complete"]]
        if len(complete):
            peak = complete.loc[complete["revenue"].idxmax()]
            title = f"Pendapatan puncak terjadi di {peak['year_month']} sebesar {fmt_gbp(peak['revenue'])}"
        else:
            title = "Tren pendapatan bulanan"
        st.subheader(title)
        st.plotly_chart(trend_chart(monthly), use_container_width=True)
        st.caption("Pendapatan bersih setelah pembatalan. Batang abu-abu = bulan belum penuh (terpotong filter atau data "
                   "berakhir 9 Des 2011), tidak dipakai untuk MoM. Lonjakan Sep-Nov adalah musim belanja akhir tahun, "
                   "jadi bandingkan juga dengan YoY.")

    with c2:
        by_c = (f.groupby("country", observed=True)["revenue"].sum()
                  .sort_values(ascending=False).reset_index())
        by_c["country"] = by_c["country"].astype(str)
        top_share = by_c["revenue"].iloc[0] / by_c["revenue"].sum() * 100
        st.subheader(f"{by_c['country'].iloc[0]} menyumbang {top_share:.0f}% pendapatan")
        skip_uk = st.checkbox("Sembunyikan United Kingdom", value=False)
        shown = by_c[by_c["country"] != "United Kingdom"] if skip_uk else by_c
        st.plotly_chart(hbar(shown.head(10), "revenue", "country", xtitle="Pendapatan (£)"),
                        use_container_width=True)

    # ---- Baris 3: segmen RFM + produk ----
    c3, c4 = st.columns(2)
    with c3:
        seg = (f.groupby("segment", observed=True)
                 .agg(revenue=("revenue", "sum"), customers=("customer_key", "nunique"))
                 .reset_index())
        seg["segment"] = seg["segment"].astype(str)
        seg = seg.set_index("segment").reindex(SEGMENT_ORDER).dropna(subset=["revenue"]).reset_index()
        seg.loc[seg["segment"] == NO_ID, "customers"] = 0
        known_cust = seg.loc[seg["segment"] != NO_ID, "customers"].sum()
        champ_row = seg[seg["segment"] == "Champions"]
        if len(champ_row) and known_cust:
            share_c = champ_row["customers"].iloc[0] / known_cust * 100
            share_r = champ_row["revenue"].iloc[0] / seg["revenue"].sum() * 100
            st.subheader(f"Champions: {share_c:.0f}% pelanggan, {share_r:.0f}% pendapatan")
        else:
            st.subheader("Pendapatan per segmen pelanggan (RFM)")
        colors = [C_ALERT if s == "At Risk" else (C_MUTED if s == NO_ID else C_BASE) for s in seg["segment"]]
        st.plotly_chart(hbar(seg, "revenue", "segment", colors, "Pendapatan (£)"), use_container_width=True)
        st.caption("Oranye = segmen At Risk (target win-back). Segmen RFM dihitung pada seluruh periode "
                   "(snapshot 10 Des 2011) dan tidak berubah mengikuti filter tanggal.")

    with c4:
        prod = (f.groupby("product_description", observed=True)["revenue"].sum()
                  .sort_values(ascending=False).head(10).reset_index())
        st.subheader(f"Produk teratas: {prod['product_description'].iloc[0].title()}")
        prod["product_description"] = prod["product_description"].astype(str).str.title().str.slice(0, 34)
        st.plotly_chart(hbar(prod, "revenue", "product_description", xtitle="Pendapatan (£)"),
                        use_container_width=True)

    st.markdown("---")

    # ---- Tab detail ----
    tab1, tab2, tab3 = st.tabs(["Daftar pelanggan", "KPI Definition Sheet", "Catatan metodologi"])

    with tab1:
        seg_options = [s for s in SEGMENT_ORDER if s != NO_ID]
        sel_seg = st.multiselect("Segmen", seg_options, default=["At Risk"])
        t = rfm.copy()
        if sel_seg:
            t = t[t["segment"].isin(sel_seg)]
        if sel_countries:
            t = t[t["main_country"].isin(sel_countries)]
        t = (t.sort_values("monetary", ascending=False)
              .head(200)[["customer_id", "main_country", "segment", "recency", "frequency", "monetary", "rfm_score"]]
              .rename(columns={"customer_id": "ID Pelanggan", "main_country": "Negara", "segment": "Segmen",
                               "recency": "Recency (hari)", "frequency": "Frekuensi",
                               "monetary": "Monetary (£)", "rfm_score": "Skor RFM"}))
        st.caption(f"200 pelanggan dengan nilai belanja tertinggi dari segmen terpilih "
                   f"(default At Risk: kandidat kampanye win-back).")
        st.dataframe(t, use_container_width=True, hide_index=True,
                     column_config={"Monetary (£)": st.column_config.NumberColumn(format="%.0f")})

    with tab2:
        sheet = pd.DataFrame([
            ["KPI-FIN-01", "Finansial", "Pertumbuhan pendapatan MoM", "(Rev bersih bulan ini - bulan lalu) / bulan lalu x 100", "%", "Higher", ">= 5", "0 sampai < 5", "< 0", "Fact_Sales.revenue, Dim_Date.year_month"],
            ["KPI-FIN-02", "Finansial", "Average Order Value", "Pendapatan penjualan (sebelum pembatalan) / jumlah invoice penjualan", "£", "Higher", ">= 520", "470 sampai < 520", "< 470", "Fact_Sales.revenue, Fact_Sales.invoice_no"],
            ["KPI-CUS-01", "Pelanggan", "Repeat Purchase Rate", "Pelanggan 2+ invoice / total pelanggan x 100", "%", "Higher", ">= 75", "65 sampai < 75", "< 65", "Fact_Sales.invoice_no, Dim_Customer"],
            ["KPI-CUS-02", "Pelanggan", "Churn Rate (90 hari)", "Pelanggan tidak aktif > 90 hari / total pelanggan x 100", "%", "Lower", "<= 40", "> 40 sampai 50", "> 50", "Fact_Sales.invoice_datetime, Dim_Customer"],
            ["KPI-CUS-03", "Pelanggan", "Kontribusi Champions", "Revenue bersih Champions / total revenue bersih x 100", "%", "Higher", ">= 60", "50 sampai < 60", "< 50", "customer_rfm.segment, Fact_Sales.revenue"],
        ], columns=["Kode", "Perspektif BSC", "KPI", "Rumus", "Satuan", "Polaritas", "Hijau", "Kuning", "Merah", "Data lineage"])
        st.dataframe(sheet, use_container_width=True, hide_index=True)

    with tab3:
        st.markdown(
            "- **Pendapatan bersih:** penjualan dikurangi pembatalan (invoice berawalan C). Pembatalan dicatat "
            "sebagai baris bernilai negatif di Fact_Sales dan dikurangkan pada tanggal pembatalannya.\n"
            "- **AOV, repeat rate, dan churn** dihitung dari invoice penjualan; pembatalan bukan aktivitas membeli.\n"
            "- **Churn:** pelanggan yang tidak membeli lebih dari 90 hari sebelum tanggal akhir filter, "
            "dihitung dari pelanggan yang bertransaksi pada periode terpilih.\n"
            "- **Repeat rate dan churn** memakai transaksi yang punya CustomerID (sekitar 77% baris data); "
            "pendapatan dan AOV memakai seluruh transaksi bersih.\n"
            "- **MoM dan YoY** dihitung dari bulan penuh pada periode terpilih. Desember 2011 belum penuh. "
            "Lonjakan akhir tahun adalah pola musiman, jadi YoY lebih adil untuk membaca pertumbuhan.\n"
            "- **Segmen RFM:** skor 1-5 (Recency dan Monetary kuintil, Frequency batas tetap), "
            "Monetary = pendapatan bersih, snapshot 10 Des 2011.\n"
            "- **Keterbatasan:** sebagian pembatalan merujuk pesanan sebelum 1 Des 2009 yang tidak ada di data, "
            "sehingga pendapatan bersih awal periode bisa sedikit terlalu rendah.\n"
            "- **Data:** star schema hasil ETL (Fact_Sales, Dim_Date, Dim_Customer, Dim_Product, Dim_Country). "
            "Harga tidak valid, StockCode non-produk, dan duplikat sudah dibersihkan.\n"
            "- **Sumber:** UCI Machine Learning Repository, Online Retail II (CC BY 4.0)."
        )


if __name__ == "__main__":
    main()
