"""
=============================================================================
 DASHBOARD SEGMENTASI PELANGGAN MALL
 Final Project Data Mining & Visualisasi, Kelompok 13
 "Metode terbaik itu tergantung siapa yang menilai":
 K-Means vs DBSCAN + identifikasi pelanggan perbatasan dengan Fuzzy C-Means
=============================================================================

CARA MENJALANKAN
    pip install streamlit plotly pandas numpy scipy scikit-learn openpyxl
    streamlit run dashboard_mall.py
    (file mall_customers.xlsx diletakkan satu folder dengan file ini,
     atau upload lewat sidebar)

DAFTAR ISI
    Bagian 1.  Import library
    Bagian 2.  Konstanta analisis
    Bagian 3.  Fungsi analisis (data, DBCV, metrik, tuning, uji ketahanan,
               uji sensitivitas, Fuzzy C-Means, uji statistik)
    Bagian 4.  Pengaturan halaman, palet warna, dan tema
    Bagian 5.  Fungsi bantu tampilan
    Bagian 6.  Fungsi cache (hasil disimpan agar dashboard cepat)
    Bagian 7.  Memuat data dan menjalankan analisis utama
    Bagian 8.  Penamaan segmen otomatis dan rekomendasi
    Bagian 9.  Komponen grafik yang dipakai berulang
    Bagian 10. Halaman-halaman dashboard
    Bagian 11. Navigasi sidebar
"""


#==============================================================================
# BAGIAN 1. IMPORT LIBRARY
#   Semua library yang dibutuhkan dashboard dan analisis.
#==============================================================================
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from scipy import stats
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import (calinski_harabasz_score, davies_bouldin_score,
                             silhouette_score)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler



#==============================================================================
# BAGIAN 2. KONSTANTA ANALISIS
#   Variabel clustering, nama pendek untuk label grafik, daftar metrik
#   beserta arahnya (True = makin tinggi makin baik), dan seed acak.
#==============================================================================
FEATURES = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
SHORT = {"Age": "Usia", "Annual Income (k$)": "Pendapatan (k$)",
         "Spending Score (1-100)": "Spending score"}
METRICS = ["Silhouette", "DBI", "CH", "DBCV"]
HIGHER_BETTER = {"Silhouette": True, "DBI": False, "CH": True, "DBCV": True}
SEED = 42



#==============================================================================
# BAGIAN 3. FUNGSI ANALISIS
#   Semua perhitungan statistik. Bagian ini tidak berisi kode tampilan
#   sama sekali, jadi bisa disalin ke notebook untuk laporan.
#==============================================================================


# --- 3.1 Memuat dan menstandarisasi data -------------------------------------
# Standarisasi z-score karena ketiga metode berbasis jarak.
def load_data(path) -> pd.DataFrame:
    df = pd.read_excel(path) if str(path).endswith((".xlsx", ".xls")) else pd.read_csv(path)
    df = df.rename(columns={"Genre": "Gender"})
    return df


def standardize(df: pd.DataFrame) -> np.ndarray:
    return StandardScaler().fit_transform(df[FEATURES].values)


# --- 3.2 DBCV (Density-Based Clustering Validation) --------------------------
# Moulavi dkk. (2014). Hasilnya sudah dicek identik dengan hdbscan.validity_index.
def dbcv(X: np.ndarray, labels: np.ndarray) -> float:
    """Density-Based Clustering Validation (Moulavi dkk., 2014).
    Label -1 = noise: tidak masuk cluster mana pun tetapi tetap dihitung di penyebut,
    jadi makin banyak noise makin kecil skornya. Rentang -1 s.d. 1, makin besar makin baik."""
    labels = np.asarray(labels)
    n, d = X.shape
    clusters = [c for c in np.unique(labels) if c != -1]
    if len(clusters) < 2:
        return np.nan

    core, internal, dsc = {}, {}, {}
    for c in clusters:
        idx = np.where(labels == c)[0]
        Xi = X[idx]
        m = len(idx)
        if m < 2:
            return np.nan
        D = squareform(pdist(Xi))
        D = np.maximum(D, 1e-12)
        inv = (1.0 / D) ** d
        np.fill_diagonal(inv, 0.0)
        acd = (inv.sum(axis=1) / (m - 1)) ** (-1.0 / d)  # all-points core distance
        mr = np.maximum(np.maximum(acd[:, None], acd[None, :]), D)
        np.fill_diagonal(mr, 0.0)
        mst = minimum_spanning_tree(mr).toarray()
        mst = np.maximum(mst, mst.T)
        deg = (mst > 0).sum(axis=1)
        inner = deg > 1
        if inner.sum() == 0:
            inner = np.ones(m, bool)
        sub = mst[np.ix_(inner, inner)]
        edges = sub[sub > 0]
        dsc[c] = edges.max() if edges.size else mst.max()
        internal[c] = idx[inner]
        core[c] = dict(zip(idx, acd))

    score = 0.0
    for ci in clusters:
        dspc_min = np.inf
        ii = internal[ci]
        ci_core = np.array([core[ci][p] for p in ii])
        for cj in clusters:
            if cj == ci:
                continue
            jj = internal[cj]
            cj_core = np.array([core[cj][p] for p in jj])
            D = cdist(X[ii], X[jj])
            mr = np.maximum(np.maximum(ci_core[:, None], cj_core[None, :]), D)
            dspc_min = min(dspc_min, mr.min())
        v = (dspc_min - dsc[ci]) / max(dspc_min, dsc[ci])
        score += (labels == ci).sum() / n * v
    return float(score)


# --- 3.3 Metrik evaluasi dan protokol penanganan noise -----------------------
# 'buang'   : noise DBSCAN dikeluarkan dari perhitungan Silhouette/DBI/CH
# 'cluster' : noise dianggap satu cluster sendiri
def apply_protocol(X, labels, protocol: str):
    """protocol 'buang': noise dikeluarkan dari perhitungan Silhouette/DBI/CH.
    protocol 'cluster': noise dihitung sebagai satu cluster sendiri (label baru)."""
    labels = np.asarray(labels)
    if protocol == "buang":
        mask = labels != -1
        return X[mask], labels[mask]
    lab = labels.copy()
    if (lab == -1).any():
        lab[lab == -1] = lab.max() + 1
    return X, lab


def evaluate(X, labels, protocol: str = "buang") -> dict:
    labels = np.asarray(labels)
    Xp, lp = apply_protocol(X, labels, protocol)
    out = {m: np.nan for m in METRICS}
    if len(np.unique(lp)) >= 2 and len(np.unique(lp)) < len(lp):
        out["Silhouette"] = silhouette_score(Xp, lp)
        out["DBI"] = davies_bouldin_score(Xp, lp)
        out["CH"] = calinski_harabasz_score(Xp, lp)
    if protocol == "buang":
        out["DBCV"] = dbcv(X, labels)          # noise tetap di penyebut (perilaku asli DBCV)
    else:
        _, lab = apply_protocol(X, labels, "cluster")
        out["DBCV"] = dbcv(X, lab)             # noise dipaksa jadi cluster
    out["n_cluster"] = int(len([c for c in np.unique(labels) if c != -1]))
    out["noise_pct"] = float((labels == -1).mean() * 100)
    return out


def winner(a: float, b: float, metric: str) -> str:
    if np.isnan(a) or np.isnan(b):
        return "—"
    if HIGHER_BETTER[metric]:
        return "K-Means" if a > b else "DBSCAN"
    return "K-Means" if a < b else "DBSCAN"


# --- 3.4 Tuning K-Means (Silhouette) dan DBSCAN (DBCV, noise <= 20%) ---------
def fit_kmeans(X, k, seed=SEED):
    return KMeans(n_clusters=k, n_init=20, random_state=seed).fit(X)


def tune_kmeans(X, k_range=range(2, 11)) -> pd.DataFrame:
    rows = []
    for k in k_range:
        km = fit_kmeans(X, k)
        rows.append({"k": k, "Silhouette": silhouette_score(X, km.labels_),
                     "DBI": davies_bouldin_score(X, km.labels_),
                     "CH": calinski_harabasz_score(X, km.labels_),
                     "DBCV": dbcv(X, km.labels_), "Inertia": km.inertia_})
    return pd.DataFrame(rows)


def dbscan_labels(X, eps, min_samples):
    return DBSCAN(eps=eps, min_samples=min_samples).fit(X)


def tune_dbscan(X, eps_grid=None, ms_grid=None, max_noise=20.0) -> pd.DataFrame:
    eps_grid = np.round(np.arange(0.30, 1.01, 0.05), 2) if eps_grid is None else eps_grid
    ms_grid = range(3, 11) if ms_grid is None else ms_grid
    rows = []
    for eps in eps_grid:
        for ms in ms_grid:
            lab = dbscan_labels(X, eps, ms).labels_
            nc = len(set(lab) - {-1})
            noise = (lab == -1).mean() * 100
            rows.append({"eps": float(eps), "min_samples": int(ms), "n_cluster": nc,
                         "noise_pct": noise,
                         "DBCV": dbcv(X, lab) if nc >= 2 else np.nan,
                         "valid": (nc >= 2) and (noise <= max_noise)})
    return pd.DataFrame(rows)


def best_dbscan(grid: pd.DataFrame) -> tuple[float, int]:
    g = grid[grid["valid"]].dropna(subset=["DBCV"])
    r = g.sort_values(["DBCV", "noise_pct"], ascending=[False, True]).iloc[0]
    return float(r["eps"]), int(r["min_samples"])


# --- 3.5 Uji ketahanan: subsampling 80% sebanyak B kali ----------------------
def robustness(X, k, eps, ms, B=200, frac=0.8, seed=SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(X)
    rows = []
    for b in range(B):
        idx = rng.choice(n, int(frac * n), replace=False)
        Xs = X[idx]
        lk = KMeans(n_clusters=k, n_init=5, random_state=b).fit_predict(Xs)
        ld = DBSCAN(eps=eps, min_samples=ms).fit_predict(Xs)
        for prot in ["buang", "cluster"]:
            ek = evaluate(Xs, lk, prot)
            ed = evaluate(Xs, ld, prot)
            for m in METRICS:
                rows.append({"b": b, "protokol": prot, "metrik": m,
                             "K-Means": ek[m], "DBSCAN": ed[m],
                             "pemenang": winner(ek[m], ed[m], m),
                             "noise_pct": ed["noise_pct"], "n_cluster_dbscan": ed["n_cluster"]})
    return pd.DataFrame(rows)


# --- 3.6 Uji sensitivitas: variasi k, eps, dan min_samples -------------------
def sensitivity(X, k_values, eps_values, ms_values, protocol="buang") -> pd.DataFrame:
    rows = []
    km_cache = {k: evaluate(X, fit_kmeans(X, k).labels_, protocol) for k in k_values}
    for eps in eps_values:
        for ms in ms_values:
            ld = dbscan_labels(X, eps, ms).labels_
            ed = evaluate(X, ld, protocol)
            for k in k_values:
                ek = km_cache[k]
                for m in METRICS:
                    rows.append({"k": k, "eps": eps, "min_samples": ms, "metrik": m,
                                 "pemenang": winner(ek[m], ed[m], m),
                                 "noise_pct": ed["noise_pct"], "n_cluster": ed["n_cluster"]})
    return pd.DataFrame(rows)


# --- 3.7 Fuzzy C-Means (m = 2) dan penggolongan pelanggan --------------------
# Inti >= 0,7 ; transisi 0,5-0,7 ; perbatasan < 0,5
def fcm(X, c=6, m=2.0, max_iter=300, tol=1e-6, seed=SEED, init_centers=None):
    """Fuzzy C-Means (Bezdek). Mengembalikan (centers, U) dengan U berukuran n x c."""
    rng = np.random.default_rng(seed)
    n = len(X)
    if init_centers is None:
        U = rng.dirichlet(np.ones(c), size=n)
        Um = U ** m
        C = (Um.T @ X) / Um.sum(axis=0)[:, None]
    else:
        C = np.asarray(init_centers, float)
    for _ in range(max_iter):
        D = np.maximum(cdist(X, C), 1e-12)
        U = 1.0 / ((D[:, :, None] / D[:, None, :]) ** (2 / (m - 1))).sum(axis=2)
        Um = U ** m
        C_new = (Um.T @ X) / Um.sum(axis=0)[:, None]
        if np.abs(C_new - C).max() < tol:
            C = C_new
            break
        C = C_new
    D = np.maximum(cdist(X, C), 1e-12)
    U = 1.0 / ((D[:, :, None] / D[:, None, :]) ** (2 / (m - 1))).sum(axis=2)
    return C, U


def classify_membership(umax, hi=0.7, lo=0.5):
    return np.where(umax >= hi, "Inti", np.where(umax >= lo, "Transisi", "Perbatasan"))


def align_fcm_to_kmeans(fcm_centers, km_centers):
    """Cocokkan nomor cluster FCM dengan K-Means (Hungarian) supaya segmennya sebanding."""
    r, c = linear_sum_assignment(cdist(km_centers, fcm_centers))
    return dict(zip(c, r))  # fcm_idx -> km_idx


# --- 3.8 Uji statistik: chi-square + Cramer's V, Kruskal-Wallis + Dunn (Bonferroni) ---
def chi_square_cramer(table: pd.DataFrame):
    chi2, p, dof, expected = stats.chi2_contingency(table.values)
    n = table.values.sum()
    k = min(table.shape) - 1
    v = np.sqrt(chi2 / (n * k)) if k > 0 else np.nan
    low_exp = float((expected < 5).mean() * 100)
    return {"chi2": chi2, "p": p, "dof": dof, "cramer_v": v,
            "expected": pd.DataFrame(expected, index=table.index, columns=table.columns),
            "pct_expected_lt5": low_exp}


def cramer_label(v):
    if v < 0.1:
        return "sangat lemah"
    if v < 0.3:
        return "lemah"
    if v < 0.5:
        return "sedang"
    return "kuat"


def kruskal_dunn(df: pd.DataFrame, value: str, group: str):
    groups = [g[value].values for _, g in df.groupby(group)]
    H, p = stats.kruskal(*groups)
    n = len(df)
    k = len(groups)
    eps2 = (H - k + 1) / (n - k)  # epsilon-squared (effect size)

    # Dunn post-hoc dengan koreksi ties dan Bonferroni
    ranks = stats.rankdata(df[value].values)
    d = df.assign(_r=ranks)
    mean_r = d.groupby(group)["_r"].mean()
    cnt = d.groupby(group)["_r"].size()
    _, tie_counts = np.unique(df[value].values, return_counts=True)
    tie = (tie_counts ** 3 - tie_counts).sum() / (12 * (n - 1))
    labs = list(mean_r.index)
    P = pd.DataFrame(np.ones((k, k)), index=labs, columns=labs)
    m_comp = k * (k - 1) / 2
    for i in range(k):
        for j in range(i + 1, k):
            a, b = labs[i], labs[j]
            se = np.sqrt((n * (n + 1) / 12 - tie) * (1 / cnt[a] + 1 / cnt[b]))
            z = (mean_r[a] - mean_r[b]) / se
            pv = min(1.0, 2 * (1 - stats.norm.cdf(abs(z))) * m_comp)
            P.loc[a, b] = P.loc[b, a] = pv
    return {"H": H, "p": p, "eps2": eps2, "dunn": P}



#==============================================================================
# BAGIAN 4. PENGATURAN HALAMAN, PALET WARNA, DAN TEMA
#   Palet ungu-lavender dengan aksen pink (mengikuti referensi desain).
#   Ganti kode hex di sini untuk mengubah warna seluruh dashboard.
#==============================================================================
st.set_page_config(page_title="Segmentasi Pelanggan Mall", page_icon="🛍️",
                   layout="wide", initial_sidebar_state="expanded")

INK = "#272447"        # teks utama (navy keunguan)
MUTED = "#7A7596"      # teks sekunder
VIOLET = "#8B5CF6"     # warna utama
PINK = "#EC5FA8"       # aksen
LAVENDER = "#F1ECFB"   # latar kartu
LINE = "#E4DDF5"       # garis grid / border
NOISE = "#BDB8CC"      # warna noise DBSCAN

SEG_COLORS = ["#7C4DFF", "#EC5FA8", "#B794F6", "#F7A8CF", "#4C3A99", "#FFB088",
              "#9E8CFF", "#D95C9A", "#6FC3C9", "#C4B5FD"]
CAT_COLORS = {"Inti": "#7C4DFF", "Transisi": "#C7A9F8", "Perbatasan": "#EC5FA8"}
ALGO_COLORS = {"K-Means": VIOLET, "DBSCAN": PINK, "—": NOISE}

FONT = "Plus Jakarta Sans, Segoe UI, sans-serif"
pio.templates["mall"] = go.layout.Template(layout=dict(
    font=dict(family=FONT, color=INK, size=13),
    colorway=SEG_COLORS,
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    xaxis=dict(gridcolor=LINE, zerolinecolor=LINE, linecolor=LINE),
    yaxis=dict(gridcolor=LINE, zerolinecolor=LINE, linecolor=LINE),
    legend=dict(bgcolor="rgba(0,0,0,0)", title_font=dict(color=MUTED)),
    hoverlabel=dict(font_family=FONT, bgcolor="white", bordercolor=LINE),
    margin=dict(l=10, r=10, t=40, b=10),
))
pio.templates.default = "plotly_white+mall"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input, select, textarea {{
    font-family: {FONT} !important;
}}
h1 {{ font-weight: 800 !important; letter-spacing: -0.02em; color: {INK}; }}
h2, h3 {{ font-weight: 700 !important; color: {INK}; letter-spacing: -0.01em; }}
.block-container {{ padding-top: 2rem; max-width: 1250px; }}
[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, #F4EEFF 0%, #FBE9F4 100%);
    border-right: 1px solid {LINE};
}}
[data-testid="stMetric"] {{
    background: white; border: 1px solid {LINE}; border-radius: 16px;
    padding: 14px 18px;
}}
[data-testid="stMetricLabel"] p {{ color: {MUTED}; font-size: 0.85rem; }}
[data-testid="stMetricValue"] {{ color: {INK}; font-weight: 700; }}
.lead {{ font-size: 1.08rem; color: {MUTED}; max-width: 70ch; line-height: 1.6; }}
.insight {{
    background: {LAVENDER}; border-left: 4px solid {VIOLET};
    border-radius: 0 14px 14px 0; padding: 14px 18px; margin: 8px 0 18px 0;
    color: {INK}; line-height: 1.6;
}}
.insight.pink {{ border-left-color: {PINK}; background: #FDEEF6; }}
.insight b {{ color: {INK}; }}
.verdict {{
    border-radius: 22px; padding: 26px 30px; color: white;
    background: linear-gradient(120deg, {VIOLET} 0%, #B26BF0 55%, {PINK} 100%);
}}
.verdict .big {{ font-size: 2.6rem; font-weight: 800; letter-spacing: -0.03em; line-height: 1.1; }}
.verdict .small {{ opacity: 0.9; font-size: 0.98rem; margin-top: 6px; max-width: 60ch; }}
.segcard {{
    background: white; border: 1px solid {LINE}; border-radius: 18px;
    padding: 16px 18px; min-height: 230px;
}}
.segcard h4 {{ margin: 0 0 4px 0; font-weight: 700; color: {INK}; }}
.segcard .meta {{ color: {MUTED}; font-size: 0.88rem; margin-bottom: 8px; }}
.segcard .reco {{ font-size: 0.92rem; line-height: 1.55; }}
.segcard .warn {{ color: {PINK}; font-size: 0.85rem; margin-top: 8px; }}
.dot {{ display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:6px; }}
</style>
""", unsafe_allow_html=True)



#==============================================================================
# BAGIAN 5. FUNGSI BANTU TAMPILAN
#   insight() = kotak interpretasi berwarna, fmt() = format angka.
#==============================================================================
def insight(html: str, pink: bool = False):
    st.markdown(f'<div class="insight{" pink" if pink else ""}">{html}</div>',
                unsafe_allow_html=True)


def fmt(x, d=3):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:,.{d}f}"



#==============================================================================
# BAGIAN 6. FUNGSI CACHE
#   @st.cache_data menyimpan hasil hitungan, jadi analisis berat (mis. uji
#   ketahanan) cukup dihitung sekali walaupun slider digeser-geser.
#==============================================================================
DATA_PATH = Path(__file__).parent / "mall customers.xlsx"


@st.cache_data(show_spinner=False)
def get_data(file_bytes: bytes | None):
    if file_bytes is not None:
        import io
        df = pd.read_excel(io.BytesIO(file_bytes))
        df = df.rename(columns={"Genre": "Gender"})
    else:
        df = load_data(DATA_PATH)
    return df


@st.cache_data(show_spinner="Menyetel K-Means dan DBSCAN…")
def get_tuning(X):
    tk = tune_kmeans(X)
    grid = tune_dbscan(X)
    k_best = int(tk.loc[tk["Silhouette"].idxmax(), "k"])
    eps_best, ms_best = best_dbscan(grid)
    return tk, grid, k_best, eps_best, ms_best


@st.cache_data(show_spinner=False)
def get_kmeans(X, k):
    km = fit_kmeans(X, k)
    return km.labels_, km.cluster_centers_


@st.cache_data(show_spinner=False)
def get_dbscan(X, eps, ms):
    db = dbscan_labels(X, eps, ms)
    core = np.zeros(len(X), bool)
    core[db.core_sample_indices_] = True
    status = np.where(db.labels_ == -1, "Noise", np.where(core, "Core", "Border"))
    return db.labels_, status


@st.cache_data(show_spinner="Menjalankan subsampling berulang (sekali saja, lalu disimpan)…")
def get_robust(X, k, eps, ms, B):
    return robustness(X, k, eps, ms, B=B)


@st.cache_data(show_spinner="Menghitung uji sensitivitas…")
def get_sens(X, k_values, eps_values, ms_values, protocol):
    return sensitivity(X, list(k_values), list(eps_values), list(ms_values), protocol)


@st.cache_data(show_spinner=False)
def get_fcm(X, c, m, km_centers):
    C, U = fcm(X, c=c, m=m, init_centers=km_centers)
    mp = align_fcm_to_kmeans(C, km_centers)
    order = [k for k, _ in sorted(mp.items(), key=lambda t: t[1])]
    return C[order], U[:, order]   # kolom U ke-j = segmen K-Means ke-j



#==============================================================================
# BAGIAN 7. MEMUAT DATA DAN MENJALANKAN ANALISIS UTAMA
#   Konfigurasi terbaik (k, eps, min_samples) dihitung di sini dan dipakai
#   oleh semua halaman.
#==============================================================================
with st.sidebar:
    st.markdown("### 🛍️ Segmentasi Pelanggan")
    st.caption("FP Data Mining & Visualisasi, Kelompok 13")
    up = None
    if not DATA_PATH.exists():
        up = st.file_uploader("Upload mall customers.xlsx", type=["xlsx"])
        if up is None:
            st.info("Letakkan mall customers.xlsx di folder app atau upload di sini.")
            st.stop()

df = get_data(up.getvalue() if up is not None else None)
X = standardize(df)
TK, GRID, K_BEST, EPS_BEST, MS_BEST = get_tuning(X)
KM_LAB, KM_CEN = get_kmeans(X, K_BEST)
DB_LAB, DB_STATUS = get_dbscan(X, EPS_BEST, MS_BEST)
N = len(df)



#==============================================================================
# BAGIAN 8. PENAMAAN SEGMEN OTOMATIS DAN REKOMENDASI
#   Nama segmen dibuat dari median pendapatan & spending (dibagi tertil)
#   dan median usia. Edit SEG_NAME / SEG_RECO untuk mengganti nama atau rekomendasi.
#==============================================================================
Q_INC = df["Annual Income (k$)"].quantile([1 / 3, 2 / 3]).values
Q_SPD = df["Spending Score (1-100)"].quantile([1 / 3, 2 / 3]).values


def lvl(v, q):
    return "L" if v <= q[0] else ("H" if v >= q[1] else "M")


SEG_NAME = {("H", "H"): "Premium", ("H", "L"): "Mampu tapi hemat",
            ("L", "H"): "Impulsif berbudget tipis", ("L", "L"): "Hemat berbudget tipis",
            ("M", "M"): "Menengah stabil", ("H", "M"): "Mampu, belanja sedang",
            ("M", "H"): "Menengah gemar belanja", ("M", "L"): "Menengah hemat",
            ("L", "M"): "Berbudget tipis, belanja sedang"}
SEG_RECO = {
    "Premium": "Jaga loyalitasnya: program VIP, akses awal koleksi baru, layanan personal shopper. Segmen paling bernilai, jangan sampai pindah ke mall lain.",
    "Mampu tapi hemat": "Daya beli ada tapi belum dibelanjakan. Tawarkan alasan kualitas: produk premium dengan nilai jangka panjang, event eksklusif, layanan yang menghemat waktu.",
    "Impulsif berbudget tipis": "Responsif pada promo. Flash sale, bundling murah, dan konten media sosial; hindari mendorong utang konsumtif berlebihan.",
    "Hemat berbudget tipis": "Prioritaskan kebutuhan pokok dan poin member. Kampanye mahal kurang efisien untuk segmen ini.",
    "Menengah stabil": "Pembeli rasional. Program poin, promo hari tertentu, dan kenyamanan fasilitas (parkir, area keluarga).",
}


def seg_names(labels, data):
    names = {}
    d = data.assign(_s=labels)
    for s, g in d.groupby("_s"):
        if s == -1:
            names[s] = "Noise"
            continue
        inc, spd, age = g["Annual Income (k$)"].median(), g["Spending Score (1-100)"].median(), g["Age"].median()
        base = SEG_NAME[(lvl(inc, Q_INC), lvl(spd, Q_SPD))]
        tag = "muda" if age < 30 else ("senior" if age >= 45 else "dewasa")
        names[s] = f"{base} ({tag})"
    # buat unik bila ada nama kembar
    seen = {}
    for s in sorted(names):
        n = names[s]
        seen[n] = seen.get(n, 0) + 1
        if seen[n] > 1:
            names[s] = f"{n} #{seen[n]}"
    return names


def reco_for(name):
    for k, v in SEG_RECO.items():
        if name.startswith(k):
            return v
    return "Segmen campuran; rancang promo berdasarkan produk yang paling sering dibeli segmen ini."


KM_NAMES = seg_names(KM_LAB, df)


def seg_color_map(labels, names):
    cm = {}
    for i, s in enumerate(sorted(set(labels) - {-1})):
        cm[names[s]] = SEG_COLORS[i % len(SEG_COLORS)]
    cm["Noise"] = NOISE
    return cm



#==============================================================================
# BAGIAN 9. KOMPONEN GRAFIK YANG DIPAKAI BERULANG
#   cluster_view() = scatter 2D/3D dengan tombol ganti tampilan.
#   protocol_picker() = tombol pilihan protokol noise.
#==============================================================================
def cluster_view(dfp: pd.DataFrame, color: str, cmap: dict, key: str, symbol=None, height=480):
    view = st.segmented_control("Tampilan", ["3D", "Pendapatan × Spending", "Usia × Spending"],
                                default="Pendapatan × Spending", key=f"view_{key}",
                                label_visibility="collapsed")
    hover = {"CustomerID": True, "Gender": True, "Age": True,
             "Annual Income (k$)": True, "Spending Score (1-100)": True}
    order = {color: list(cmap.keys())}
    if view == "3D":
        fig = px.scatter_3d(dfp, x="Annual Income (k$)", y="Spending Score (1-100)", z="Age",
                            color=color, color_discrete_map=cmap, symbol=symbol,
                            category_orders=order, hover_data=hover, height=height)
        fig.update_traces(marker=dict(size=4.5, line=dict(width=0.5, color="white")))
        fig.update_layout(scene=dict(xaxis_title="Pendapatan", yaxis_title="Spending",
                                     zaxis_title="Usia"))
    else:
        x = "Annual Income (k$)" if view.startswith("Pendapatan") else "Age"
        fig = px.scatter(dfp, x=x, y="Spending Score (1-100)", color=color, symbol=symbol,
                         color_discrete_map=cmap, category_orders=order,
                         hover_data=hover, height=height)
        fig.update_traces(marker=dict(size=10, line=dict(width=1, color="white"), opacity=0.92))
        fig.update_layout(xaxis_title=SHORT[x], yaxis_title="Spending score")
    fig.update_layout(legend=dict(orientation="h", y=-0.12, title=None))
    st.plotly_chart(fig, use_container_width=True, key=f"fig_{key}")


def protocol_picker(key, default="buang"):
    lab = {"buang": "Noise dibuang", "cluster": "Noise = cluster sendiri"}
    v = st.segmented_control("Penanganan noise", list(lab.keys()), default=default,
                             format_func=lambda x: lab[x], key=key)
    return v or default


PROT_TXT = {"buang": "noise dibuang dari perhitungan",
            "cluster": "noise dianggap satu cluster sendiri"}



#==============================================================================
# BAGIAN 10. HALAMAN-HALAMAN DASHBOARD
#   Satu fungsi = satu halaman. Urutan mengikuti tahapan penelitian.
#==============================================================================


# --- Halaman: Beranda --------------------------------------------------------
# Hero interaktif 'pilih juri' + ringkasan temuan utama.
def page_home():
    st.title("Metode terbaik itu tergantung siapa yang menilai")
    st.markdown(
        f'<p class="lead">Segmentasi {N} pelanggan mall berdasarkan usia, pendapatan, dan spending score. '
        f"Banyak penelitian menobatkan K-Means sebagai metode terbaik untuk data ini. Dashboard ini menguji "
        f"apakah klaim itu bertahan ketika metrik penilainya diganti, dan siapa saja pelanggan yang "
        f"sebenarnya tidak pas di segmen mana pun.</p>", unsafe_allow_html=True)

    st.subheader("Coba sendiri: pilih juri, lihat siapa yang menang")
    c1, c2 = st.columns([1, 1])
    with c1:
        metric = st.segmented_control("Metrik penilai", METRICS, default="Silhouette", key="home_metric")
        metric = metric or "Silhouette"
    with c2:
        prot = protocol_picker("home_prot")
    ek = evaluate(X, KM_LAB, prot)
    ed = evaluate(X, DB_LAB, prot)
    w = winner(ek[metric], ed[metric], metric)
    arah = "makin tinggi makin baik" if HIGHER_BETTER[metric] else "makin rendah makin baik"
    fam = "berbasis kepadatan" if metric == "DBCV" else "berbasis centroid"
    st.markdown(f"""
    <div class="verdict">
      <div class="small">Juri: {metric} ({fam}, {arah}), {PROT_TXT[prot]}</div>
      <div class="big">{w} menang</div>
      <div class="small">K-Means (k = {K_BEST}) {fmt(ek[metric])} vs DBSCAN (eps = {EPS_BEST}, min_samples = {MS_BEST}) {fmt(ed[metric])}</div>
    </div>""", unsafe_allow_html=True)
    st.write("")

    wins = {m: winner(ek[m], ed[m], m) for m in METRICS}
    n_km = sum(v == "K-Means" for v in wins.values())
    insight(
        f"Dengan {PROT_TXT[prot]}, K-Means menang di <b>{n_km} dari 4</b> metrik. "
        f"Silhouette, DBI, dan CH mengukur seberapa bulat dan terpisah cluster di sekitar pusatnya, "
        f"jadi wajar memihak K-Means yang memang membentuk cluster bulat. DBCV mengukur kepadatan, "
        f"dan di sana DBSCAN unggul. <b>Kesimpulan 'metode terbaik' ternyata ikut ditentukan oleh "
        f"pilihan metrik</b>, bukan hanya oleh datanya.")

    st.subheader("Ringkasan temuan")
    U = get_fcm(X, K_BEST, 2.0, KM_CEN)[1]
    cat = classify_membership(U.max(1))
    rb = get_robust(X, K_BEST, EPS_BEST, MS_BEST, 200)
    sil_rate = (rb[(rb.protokol == "buang") & (rb.metrik == "Silhouette")].pemenang == "K-Means").mean()
    c = st.columns(4)
    c[0].metric("Segmen K-Means", K_BEST, help="Dipilih dengan Silhouette tertinggi, k = 2–10")
    c[1].metric("Noise DBSCAN", f"{(DB_LAB == -1).mean():.0%}",
                help="Pelanggan yang tidak masuk gerombolan padat mana pun")
    c[2].metric("Pelanggan perbatasan (FCM)", f"{(cat == 'Perbatasan').mean():.0%}",
                help="Derajat keanggotaan tertinggi < 0,5")
    c[3].metric("K-Means menang Silhouette di subsampel", f"{sil_rate:.0%}",
                help="Dari 200 subsampel 80%, noise dibuang. Di data penuh K-Means menang, di subsampel justru sering kalah.")

    st.subheader("Alur dashboard")
    st.markdown(
        "Gunakan menu di kiri. **Bagian 1** membandingkan K-Means dan DBSCAN: laboratorium untuk "
        "mengutak-atik parameter, arena metrik, lalu uji ketahanan dan sensitivitas. **Bagian 2** "
        "memakai Fuzzy C-Means sebagai alat ukur, bukan pesaing, untuk melihat seberapa cocok tiap "
        "pelanggan dengan segmennya. **Penutup** berisi uji beda antarsegmen, profil, rekomendasi, "
        "dan kesimpulan.")


# --- Halaman: Data dan eksplorasi --------------------------------------------
# Statistik deskriptif, histogram, scatter, korelasi Spearman.
def page_eda():
    st.title("Data dan eksplorasi")
    st.markdown(f'<p class="lead">{N} pelanggan, tanpa missing value. Tiga variabel dipakai untuk '
                f'clustering dan distandarisasi (z-score) karena ketiga metode berbasis jarak. '
                f'Gender hanya dipakai untuk profil.</p>', unsafe_allow_html=True)
    c = st.columns(4)
    c[0].metric("Pelanggan", N)
    c[1].metric("Perempuan", f"{(df.Gender == 'Female').mean():.0%}")
    c[2].metric("Median usia", f"{df.Age.median():.0f} th")
    c[3].metric("Median pendapatan", f"${df['Annual Income (k$)'].median():.0f}k")

    t1, t2, t3 = st.tabs(["Sebaran variabel", "Hubungan antarvariabel", "Tabel data"])
    with t1:
        var = st.segmented_control("Variabel", FEATURES, default=FEATURES[2],
                                   format_func=lambda v: SHORT[v], key="eda_var") or FEATURES[2]
        split = st.toggle("Pisahkan menurut gender", value=True)
        fig = px.histogram(df, x=var, color="Gender" if split else None, nbins=25, barmode="overlay",
                           marginal="box", opacity=0.75,
                           color_discrete_map={"Female": PINK, "Male": VIOLET},
                           color_discrete_sequence=[VIOLET], height=420)
        fig.update_layout(xaxis_title=SHORT[var], yaxis_title="Jumlah pelanggan", bargap=0.05)
        st.plotly_chart(fig, use_container_width=True)
        s = df[var]
        insight(f"{SHORT[var]}: rata-rata {s.mean():.1f}, median {s.median():.1f}, "
                f"simpangan baku {s.std():.1f}, skewness {s.skew():.2f}. "
                + ("Sebarannya cukup lebar dan tidak membentuk satu puncak tegas, petunjuk awal bahwa "
                   "pelanggan memang terbagi ke beberapa kelompok." if var != "Age" else
                   "Pelanggan didominasi usia 20–40-an, dengan ekor ke kanan."))
    with t2:
        cluster_view(df.assign(Gender=df.Gender), "Gender", {"Female": PINK, "Male": VIOLET}, "eda")
        corr = df[FEATURES].corr(method="spearman")
        fig = px.imshow(corr.rename(index=SHORT, columns=SHORT), text_auto=".2f",
                        color_continuous_scale=[[0, PINK], [0.5, "white"], [1, VIOLET]],
                        zmin=-1, zmax=1, height=330)
        fig.update_layout(coloraxis_showscale=False, title="Korelasi Spearman")
        st.plotly_chart(fig, use_container_width=True)
        insight("Pada plot Pendapatan × Spending terlihat pola seperti tanda '+' dengan lima gerombolan, "
                "salah satu alasan dataset ini populer untuk clustering. Korelasi antarvariabel lemah, "
                "kecuali usia dan spending score yang negatif: pelanggan lebih tua cenderung lebih "
                "jarang berbelanja besar.")
    with t3:
        st.dataframe(df, use_container_width=True, height=420, hide_index=True)


# --- Halaman: Lab K-Means ----------------------------------------------------
# Slider k, kurva metrik terhadap k, scatter segmen.
def page_kmeans():
    st.title("Lab K-Means")
    st.markdown('<p class="lead">Geser k dan lihat bagaimana segmen terbentuk. K dipilih dengan '
                'Silhouette tertinggi pada rentang 2–10.</p>', unsafe_allow_html=True)
    left, right = st.columns([1, 2.2])
    with left:
        k = st.slider("Jumlah cluster k", 2, 10, K_BEST)
        m = st.segmented_control("Kurva metrik", ["Silhouette", "DBI", "CH", "DBCV", "Inertia"],
                                 default="Silhouette", key="km_curve") or "Silhouette"
        row = TK[TK.k == k].iloc[0]
        a, b = st.columns(2)
        a.metric("Silhouette", fmt(row.Silhouette))
        b.metric("DBI", fmt(row.DBI))
        a.metric("CH", fmt(row.CH, 1))
        b.metric("DBCV", fmt(row.DBCV))
        fig = go.Figure(go.Scatter(x=TK.k, y=TK[m], mode="lines+markers",
                                   line=dict(color=VIOLET, width=3), marker=dict(size=8)))
        fig.add_trace(go.Scatter(x=[k], y=[row[m]], mode="markers",
                                 marker=dict(size=16, color=PINK, line=dict(color="white", width=2))))
        fig.update_layout(showlegend=False, height=260, xaxis_title="k", yaxis_title=m,
                          margin=dict(t=10))
        st.plotly_chart(fig, use_container_width=True)
    with right:
        lab, _ = get_kmeans(X, k)
        names = seg_names(lab, df)
        cmap = seg_color_map(lab, names)
        cluster_view(df.assign(Segmen=[names[s] for s in lab]), "Segmen", cmap, "km")

    best_dbcv_k = int(TK.loc[TK.DBCV.idxmax(), "k"])
    note = ("Ini k terbaik menurut Silhouette." if k == K_BEST else
            f"k terbaik menurut Silhouette adalah {K_BEST}.")
    insight(f"Untuk k = {k}, Silhouette = {fmt(row.Silhouette)}. {note} Perhatikan bahwa metrik lain "
            f"tidak selalu setuju: DBI terbaik di k = {int(TK.loc[TK.DBI.idxmin(), 'k'])}, "
            f"CH di k = {int(TK.loc[TK.CH.idxmax(), 'k'])}, dan DBCV di k = {best_dbcv_k}. "
            f"Bahkan untuk memilih k saja, juri yang berbeda memberi jawaban berbeda.")


# --- Halaman: Lab DBSCAN -----------------------------------------------------
# Slider eps & min_samples, peta DBCV grid tuning, grafik k-distance.
def page_dbscan():
    st.title("Lab DBSCAN")
    st.markdown('<p class="lead">DBSCAN mencari gerombolan padat dan membiarkan pelanggan yang '
                'terisolasi sebagai noise. Parameter dituning dengan DBCV, dengan syarat noise ≤ 20% '
                'dan minimal 2 cluster.</p>', unsafe_allow_html=True)
    eps_vals = sorted(GRID.eps.unique())
    left, right = st.columns([1, 2.2])
    with left:
        eps = st.select_slider("eps (radius tetangga, skala z)", eps_vals, value=EPS_BEST)
        ms = st.slider("min_samples", 3, 10, MS_BEST)
        lab, status = get_dbscan(X, eps, ms)
        nc = len(set(lab) - {-1})
        a, b = st.columns(2)
        a.metric("Cluster", nc)
        b.metric("Noise", f"{(lab == -1).mean():.0%}")
        a.metric("DBCV", fmt(dbcv(X, lab) if nc >= 2 else np.nan))
        b.metric("Titik core", int((status == "Core").sum()))
        if (lab == -1).mean() > 0.2:
            st.warning("Noise di atas 20%, kombinasi ini tidak lolos syarat tuning.")
        if nc < 2:
            st.warning("Kurang dari 2 cluster, metrik tidak bisa dihitung.")
    with right:
        names = seg_names(lab, df)
        cmap = seg_color_map(lab, names)
        dfp = df.assign(Cluster=[names[s] for s in lab], Status=status)
        cluster_view(dfp, "Cluster", cmap, "db", symbol="Status")

    t1, t2 = st.tabs(["Peta DBCV (grid tuning)", "Grafik k-distance"])
    with t1:
        g = GRID.copy()
        g["DBCV_valid"] = np.where(g.valid, g.DBCV, np.nan)
        piv = g.pivot(index="min_samples", columns="eps", values="DBCV_valid")
        fig = px.imshow(piv, color_continuous_scale=["#FBE9F4", "#C7A9F8", VIOLET, "#3B2A85"],
                        aspect="auto", text_auto=".2f", height=380,
                        labels=dict(color="DBCV", x="eps", y="min_samples"))
        fig.add_trace(go.Scatter(x=[eps], y=[ms], mode="markers", showlegend=False,
                                 marker=dict(symbol="square-open", size=34, color=PINK,
                                             line=dict(width=3))))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Sel kosong = tidak lolos syarat (noise > 20% atau cluster < 2). Kotak pink = pilihanmu.")
    with t2:
        nn = NearestNeighbors(n_neighbors=ms).fit(X)
        kd = np.sort(nn.kneighbors(X)[0][:, -1])
        fig = go.Figure(go.Scatter(y=kd, mode="lines", line=dict(color=VIOLET, width=3)))
        fig.add_hline(y=eps, line_dash="dash", line_color=PINK,
                      annotation_text=f"eps = {eps}", annotation_position="top left")
        fig.update_layout(height=330, xaxis_title="Pelanggan (diurutkan)",
                          yaxis_title=f"Jarak ke tetangga ke-{ms}")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Pelanggan di atas garis putus-putus tidak punya cukup tetangga dalam radius eps, "
                   "sehingga berpotensi menjadi noise.")

    insight(f"Konfigurasi terbaik: eps = {EPS_BEST}, min_samples = {MS_BEST}, menghasilkan "
            f"{len(set(DB_LAB) - {-1})} cluster dan {(DB_LAB == -1).mean():.0%} noise. DBSCAN tidak "
            f"menemukan {K_BEST} segmen seperti K-Means: kepadatan data 200 pelanggan tidak cukup merata "
            f"untuk memisahkan semuanya, dan pelanggan di pinggiran gerombolan dilepas sebagai noise. "
            f"Petakan sendiri di grid: wilayah dengan DBCV tinggi sempit, jadi DBSCAN cukup sensitif "
            f"terhadap parameter.", pink=True)


# --- Halaman: Arena metrik ---------------------------------------------------
# Evaluasi multi-kriteria K-Means vs DBSCAN dengan dua protokol noise.
def page_arena():
    st.title("Arena metrik")
    st.markdown('<p class="lead">Kedua metode diadu dalam kondisi terbaiknya masing-masing, lalu '
                'dinilai oleh empat juri. Ganti protokol noise dan lihat apakah pemenangnya '
                'berubah.</p>', unsafe_allow_html=True)
    prot = protocol_picker("arena_prot")
    with st.expander("Ubah konfigurasi yang diadu"):
        c1, c2, c3 = st.columns(3)
        k = c1.slider("k K-Means", 2, 10, K_BEST, key="ar_k")
        eps = c2.select_slider("eps DBSCAN", sorted(GRID.eps.unique()), value=EPS_BEST, key="ar_eps")
        ms = c3.slider("min_samples", 3, 10, MS_BEST, key="ar_ms")
    lk, _ = get_kmeans(X, k)
    ld, _ = get_dbscan(X, eps, ms)
    ek, ed = evaluate(X, lk, prot), evaluate(X, ld, prot)

    rows = []
    for m in METRICS:
        rows.append({"Metrik": m, "Keluarga": "Kepadatan" if m == "DBCV" else "Centroid",
                     "Arah": "↑ tinggi lebih baik" if HIGHER_BETTER[m] else "↓ rendah lebih baik",
                     "K-Means": ek[m], "DBSCAN": ed[m], "Pemenang": winner(ek[m], ed[m], m)})
    tab = pd.DataFrame(rows)

    cols = st.columns(4)
    for c, r in zip(cols, rows):
        c.metric(r["Metrik"], r["Pemenang"],
                 help=f"K-Means {fmt(r['K-Means'])} vs DBSCAN {fmt(r['DBSCAN'])}")

    # grafik: skor relatif (dinormalisasi agar 4 metrik bisa dibandingkan)
    rel = []
    for r in rows:
        a, b = r["K-Means"], r["DBSCAN"]
        if np.isnan(a) or np.isnan(b):
            continue
        if not HIGHER_BETTER[r["Metrik"]]:
            a, b = -a, -b
        lo, hi = min(a, b), max(a, b)
        span = hi - lo if hi > lo else 1
        rel += [{"Metrik": r["Metrik"], "Metode": "K-Means", "Skor": (a - lo) / span * 0.8 + 0.2},
                {"Metrik": r["Metrik"], "Metode": "DBSCAN", "Skor": (b - lo) / span * 0.8 + 0.2}]
    fig = px.bar(pd.DataFrame(rel), x="Metrik", y="Skor", color="Metode", barmode="group",
                 color_discrete_map=ALGO_COLORS, height=340)
    fig.update_layout(yaxis=dict(showticklabels=False, title="Siapa lebih baik (relatif)"),
                      legend=dict(orientation="h", y=1.12, title=None))
    c1, c2 = st.columns([1.3, 1])
    c1.plotly_chart(fig, use_container_width=True)
    c2.dataframe(tab.style.format({"K-Means": "{:.3f}", "DBSCAN": "{:.3f}"}),
                 hide_index=True, use_container_width=True)

    centroid_w = [r["Pemenang"] for r in rows if r["Metrik"] != "DBCV"]
    dbcv_w = rows[3]["Pemenang"]
    insight(f"Dengan {PROT_TXT[prot]}: juri berbasis centroid memilih "
            f"<b>{', '.join(sorted(set(centroid_w)))}</b>, sedangkan DBCV memilih <b>{dbcv_w}</b>. "
            + ("Ketika noise dipaksa menjadi satu cluster, noise yang tersebar di mana-mana membuat "
               "cluster palsu yang sangat tidak kompak, sehingga skor centroid DBSCAN anjlok. "
               if prot == "cluster" else
               "Ketika noise dibuang, DBSCAN hanya dinilai pada pelanggan yang 'mudah' dikelompokkan. "
               "Ini memberi DBSCAN keuntungan yang tidak dimiliki K-Means, yang wajib menempatkan "
               "semua pelanggan. ")
            + "Pola ini sejalan dengan Yerbury dkk. (2024): indeks validitas cenderung memihak metode "
              "yang asumsi strukturnya sama dengan indeksnya.")


# --- Halaman: Uji ketahanan --------------------------------------------------
# Subsampling 80% sebanyak B kali, proporsi kemenangan per metrik.
def page_robust():
    st.title("Uji ketahanan")
    st.markdown(f'<p class="lead">Apakah pemenangnya tetap sama jika datanya sedikit berubah? '
                f'Sebanyak B kali diambil 80% pelanggan secara acak, lalu K-Means (k = {K_BEST}) dan '
                f'DBSCAN (eps = {EPS_BEST}, min_samples = {MS_BEST}) dijalankan ulang dan dinilai.</p>',
                unsafe_allow_html=True)
    c1, c2 = st.columns([1, 1])
    with c1:
        B = st.segmented_control("Jumlah pengulangan B", [50, 100, 200], default=200, key="rb_B") or 200
    with c2:
        prot = protocol_picker("rb_prot")
    rb = get_robust(X, K_BEST, EPS_BEST, MS_BEST, 200)
    rb = rb[rb.b < B]
    sub = rb[rb.protokol == prot]

    rate = (sub.groupby("metrik").pemenang.value_counts(normalize=True)
            .rename("Proporsi").reset_index())
    rate["metrik"] = pd.Categorical(rate["metrik"], METRICS, ordered=True)
    fig = px.bar(rate.sort_values("metrik"), y="metrik", x="Proporsi", color="pemenang",
                 orientation="h", color_discrete_map=ALGO_COLORS, text_auto=".0%", height=320)
    fig.update_layout(xaxis_tickformat=".0%", yaxis_title=None, xaxis_title="Proporsi kemenangan",
                      legend=dict(orientation="h", y=1.15, title=None), barmode="stack")
    fig.update_yaxes(categoryorder="array", categoryarray=METRICS[::-1])
    st.plotly_chart(fig, use_container_width=True)

    m = st.segmented_control("Lihat sebaran skor", METRICS, default="Silhouette", key="rb_m") or "Silhouette"
    long = sub[sub.metrik == m].melt(id_vars="b", value_vars=["K-Means", "DBSCAN"],
                                     var_name="Metode", value_name="Skor")
    fig = px.violin(long, x="Metode", y="Skor", color="Metode", box=True, points="all",
                    color_discrete_map=ALGO_COLORS, height=360)
    fig.update_traces(marker=dict(size=3, opacity=0.4))
    fig.update_layout(showlegend=False, yaxis_title=m, xaxis_title=None)
    c1, c2 = st.columns([1.4, 1])
    c1.plotly_chart(fig, use_container_width=True)
    with c2:
        st.metric("Rata-rata noise DBSCAN di subsampel", f"{sub.noise_pct.mean():.0f}%",
                  help=f"Di data penuh hanya {(DB_LAB == -1).mean():.0%}")
        nc = rb.drop_duplicates("b").n_cluster_dbscan
        st.metric("Jumlah cluster DBSCAN berubah-ubah", f"{nc.min()}–{nc.max()}",
                  help="Rentang jumlah cluster yang ditemukan DBSCAN di seluruh subsampel")

    r = sub.groupby("metrik").apply(lambda g: (g.pemenang == "K-Means").mean(), include_groups=False)
    flip = [mm for mm in METRICS if 0.2 < r.get(mm, 0) < 0.8]
    full = {mm: winner(evaluate(X, KM_LAB, prot)[mm], evaluate(X, DB_LAB, prot)[mm], mm)
            for mm in METRICS}
    reversed_ = [mm for mm in METRICS if
                 (r.get(mm, 0) >= 0.5) != (full[mm] == "K-Means")]
    txt = f"Dari {B} subsampel ({PROT_TXT[prot]}), K-Means menang Silhouette di {r['Silhouette']:.0%} " \
          f"pengulangan dan DBCV di {r['DBCV']:.0%} pengulangan. "
    if reversed_:
        txt += (f"<b>Mengejutkan:</b> untuk {', '.join(reversed_)}, pemenang mayoritas di subsampel "
                f"berbeda dengan pemenang di data penuh. ")
    if flip:
        txt += f"Metrik {', '.join(flip)} tidak memberi pemenang yang konsisten (menang 20–80%). "
    sd = sub[sub.metrik == "Silhouette"][["K-Means", "DBSCAN"]].std()
    txt += (f"Skor DBSCAN juga jauh lebih berfluktuasi (simpangan baku Silhouette {sd['DBSCAN']:.3f} vs "
            f"{sd['K-Means']:.3f} untuk K-Means). ")
    if prot == "buang":
        txt += ("Penyebabnya: dengan eps tetap, data yang lebih jarang membuat noise DBSCAN naik, "
                "dan karena noise dibuang, DBSCAN makin hanya dinilai pada inti gerombolan yang rapi.")
    else:
        txt += "Saat noise tidak boleh dibuang, keunggulan K-Means pada metrik centroid sangat stabil."
    insight(txt)


# --- Halaman: Uji sensitivitas -----------------------------------------------
# Heatmap pemenang untuk variasi k, eps, dan min_samples.
def page_sens():
    st.title("Uji sensitivitas")
    st.markdown('<p class="lead">Kalau parameternya digeser sedikit, apakah pemenangnya ikut '
                'berubah? Setiap sel di peta adalah satu kombinasi eps × min_samples DBSCAN yang '
                'diadu melawan K-Means dengan k pilihanmu.</p>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1, 1, 1])
    with c1:
        k = st.slider("k K-Means", 3, 9, K_BEST, key="sn_k")
    with c2:
        m = st.segmented_control("Metrik", METRICS, default="Silhouette", key="sn_m") or "Silhouette"
    with c3:
        prot = protocol_picker("sn_prot")
    eps_vals = tuple(np.round(np.arange(0.40, 0.81, 0.05), 2))
    ms_vals = tuple(range(3, 11))
    s = get_sens(X, tuple(range(3, 10)), eps_vals, ms_vals, prot)
    s = s[(s.k == k) & (s.metrik == m)].copy()
    s["kode"] = s.pemenang.map({"K-Means": 1, "DBSCAN": 0, "—": np.nan})
    piv = s.pivot(index="min_samples", columns="eps", values="kode")
    txt = s.assign(t=s.pemenang.str.replace("K-Means", "KM").str.replace("DBSCAN", "DB")
                   + "<br>" + s.noise_pct.round(0).astype(int).astype(str) + "%")
    tpiv = txt.pivot(index="min_samples", columns="eps", values="t")
    fig = go.Figure(go.Heatmap(z=piv.values, x=[f"{e:.2f}" for e in piv.columns], y=piv.index,
                               text=tpiv.values, texttemplate="%{text}",
                               colorscale=[[0, PINK], [1, VIOLET]], zmin=0, zmax=1,
                               showscale=False, xgap=3, ygap=3,
                               hovertemplate="eps %{x}, min_samples %{y}<br>%{text}<extra></extra>"))
    fig.update_layout(height=430, xaxis_title="eps", yaxis_title="min_samples",
                      xaxis_type="category")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Ungu = K-Means menang, pink = DBSCAN menang, kosong = DBSCAN < 2 cluster. "
               "Angka di bawah = persen noise DBSCAN.")
    sv = s[s.pemenang != "—"]
    share = (sv.pemenang == "K-Means").mean() if len(sv) else np.nan
    nz_db = sv[sv.pemenang == "DBSCAN"].noise_pct.mean()
    nz_km = sv[sv.pemenang == "K-Means"].noise_pct.mean()
    insight(f"Dengan k = {k} dan metrik {m} ({PROT_TXT[prot]}), K-Means menang di <b>{share:.0%}</b> "
            f"kombinasi parameter DBSCAN. "
            + ("Hampir mutlak, jadi untuk juri ini kesimpulannya tahan terhadap perubahan parameter. "
               if share > 0.85 else
               "Hampir semuanya kalah, jadi juri ini konsisten memihak DBSCAN. " if share < 0.15 else
               "Pemenangnya berganti tergantung parameter, jadi klaim 'metode terbaik' rapuh di sini. ")
            + (f"Perhatikan polanya: saat DBSCAN menang, rata-rata noise-nya {nz_db:.0f}%, saat kalah "
               f"{nz_km:.0f}%. " if (prot == "buang" and not np.isnan(nz_db) and not np.isnan(nz_km)) else "")
            + "Coba geser k dan ganti juri untuk melihat seberapa jauh kesimpulan bisa berubah.")


# --- Halaman: Derajat keanggotaan FCM ----------------------------------------
# Kategori inti / transisi / perbatasan, segmen solid vs kabur.
def page_fcm():
    st.title("Derajat keanggotaan (Fuzzy C-Means)")
    st.markdown(f'<p class="lead">K-Means memaksa setiap pelanggan masuk tepat satu segmen. FCM '
                f'memberi tiap pelanggan derajat keanggotaan di semua segmen (c = {K_BEST}, sama '
                f'dengan K-Means). Derajat tertinggi menunjukkan seberapa yakin pelanggan itu milik '
                f'segmennya.</p>', unsafe_allow_html=True)
    c1, c2 = st.columns([1.2, 1])
    with c1:
        lo, hi = st.slider("Batas kategori (perbatasan < bawah ≤ transisi < atas ≤ inti)",
                           0.3, 0.95, (0.5, 0.7), step=0.05)
    with c2:
        m = st.select_slider("Fuzzifier m", [1.5, 1.75, 2.0, 2.5, 3.0], value=2.0,
                             help="Rancangan penelitian memakai m = 2. Makin besar m, makin kabur.")
    _, U = get_fcm(X, K_BEST, m, KM_CEN)
    umax = U.max(1)
    cat = classify_membership(umax, hi, lo)
    dfp = df.assign(Segmen=[KM_NAMES[s] for s in KM_LAB], Keanggotaan=umax.round(3), Kategori=cat)

    c = st.columns(3)
    for col, kname in zip(c, ["Inti", "Transisi", "Perbatasan"]):
        col.metric(f"Pelanggan {kname.lower()}", f"{(cat == kname).sum()} ({(cat == kname).mean():.0%})")

    t1, t2, t3 = st.tabs(["Peta pelanggan", "Segmen solid vs kabur", "Periksa satu pelanggan"])
    with t1:
        cl, cr = st.columns([2.2, 1])
        with cl:
            cluster_view(dfp, "Kategori", CAT_COLORS, "fcm")
        with cr:
            fig = px.histogram(dfp, x="Keanggotaan", color="Kategori", nbins=30,
                               color_discrete_map=CAT_COLORS, height=420,
                               category_orders={"Kategori": list(CAT_COLORS)})
            fig.add_vline(x=lo, line_dash="dot", line_color=MUTED)
            fig.add_vline(x=hi, line_dash="dot", line_color=MUTED)
            fig.update_layout(showlegend=False, yaxis_title="Jumlah", xaxis_title="Derajat tertinggi")
            st.plotly_chart(fig, use_container_width=True)
        insight("Pelanggan perbatasan (pink) tidak tersebar acak. Mereka ada di tepi gerombolan dan di "
                "area tempat dua segmen bertumpuk, misalnya pojok pendapatan rendah dan spending rendah "
                "yang dibelah K-Means menurut usia (coba tampilan 3D atau Usia × Spending). Mereka "
                "'dipaksa' masuk satu segmen padahal mirip dengan dua segmen atau lebih.", pink=True)
    with t2:
        ct = pd.crosstab(dfp.Segmen, dfp.Kategori, normalize="index").reindex(
            columns=list(CAT_COLORS), fill_value=0)
        ct = ct.sort_values("Inti")
        fig = go.Figure()
        for kname in CAT_COLORS:
            fig.add_bar(y=ct.index, x=ct[kname], name=kname, orientation="h",
                        marker_color=CAT_COLORS[kname], text=(ct[kname] * 100).round(0).astype(int).astype(str) + "%",
                        textposition="inside")
        fig.update_layout(barmode="stack", height=380, xaxis_tickformat=".0%",
                          legend=dict(orientation="h", y=1.1), xaxis_title=None)
        st.plotly_chart(fig, use_container_width=True)
        solid, fuzzy = ct["Inti"].idxmax(), ct["Perbatasan"].idxmax()
        insight(f"Segmen paling solid: <b>{solid}</b> ({ct.loc[solid, 'Inti']:.0%} pelanggannya inti). "
                f"Segmen paling kabur: <b>{fuzzy}</b> ({ct.loc[fuzzy, 'Perbatasan']:.0%} pelanggannya "
                f"perbatasan). Strategi pemasaran untuk segmen yang kabur sebaiknya tidak terlalu "
                f"spesifik, karena banyak anggotanya juga mirip segmen lain.")
    with t3:
        cid = st.selectbox("Pilih CustomerID", df.CustomerID.tolist(),
                           index=int(np.argmin(umax)),
                           help="Default: pelanggan dengan derajat keanggotaan paling rendah")
        i = int(np.where(df.CustomerID == cid)[0][0])
        mem = pd.DataFrame({"Segmen": [KM_NAMES[j] for j in range(K_BEST)], "Derajat": U[i]})
        mem = mem.sort_values("Derajat")
        fig = px.bar(mem, x="Derajat", y="Segmen", orientation="h", text_auto=".2f", height=320,
                     color_discrete_sequence=[VIOLET])
        fig.update_layout(xaxis_range=[0, 1], yaxis_title=None)
        cl, cr = st.columns([1, 1.6])
        r = df.iloc[i]
        cl.markdown(f"**Pelanggan {cid}**, {'perempuan' if r.Gender == 'Female' else 'laki-laki'}, "
                    f"{r.Age} tahun, pendapatan ${r['Annual Income (k$)']}k, spending score "
                    f"{r['Spending Score (1-100)']}.")
        cl.markdown(f"Segmen K-Means: **{KM_NAMES[KM_LAB[i]]}**  \nKategori: **{cat[i]}** "
                    f"(derajat {umax[i]:.2f})  \nStatus DBSCAN: **{DB_STATUS[i]}**")
        top2 = mem.tail(2)
        cl.caption(f"Dua segmen terdekat: {top2.Segmen.iloc[1]} ({top2.Derajat.iloc[1]:.2f}) dan "
                   f"{top2.Segmen.iloc[0]} ({top2.Derajat.iloc[0]:.2f}).")
        cr.plotly_chart(fig, use_container_width=True)


# --- Halaman: Kesepakatan FCM–DBSCAN -----------------------------------------
# Tabel silang, chi-square, Cramér's V.
def page_agree():
    st.title("Kesepakatan FCM dan DBSCAN")
    st.markdown('<p class="lead">Dua alat dengan logika berbeda: FCM mengukur kedekatan ke pusat '
                'segmen, DBSCAN mengukur kepadatan sekitar. Jika keduanya sepakat menandai pelanggan '
                'yang sama sebagai "pinggiran", temuan pelanggan perbatasan makin meyakinkan.</p>',
                unsafe_allow_html=True)
    mode = st.segmented_control("Status DBSCAN", ["Core / Border / Noise", "Masuk cluster / Noise"],
                                default="Core / Border / Noise", key="ag_mode") or "Core / Border / Noise"
    _, U = get_fcm(X, K_BEST, 2.0, KM_CEN)
    cat = classify_membership(U.max(1))
    status = DB_STATUS if mode.startswith("Core") else np.where(DB_STATUS == "Noise", "Noise", "Masuk cluster")
    tab = pd.crosstab(pd.Categorical(cat, ["Inti", "Transisi", "Perbatasan"]), status)
    tab.index.name, tab.columns.name = "FCM", "DBSCAN"
    res = chi_square_cramer(tab)

    c = st.columns(4)
    c[0].metric("Chi-square", f"{res['chi2']:.2f}", help=f"df = {res['dof']}")
    c[1].metric("p-value", f"{res['p']:.2e}")
    c[2].metric(f"Cramér's V, {cramer_label(res['cramer_v'])}", f"{res['cramer_v']:.3f}")
    c[3].metric("Sel ekspektasi < 5", f"{res['pct_expected_lt5']:.0f}%",
                help="Syarat chi-square: idealnya ≤ 20% sel dengan frekuensi harapan < 5")

    cl, cr = st.columns([1, 1])
    pct = tab.div(tab.sum(axis=1), axis=0)
    fig = px.imshow(pct, text_auto=".0%", aspect="auto", height=340,
                    color_continuous_scale=["white", "#C7A9F8", VIOLET])
    fig.update_layout(coloraxis_showscale=False, title="Persentase per baris (kategori FCM)")
    cl.plotly_chart(fig, use_container_width=True)
    noise_by = tab.get("Noise", pd.Series(0, tab.index))
    share_noise = noise_by / noise_by.sum() if noise_by.sum() else noise_by
    fig = px.pie(values=noise_by.values, names=noise_by.index, hole=0.6, height=340,
                 color=noise_by.index, color_discrete_map=CAT_COLORS)
    fig.update_layout(title="Siapa noise DBSCAN menurut FCM?", legend=dict(orientation="h", y=-0.1))
    cr.plotly_chart(fig, use_container_width=True)

    sig = "signifikan" if res["p"] < 0.05 else "tidak signifikan"
    insight(f"Hubungan kategori FCM dan status DBSCAN {sig} (p = {res['p']:.1e}) dengan kekuatan "
            f"<b>{cramer_label(res['cramer_v'])}</b> (V = {res['cramer_v']:.2f}). "
            f"Sebanyak {pct.loc['Inti'].get('Core', pct.loc['Inti'].get('Masuk cluster', 0)):.0%} pelanggan inti FCM "
            f"adalah titik core/anggota cluster DBSCAN, sedangkan {share_noise.get('Inti', 0):.0%} noise DBSCAN "
            f"saja yang berstatus inti di FCM. Artinya dua metode dengan logika berbeda <b>cukup sepakat</b> "
            f"soal siapa yang berada di pinggiran, meski tidak identik: FCM melihat 'di antara dua segmen', "
            f"DBSCAN melihat 'jauh dari keramaian'.")
    with st.expander("Tabel frekuensi dan frekuensi harapan"):
        c1, c2 = st.columns(2)
        c1.dataframe(tab, use_container_width=True)
        c2.dataframe(res["expected"].round(1), use_container_width=True)


# --- Halaman: Profil dan rekomendasi -----------------------------------------
# Kartu segmen, Kruskal-Wallis, post-hoc Dunn (Bonferroni).
def page_profile():
    st.title("Profil segmen dan rekomendasi")
    st.markdown(f'<p class="lead">Segmen K-Means (k = {K_BEST}) diprofilkan. Agar profil tidak '
                f'tercampur pelanggan yang ragu-ragu, kamu bisa memakai pelanggan inti saja.</p>',
                unsafe_allow_html=True)
    _, U = get_fcm(X, K_BEST, 2.0, KM_CEN)
    cat = classify_membership(U.max(1))
    only_core = st.toggle("Gunakan pelanggan inti saja (derajat FCM ≥ 0,7)", value=True)
    d = df.assign(Segmen=[KM_NAMES[s] for s in KM_LAB], Kategori=cat)
    dp = d[d.Kategori == "Inti"] if only_core else d
    cmap = seg_color_map(KM_LAB, KM_NAMES)

    # kartu segmen
    prof = dp.groupby("Segmen").agg(n=("CustomerID", "size"), Usia=("Age", "median"),
                                    Pendapatan=("Annual Income (k$)", "median"),
                                    Spending=("Spending Score (1-100)", "median"),
                                    Perempuan=("Gender", lambda g: (g == "Female").mean()))
    prof = prof.sort_values("Spending", ascending=False)
    total = d.Segmen.value_counts()
    cols = st.columns(3)
    for i, (name, r) in enumerate(prof.iterrows()):
        warn = ""
        if only_core and r.n < 5:
            warn = (f'<div class="warn">Hanya {int(r.n)} pelanggan inti: segmen ini kabur, '
                    f'profilnya lebih aman dibaca dari seluruh anggota (matikan toggle).</div>')
        with cols[i % 3]:
            st.markdown(f"""<div class="segcard">
              <h4><span class="dot" style="background:{cmap.get(name, VIOLET)}"></span>{name}</h4>
              <div class="meta">{int(r.n)} dari {total[name]} anggota, median usia {r.Usia:.0f},
              pendapatan ${r.Pendapatan:.0f}k, spending {r.Spending:.0f}, {r.Perempuan:.0%} perempuan</div>
              <div class="reco">{reco_for(name)}</div>{warn}</div>""", unsafe_allow_html=True)
            st.write("")

    t1, t2 = st.tabs(["Perbandingan antarsegmen", "Uji beda (Kruskal-Wallis + Dunn)"])
    with t1:
        var = st.segmented_control("Variabel", FEATURES, default=FEATURES[1],
                                   format_func=lambda v: SHORT[v], key="pf_var") or FEATURES[1]
        fig = px.box(dp, x="Segmen", y=var, color="Segmen", points="all", color_discrete_map=cmap,
                     category_orders={"Segmen": list(prof.index)}, height=420)
        fig.update_layout(showlegend=False, xaxis_title=None, yaxis_title=SHORT[var])
        st.plotly_chart(fig, use_container_width=True)
    with t2:
        rows, dunn = [], {}
        for f in FEATURES:
            r = kruskal_dunn(dp, f, "Segmen")
            dunn[f] = r["dunn"]
            rows.append({"Variabel": SHORT[f], "H": r["H"], "p-value": r["p"],
                         "Effect size ε²": r["eps2"]})
        kw = pd.DataFrame(rows)
        st.dataframe(kw.style.format({"H": "{:.2f}", "p-value": "{:.2e}", "Effect size ε²": "{:.2f}"}),
                     hide_index=True, use_container_width=True)
        var = st.segmented_control("Post-hoc Dunn untuk", FEATURES, default=FEATURES[2],
                                   format_func=lambda v: SHORT[v], key="pf_dunn") or FEATURES[2]
        P = dunn[var]
        fig = px.imshow(P, text_auto=".3f", height=430, aspect="auto",
                        color_continuous_scale=[[0, VIOLET], [0.05, "#C7A9F8"], [0.0501, "#F7F4FC"], [1, "white"]],
                        zmin=0, zmax=1)
        fig.update_layout(coloraxis_showscale=False,
                          title=f"p-value Dunn (Bonferroni), {SHORT[var]}")
        st.plotly_chart(fig, use_container_width=True)
        n_pairs = int((np.triu(P.values, 1) < 0.05).sum())
        tot = int(len(P) * (len(P) - 1) / 2)
        ns_pairs = [(P.index[i], P.columns[j]) for i in range(len(P)) for j in range(i + 1, len(P))
                    if P.iloc[i, j] >= 0.05]
        txt = (f"Ketiga variabel berbeda signifikan antarsegmen (Kruskal-Wallis, semua p < 0,001), dengan "
               f"effect size besar. Untuk {SHORT[var]}, {n_pairs} dari {tot} pasangan segmen berbeda "
               f"signifikan. ")
        if ns_pairs:
            ex = "; ".join(f"{a} vs {b}" for a, b in ns_pairs[:3])
            txt += (f"Pasangan yang <b>tidak</b> berbeda (misalnya {ex}) justru informatif: segmen itu "
                    f"dibedakan oleh variabel lain, bukan oleh {SHORT[var].lower()}.")
        insight(txt)


# --- Halaman: Kesimpulan -----------------------------------------------------
# Rangkuman jawaban rumusan masalah, dihitung otomatis dari hasil.
def page_conclusion():
    st.title("Kesimpulan")
    rb = get_robust(X, K_BEST, EPS_BEST, MS_BEST, 200)
    rate = rb.groupby(["protokol", "metrik"]).apply(
        lambda g: (g.pemenang == "K-Means").mean(), include_groups=False).unstack()
    _, U = get_fcm(X, K_BEST, 2.0, KM_CEN)
    cat = classify_membership(U.max(1))
    tab = pd.crosstab(cat, DB_STATUS)
    res = chi_square_cramer(tab)
    d = df.assign(Segmen=[KM_NAMES[s] for s in KM_LAB], Kategori=cat)
    ct = pd.crosstab(d.Segmen, d.Kategori, normalize="index")
    ek, ed = evaluate(X, KM_LAB, "buang"), evaluate(X, DB_LAB, "buang")

    st.subheader("1. Pemenang bergantung pada juri")
    st.markdown(
        f"Pada data penuh, K-Means (k = {K_BEST}) unggul di Silhouette ({ek['Silhouette']:.3f} vs "
        f"{ed['Silhouette']:.3f}), DBI, dan CH, sedangkan DBSCAN unggul di DBCV ({ed['DBCV']:.3f} vs "
        f"{ek['DBCV']:.3f}). Klaim 'K-Means terbaik' pada penelitian sebelumnya lebih tepat dibaca "
        f"sebagai 'K-Means terbaik menurut indeks berbasis centroid'.")
    st.subheader("2. Kesimpulan rapuh terhadap protokol dan sampel")
    st.markdown(
        f"Saat noise dibuang, K-Means hanya memenangkan Silhouette di {rate.loc['buang', 'Silhouette']:.0%} "
        f"subsampel dan DBI di {rate.loc['buang', 'DBI']:.0%}, berbalik dari hasil data penuh. Saat noise "
        f"diperlakukan sebagai cluster, K-Means menang Silhouette, DBI, dan CH di "
        f"{rate.loc['cluster', ['Silhouette', 'DBI', 'CH']].min():.0%} subsampel. Cara menangani noise "
        f"adalah keputusan metodologis yang menentukan hasil, sehingga wajib dilaporkan.")
    st.subheader("3. Ada pelanggan yang memang tidak punya rumah")
    st.markdown(
        f"Sekitar {(cat == 'Perbatasan').mean():.0%} pelanggan berstatus perbatasan dan "
        f"{(cat == 'Transisi').mean():.0%} transisi menurut FCM. FCM dan DBSCAN cukup sepakat dalam "
        f"menandai mereka (Cramér's V = {res['cramer_v']:.2f}, {cramer_label(res['cramer_v'])}). "
        f"Segmen paling solid adalah {ct['Inti'].idxmax()}, yang paling kabur {ct['Perbatasan'].idxmax()}.")
    st.subheader("4. Implikasi praktis")
    st.markdown(
        "Pengelola mall sebaiknya menyusun strategi berdasarkan pelanggan inti tiap segmen, lalu "
        "memperlakukan pelanggan perbatasan dengan pendekatan yang lebih umum atau personal, bukan "
        "menempelkan label segmen yang belum tentu cocok. Untuk peneliti: laporkan lebih dari satu "
        "keluarga metrik, sebutkan protokol noise, dan uji ketahanan sebelum menyatakan satu metode "
        "sebagai yang terbaik.")
    insight("Keterbatasan: data hanya 200 pelanggan dan 3 variabel, sehingga DBSCAN sulit menemukan "
            "kepadatan yang merata; hasil subsampling memakai parameter tetap dari data penuh. "
            "Penelitian lanjutan dapat menambah variabel perilaku belanja atau mencoba HDBSCAN.", pink=True)



#==============================================================================
# BAGIAN 11. NAVIGASI SIDEBAR
#   Halaman dikelompokkan seperti daftar isi. Ubah judul/ikon menu di sini.
#==============================================================================
pages = {
    "Pengantar": [
        st.Page(page_home, title="Beranda", icon=":material/home:", default=True),
        st.Page(page_eda, title="Data dan eksplorasi", icon=":material/table_chart:", url_path="data"),
    ],
    "Bagian 1: K-Means vs DBSCAN": [
        st.Page(page_kmeans, title="Lab K-Means", icon=":material/scatter_plot:", url_path="lab-kmeans"),
        st.Page(page_dbscan, title="Lab DBSCAN", icon=":material/bubble_chart:", url_path="lab-dbscan"),
        st.Page(page_arena, title="Arena metrik", icon=":material/balance:", url_path="arena"),
        st.Page(page_robust, title="Uji ketahanan", icon=":material/shuffle:", url_path="ketahanan"),
        st.Page(page_sens, title="Uji sensitivitas", icon=":material/tune:", url_path="sensitivitas"),
    ],
    "Bagian 2: Pelanggan perbatasan": [
        st.Page(page_fcm, title="Derajat keanggotaan FCM", icon=":material/blur_on:", url_path="fcm"),
        st.Page(page_agree, title="Kesepakatan FCM–DBSCAN", icon=":material/handshake:", url_path="kesepakatan"),
    ],
    "Penutup": [
        st.Page(page_profile, title="Profil dan rekomendasi", icon=":material/storefront:", url_path="profil"),
        st.Page(page_conclusion, title="Kesimpulan", icon=":material/flag:", url_path="kesimpulan"),
    ],
}
nav = st.navigation(pages)
with st.sidebar:
    st.divider()
    st.caption(f"K-Means k = {K_BEST}  \nDBSCAN eps = {EPS_BEST}, min_samples = {MS_BEST}  \n"
               f"FCM c = {K_BEST}, m = 2")
nav.run()
