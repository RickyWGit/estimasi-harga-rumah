
import streamlit as st
import pandas as pd
import pickle
import json
import matplotlib.pyplot as plt
import shap
import plotly.express as px
import io
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

#KONFIGURASI APLIKASI

st.set_page_config(
    page_title="Estimasi Harga Rumah Jabodetabek",
    page_icon="🏠",
    layout="wide"
)



#STYLE APLIKASI

st.markdown(
    """
    <style>
    :root {
        --app-bg: #17191D;
        --panel-bg: #22262D;
        --panel-soft: #292F38;
        --border-grey: #3A414B;
        --text-main: #E5E7EB;
        --text-muted: #A6ADB7;
        --navy: #263B55;
    }
    .stApp, [data-testid="stAppViewContainer"] {
        background: var(--app-bg) !important;
        color: var(--text-main) !important;
    }
    [data-testid="stHeader"] { background: rgba(23,25,29,0.96) !important; }
    [data-testid="stSidebar"] { background: #20242A !important; }
    [data-testid="stVerticalBlockBorderWrapper"] > div {
        border-color: var(--border-grey) !important;
    }
    h1, h2, h3, h4, p, label, [data-testid="stMarkdownContainer"] {
        color: var(--text-main);
    }
    [data-testid="stCaptionContainer"] { color: var(--text-muted) !important; }
    [data-testid="stExpander"] {
        background: var(--panel-bg) !important;
        border: 1px solid var(--border-grey) !important;
        border-radius: 10px !important;
    }
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary:hover {
        background: var(--panel-soft) !important;
        color: var(--text-main) !important;
    }
    [data-testid="stDataFrame"] { background: var(--panel-bg) !important; }
    [data-testid="stMetric"] {
        background: var(--panel-bg) !important;
        border: 1px solid var(--border-grey) !important;
        padding: 14px;
        border-radius: 10px;
    }
    input, textarea {
        background: #252A32 !important;
        color: var(--text-main) !important;
        border-color: var(--border-grey) !important;
    }
    div.stButton > button[kind="primary"] {
        background: #344B68 !important;
        border-color: #405A7A !important;
        color: #FFFFFF !important;
    }
    div.stButton > button[kind="primary"]:hover {
        background: #405A7A !important;
        border-color: #58769B !important;
    }
    [data-baseweb="select"] > div {
        background: #252A32 !important;
        border-color: var(--border-grey) !important;
        color: var(--text-main) !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Definisi encoder harus tersedia di app.py sebelum pickle.load().
# Pipeline tersimpan mereferensikan class ini sebagai __main__.PropertyFeatureEncoder.
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import KFold
import numpy as np

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import KFold
import pandas as pd
import numpy as np

class PropertyFeatureEncoder(BaseEstimator, TransformerMixin):

    def __init__(self, smoothing=10.0, n_splits=5, random_state=42):
        self.smoothing = smoothing
        self.n_splits = n_splits
        self.random_state = random_state

    def _make_key(self, X):
        return (
            X["kota"].astype(str).str.strip()
            + "||"
            + X["lokasi"].astype(str).str.strip()
        )

    def _build_mapping(self, X, y):
        data = X.copy()
        data["kota_clean"] = data["kota"].astype(str).str.strip()
        data["location_key"] = self._make_key(data)
        data["harga"] = np.asarray(y)

        self.global_mean_ = float(np.mean(y))

        self.city_map_ = {
            city: i
            for i, city in enumerate(sorted(data["kota_clean"].unique()))
        }

        self.city_mean_ = (
            data.groupby("kota_clean")["harga"].mean()
        )

        self.location_stats_ = (
            data.groupby("location_key")["harga"]
            .agg(["mean", "count"])
        )

        self.location_city_ = (
            data.drop_duplicates("location_key")
            .set_index("location_key")["kota_clean"]
        )

        city_prior = self.location_city_.map(self.city_mean_)

        self.location_target_mean_ = (
            self.location_stats_["count"]
            * self.location_stats_["mean"]
            + self.smoothing * city_prior
        ) / (
            self.location_stats_["count"] + self.smoothing
        )

        return self

    def _transform_with_mapping(
        self, X, city_map, city_mean,
        location_mean, location_count, global_mean
    ):
        data = X.copy()

        city_clean = data["kota"].astype(str).str.strip()
        location_key = self._make_key(data)

        kota_encoded = city_clean.map(city_map).fillna(-1)

        city_prior = city_clean.map(city_mean).fillna(global_mean)

        loc_mean = location_key.map(location_mean)
        loc_count = location_key.map(location_count).fillna(0)

        lokasi_encoded = (
            loc_count * loc_mean.fillna(city_prior)
            + self.smoothing * city_prior
        ) / (loc_count + self.smoothing)

        result = data[
            [
                "luas_tanah",
                "luas_bangunan",
                "kamar_tidur",
                "kamar_mandi",
                "lantai",
                "carport"
            ]
        ].copy()

        result["kota_encoded"] = kota_encoded
        result["lokasi_encoded"] = lokasi_encoded

        return result.astype(float)

    def fit(self, X, y):
        return self._build_mapping(X, y)

    def transform(self, X):
        return self._transform_with_mapping(
            X,
            self.city_map_,
            self.city_mean_,
            self.location_target_mean_,
            self.location_stats_["count"],
            self.global_mean_
        )

    def fit_transform(self, X, y=None, **fit_params):
        if y is None:
            raise ValueError("Target harga (y) harus disediakan.")

        X = X.reset_index(drop=True)
        y = np.asarray(y)

        kf = KFold(
            n_splits=self.n_splits,
            shuffle=True,
            random_state=self.random_state
        )

        oof_result = pd.DataFrame(
            index=range(len(X)),
            columns=[
                "luas_tanah",
                "luas_bangunan",
                "kamar_tidur",
                "kamar_mandi",
                "lantai",
                "carport",
                "kota_encoded",
                "lokasi_encoded"
            ]
        )

        for train_idx, val_idx in kf.split(X):
            X_fold_train = X.iloc[train_idx]
            y_fold_train = y[train_idx]
            X_fold_val = X.iloc[val_idx]

            temp_encoder = PropertyFeatureEncoder(
                smoothing=self.smoothing,
                n_splits=self.n_splits,
                random_state=self.random_state
            )

            temp_encoder.fit(X_fold_train, y_fold_train)

            oof_result.iloc[val_idx] = (
                temp_encoder.transform(X_fold_val).values
            )

        # Simpan mapping dari seluruh data training
        self.fit(X, y)

        return oof_result.astype(float)

    def get_feature_names_out(self, input_features=None):
        return np.array([
            "luas_tanah",
            "luas_bangunan",
            "kamar_tidur",
            "kamar_mandi",
            "lantai",
            "carport",
            "kota_encoded",
            "lokasi_encoded"
        ])


# PEMBUATAN LAPORAN PDF

def format_rupiah_pdf(nilai):
    return "Rp " + f"{float(nilai):,.0f}".replace(",", ".")

def buat_laporan_pdf(data_properti, prediksi_xgb, prediksi_lgb):
    """Membuat laporan PDF di memori tanpa menyimpan file sementara."""
    buffer = io.BytesIO()
    dokumen = SimpleDocTemplate(
        buffer, pagesize=A4,
        rightMargin=20 * mm, leftMargin=20 * mm,
        topMargin=18 * mm, bottomMargin=18 * mm
    )

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="JudulLaporan", parent=styles["Title"],
        fontName="Helvetica-Bold", fontSize=17, leading=22,
        alignment=TA_CENTER, textColor=colors.HexColor("#263B55"),
        spaceAfter=5 * mm
    ))
    styles.add(ParagraphStyle(
        name="SubJudul", parent=styles["Normal"],
        fontSize=9, leading=13, alignment=TA_CENTER,
        textColor=colors.HexColor("#5B6573"), spaceAfter=7 * mm
    ))
    styles.add(ParagraphStyle(
        name="Bagian", parent=styles["Heading2"],
        fontName="Helvetica-Bold", fontSize=11, leading=14,
        textColor=colors.HexColor("#263B55"),
        spaceBefore=4 * mm, spaceAfter=2 * mm
    ))
    styles.add(ParagraphStyle(
        name="CatatanKecil", parent=styles["Normal"],
        fontSize=8, leading=11, textColor=colors.HexColor("#555555")
    ))

    waktu = datetime.now().strftime("%d-%m-%Y %H:%M:%S")
    selisih = abs(float(prediksi_xgb) - float(prediksi_lgb))
    rata_rata = (float(prediksi_xgb) + float(prediksi_lgb)) / 2

    elemen = [
        Paragraph("LAPORAN ESTIMASI HARGA PROPERTI", styles["JudulLaporan"]),
        Paragraph("Wilayah Jabodetabek | XGBoost Regression dan LightGBM Regression", styles["SubJudul"]),
        Paragraph("Informasi Properti", styles["Bagian"])
    ]

    label_properti = [
        ("Kota", data_properti["kota"]),
        ("Lokasi", data_properti["lokasi"]),
        ("Luas Tanah", f'{data_properti["luas_tanah"]:,.0f} m²'),
        ("Luas Bangunan", f'{data_properti["luas_bangunan"]:,.0f} m²'),
        ("Kamar Tidur", str(int(data_properti["kamar_tidur"]))),
        ("Kamar Mandi", str(int(data_properti["kamar_mandi"]))),
        ("Jumlah Lantai", str(int(data_properti["lantai"]))),
        ("Carport", str(int(data_properti["carport"])))
    ]
    tabel_properti = Table(
        [["Atribut", "Nilai"]] + [list(x) for x in label_properti],
        colWidths=[55 * mm, 105 * mm]
    )
    tabel_properti.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#263B55")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#C9CED6")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F4F7")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6)
    ]))
    elemen.extend([tabel_properti, Paragraph("Hasil Estimasi Model", styles["Bagian"])])

    tabel_hasil = Table([
        ["Model", "Hasil Estimasi"],
        ["XGBoost Regression", format_rupiah_pdf(prediksi_xgb)],
        ["LightGBM Regression", format_rupiah_pdf(prediksi_lgb)],
        ["Rata-rata kedua model", format_rupiah_pdf(rata_rata)]
    ], colWidths=[75 * mm, 85 * mm])
    tabel_hasil.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#263B55")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#C9CED6")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F4F7")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7)
    ]))
    elemen.extend([tabel_hasil, Spacer(1, 3 * mm)])
    elemen.append(Paragraph(
        f"Selisih absolut antara kedua hasil estimasi: <b>{format_rupiah_pdf(selisih)}</b>.",
        styles["Normal"]
    ))
    elemen.extend([
        Paragraph("Informasi Laporan", styles["Bagian"]),
        Paragraph(f"Tanggal dan waktu pembuatan: {waktu}", styles["Normal"]),
        Spacer(1, 5 * mm),
        Paragraph("Catatan dan Batasan", styles["Bagian"]),
        Paragraph(
            "Hasil pada laporan ini merupakan estimasi berdasarkan pola harga penawaran "
            "properti pada dataset penelitian dan karakteristik yang dimasukkan pengguna. "
            "Data yang digunakan merupakan harga listing, bukan harga transaksi aktual. "
            "Hasil estimasi bukan penilaian resmi, bukan jaminan harga jual/beli, dan "
            "tidak menggantikan pemeriksaan langsung atau konsultasi dengan penilai "
            "properti profesional.",
            styles["CatatanKecil"]
        ),
        Spacer(1, 4 * mm),
        Paragraph("Dihasilkan oleh Aplikasi Estimasi Harga Properti Residensial Jabodetabek.", styles["CatatanKecil"])
    ])

    dokumen.build(elemen)
    buffer.seek(0)
    return buffer.getvalue()


#LOAD MODEL DAN MAPPING

@st.cache_resource
def load_models():
    # Pipeline sudah mencakup preprocessing/encoding dan model hasil tuning.
    with open("pipeline_xgboost_tuned.pkl", "rb") as f:
        pipeline_xgb = pickle.load(f)
    with open("pipeline_lightgbm_tuned.pkl", "rb") as f:
        pipeline_lgb = pickle.load(f)
    with open("encoding_mapping.json", "r", encoding="utf-8") as f:
        mapping = json.load(f)
    return pipeline_xgb, pipeline_lgb, mapping

pipeline_xgb, pipeline_lgb, mapping = load_models()

# Komponen encoder dan estimator untuk prediksi serta SHAP.
encoder_xgb = pipeline_xgb.named_steps["encoder"]
model_xgb = pipeline_xgb.named_steps["model"]
encoder_lgb = pipeline_lgb.named_steps["encoder"]
model_lgb = pipeline_lgb.named_steps["model"]

@st.cache_resource
def load_shap_explainers():
    return shap.TreeExplainer(model_xgb), shap.TreeExplainer(model_lgb)

explainer_xgb, explainer_lgb = load_shap_explainers()

# Mapping ini hanya dipakai untuk pilihan kota/lokasi pada antarmuka.
city_location_map = mapping.get("city_location_map", {})
city_label_encoding = mapping.get("city_label_encoding", {})


#JUDUL DAN TAB APLIKASI

st.title("🏠 Aplikasi Estimasi Harga Rumah Jabodetabek")

st.write(
    "Aplikasi estimasi harga rumah menggunakan "
    "XGBoost Regression dan LightGBM Regression."
)

st.caption(
    "Hasil estimasi merupakan perkiraan berdasarkan pola "
    "data historis dan bukan jaminan harga transaksi."
)

tab_estimasi, tab_evaluasi, tab_statistik = st.tabs([
    "🏠 Estimasi Harga",
    "📊 Evaluasi Model",
    "📈 Statistik Properti"
])

#TAB 1: ESTIMASI HARGA RUMAH

with tab_estimasi:

    #INPUT WILAYAH

    st.header("1. Data Wilayah")

    kota = st.selectbox(
        "Kota",
        sorted(city_label_encoding.keys())
    )

    metode_lokasi = st.radio(
        "Metode Input Lokasi",
        [
            "Pilih dari daftar",
            "Masukkan lokasi secara manual"
        ],
        horizontal=True
    )

    if metode_lokasi == "Pilih dari daftar":

        lokasi_list = sorted(
            city_location_map.get(kota, [])
        )

        if len(lokasi_list) > 0:

            lokasi = st.selectbox(
                "Area / Kecamatan / Kelurahan",
                lokasi_list
            )

        else:

            st.warning(
                "Belum terdapat daftar lokasi untuk kota yang dipilih."
            )

            lokasi = st.text_input(
                "Masukkan lokasi secara manual"
            )

    else:

        lokasi = st.text_input(
            "Masukkan Area / Kecamatan / Kelurahan",
            placeholder="Contoh: Cilandak, Pondok Labu, BSD"
        )


    #INPUT KARAKTERISTIK PROPERTI

    st.header("2. Data Properti")

    col1, col2, col3 = st.columns(3)

    with col1:

        luas_tanah = st.number_input(
            "Luas Tanah (m²)",
            min_value=1,
            value=100,
            step=1
        )

    with col2:

        luas_bangunan = st.number_input(
            "Luas Bangunan (m²)",
            min_value=1,
            value=80,
            step=1
        )

    with col3:

        kamar_tidur = st.number_input(
            "Kamar Tidur",
            min_value=1,
            value=3,
            step=1
        )

    col4, col5, col6 = st.columns(3)

    with col4:

        kamar_mandi = st.number_input(
            "Kamar Mandi",
            min_value=1,
            value=2,
            step=1
        )

    with col5:

        lantai = st.number_input(
            "Jumlah Lantai",
            min_value=1,
            value=2,
            step=1
        )

    with col6:

        carport = st.number_input(
            "Carport",
            min_value=0,
            value=1,
            step=1
        )

    st.divider()

    #TOMBOL ESTIMASI HARGA

    if st.button(
        "⚡ Hitung Estimasi Harga",
        type="primary",
        use_container_width=True
    ):

        # Validasi lokasi
        if not lokasi or lokasi.strip() == "":

            st.error(
                "Lokasi harus diisi terlebih dahulu."
            )

            st.stop()

        kota_clean = str(kota).strip()
        lokasi_clean = str(lokasi).strip()

        # Pipeline menerima data mentah. Encoding dilakukan otomatis
        # oleh PropertyFeatureEncoder di dalam pipeline.
        input_data = pd.DataFrame([{
            "kota": kota_clean,
            "lokasi": lokasi_clean,
            "luas_tanah": float(luas_tanah),
            "luas_bangunan": float(luas_bangunan),
            "kamar_tidur": float(kamar_tidur),
            "kamar_mandi": float(kamar_mandi),
            "lantai": float(lantai),
            "carport": float(carport)
        }])

        #PREDIKSI XGBOOST

        try:

            pred_xgb = float(
                pipeline_xgb.predict(input_data)[0]
            )

        except Exception as e:

            st.error(
                f"Error pada XGBoost: {e}"
            )

            st.stop()

        #PREDIKSI LIGHTGBM

        try:

            pred_lgb = float(
                pipeline_lgb.predict(input_data)[0]
            )

        except Exception as e:

            st.error(
                f"Error pada LightGBM: {e}"
            )

            st.stop()


        #HINDARI HASIL PREDIKSI NEGATIF

        pred_xgb = max(0, pred_xgb)
        pred_lgb = max(0, pred_lgb)

        #TAMPILKAN HASIL ESTIMASI

        st.header("3. Hasil Estimasi Harga")

        hasil1, hasil2 = st.columns(2)

        with hasil1:

            st.subheader("XGBoost Regression")

            st.metric(
                label="Estimasi harga XGBoost",
                value=f"Rp {pred_xgb:,.0f}".replace(",", ".")
            )

        with hasil2:

            st.subheader("LightGBM Regression")

            st.metric(
                label="Estimasi harga LightGBM",
                value=f"Rp {pred_lgb:,.0f}".replace(",", ".")
            )


        #PENJELASAN SHAP

        st.divider()
        st.header("4. Penjelasan SHAP")
        st.write(
            "Grafik berikut menjelaskan kontribusi setiap fitur terhadap "
            "hasil estimasi masing-masing model. Nilai kontribusi ditampilkan "
            "dalam satuan miliar rupiah agar lebih mudah dibaca."
        )
        st.caption(
            "Merah: menaikkan prediksi relatif terhadap base value. "
            "Biru: menurunkan prediksi relatif terhadap base value. "
            "SHAP menjelaskan perilaku model, bukan hubungan sebab-akibat."
        )

        try:
            # SHAP dihitung dari input yang sama dengan input prediksi model.
            shap_input_xgb = encoder_xgb.transform(input_data)
            shap_input_lgb = encoder_lgb.transform(input_data)
            shap_result_xgb = explainer_xgb(shap_input_xgb)
            shap_result_lgb = explainer_lgb(shap_input_lgb)

            # Skala kontribusi dan base value ke Rp miliar.
            # Nilai data fitur tetap dipertahankan dalam satuan aslinya.
            shap_xgb_billion = shap.Explanation(
                values=shap_result_xgb[0].values / 1e9,
                base_values=shap_result_xgb[0].base_values / 1e9,
                data=shap_result_xgb[0].data,
                feature_names=shap_result_xgb[0].feature_names
            )
            shap_lgb_billion = shap.Explanation(
                values=shap_result_lgb[0].values / 1e9,
                base_values=shap_result_lgb[0].base_values / 1e9,
                data=shap_result_lgb[0].data,
                feature_names=shap_result_lgb[0].feature_names
            )

            shap_col1, shap_col2 = st.columns(2)

            with shap_col1:
                st.subheader("XGBoost Regression")
                shap.plots.waterfall(
                    shap_xgb_billion,
                    max_display=8,
                    show=False,
                )
                fig_xgb = plt.gcf()
                fig_xgb.set_size_inches(10, 6)
                fig_xgb.patch.set_facecolor("#22262D")
                ax = fig_xgb.axes[0]
                ax.set_facecolor("#292F38")
                ax.set_xlabel("Kontribusi terhadap prediksi (Rp miliar)")
                ax.grid(axis="x", color="#46505E", linewidth=0.7)
                ax.set_axisbelow(True)
                ax.tick_params(axis="both", colors="#D1D5DB", labelsize=9)
                ax.xaxis.label.set_color("#D1D5DB")
                for spine in ax.spines.values():
                    spine.set_color("#596474")
                for text_obj in ax.texts:
                    text_obj.set_color("#E5E7EB")
                st.pyplot(fig_xgb, use_container_width=True)
                plt.close(fig_xgb)

            with shap_col2:
                st.subheader("LightGBM Regression")
                shap.plots.waterfall(
                    shap_lgb_billion,
                    max_display=8,
                    show=False,
                )
                fig_lgb = plt.gcf()
                fig_lgb.patch.set_facecolor("#22262D")
                ax = fig_lgb.axes[0]
                ax.set_facecolor("#292F38")
                ax.set_xlabel("Kontribusi terhadap prediksi (Rp miliar)")
                ax.grid(axis="x", color="#46505E", linewidth=0.7)
                ax.set_axisbelow(True)
                ax.tick_params(axis="both", colors="#D1D5DB", labelsize=9)
                ax.xaxis.label.set_color("#D1D5DB")
                for spine in ax.spines.values():
                    spine.set_color("#596474")
                for text_obj in ax.texts:
                    text_obj.set_color("#E5E7EB")
                st.pyplot(fig_lgb, use_container_width=True)
                plt.close(fig_lgb)

            with st.expander("Cara membaca penjelasan SHAP"):
                st.markdown(
                    """
                    - **Base value** adalah nilai dasar keluaran model.
                    - **Merah** menunjukkan kontribusi yang menaikkan prediksi.
                    - **Biru** menunjukkan kontribusi yang menurunkan prediksi.
                    - **f(x)** adalah hasil prediksi akhir untuk input properti ini.
                    - Sumbu grafik menggunakan **Rp miliar**; nilai fitur di sebelah
                      kiri tetap menunjukkan nilai input fitur.

                    Kontribusi SHAP bukan pengaruh sebab-akibat dan tidak
                    menunjukkan bahwa perubahan satu fitur saja pasti
                    menghasilkan perubahan harga sebesar nilai tersebut.
                    """
                )

        except Exception as e:
            st.error(f"Gagal membuat penjelasan SHAP: {e}")

        #DETAIL INPUT DAN ENCODING

        st.divider()

        with st.expander(
            "🔎 Lihat detail input dan hasil encoding"
        ):

            detail = input_data.copy()
            detail = detail.rename(columns={
                "kota": "Kota", "lokasi": "Lokasi",
                "luas_tanah": "Luas Tanah", "luas_bangunan": "Luas Bangunan",
                "kamar_tidur": "Kamar Tidur", "kamar_mandi": "Kamar Mandi",
                "lantai": "Lantai", "carport": "Carport"
            })

            st.dataframe(
                detail,
                use_container_width=True
            )


        #DOWNLOAD LAPORAN ESTIMASI PDF
        st.divider()
        st.header("5. Unduh Hasil Estimasi")
        data_laporan = {
            "kota": kota_clean,
            "lokasi": lokasi_clean,
            "luas_tanah": luas_tanah,
            "luas_bangunan": luas_bangunan,
            "kamar_tidur": kamar_tidur,
            "kamar_mandi": kamar_mandi,
            "lantai": lantai,
            "carport": carport
        }
        try:
            pdf_bytes = buat_laporan_pdf(data_laporan, pred_xgb, pred_lgb)
            st.download_button(
                label="📄 Download Laporan Estimasi (PDF)",
                data=pdf_bytes,
                file_name=f"laporan_estimasi_properti_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                mime="application/pdf",
                use_container_width=True,
                on_click="ignore"
            )
            st.caption("Laporan PDF memuat data properti, hasil kedua model, perbandingan estimasi, serta catatan batasan hasil prediksi.")
        except Exception as e:
            st.error(f"Gagal membuat laporan PDF: {e}")


#TAB 2: DASHBOARD EVALUASI MODEL

with tab_evaluasi:

    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    #HEADER

    st.markdown(
        """
        <div style="
            padding: 24px 28px;
            border-radius: 16px;
            background: linear-gradient(120deg, #202A38, #304966);
            margin-bottom: 24px;
        ">
            <div style="
                color: #E5E7EB;
                font-size: 12px;
                font-weight: 700;
                letter-spacing: 2px;
                text-transform: uppercase;
            ">
                MACHINE LEARNING ANALYTICS
            </div>
            <div style="
                color: white;
                font-size: 28px;
                font-weight: 750;
                margin-top: 8px;
            ">
                Evaluasi Performa Model
            </div>
            <div style="
                color: #F3F4F6;
                font-size: 14px;
                margin-top: 8px;
            ">
                Perbandingan XGBoost dan LightGBM setelah hyperparameter tuning
                dengan evaluasi pada data uji (80:20).
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    #MEMBACA DATA EVALUASI

    try:
        evaluasi_raw = pd.read_json("metrik_evaluasi.json")

    except (FileNotFoundError, ValueError) as e:
        st.error(f"Gagal membaca metrik_evaluasi.json: {e}")
        st.stop()

    required_columns = [
        "R2",
        "MAE",
        "RMSE",
        "Training Time (s)"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in evaluasi_raw.columns
    ]

    if missing_columns:
        st.error(
            "Kolom berikut tidak ditemukan dalam "
            f"metrik_evaluasi.json: {missing_columns}"
        )
        st.stop()

    #MENGENALI NAMA MODEL

    possible_model_columns = [
        "Model", "model", "Algoritma", "algoritma"
    ]

    model_column = next(
        (
            col for col in possible_model_columns
            if col in evaluasi_raw.columns
        ),
        None
    )

    if model_column is None:
        evaluasi_raw = evaluasi_raw.reset_index()
        model_column = evaluasi_raw.columns[0]
        evaluasi_raw = evaluasi_raw.rename(
            columns={model_column: "Model"}
        )
        model_column = "Model"

    evaluasi_raw["Model"] = (
        evaluasi_raw[model_column].astype(str)
    )

    #Menormalkan nama model untuk tampilan
    def normalize_model(name):
        name = str(name).lower()

        if "lightgbm" in name or "lgbm" in name:
            return "LightGBM"

        if "xgboost" in name or "xgb" in name:
            return "XGBoost"

        return str(name)

    evaluasi_raw["Model"] = (
        evaluasi_raw["Model"].apply(normalize_model)
    )

    for col in required_columns:
        evaluasi_raw[col] = pd.to_numeric(
            evaluasi_raw[col],
            errors="coerce"
        )

    evaluasi_raw = evaluasi_raw.dropna(
        subset=required_columns
    )

    if evaluasi_raw.empty:
        st.error("Tidak ada data evaluasi yang valid.")
        st.stop()

    #Pastikan urutan model konsisten
    model_order = [
        model for model in ["LightGBM", "XGBoost"]
        if model in evaluasi_raw["Model"].values
    ]

    evaluasi_raw = (
        evaluasi_raw.drop_duplicates("Model")
        .set_index("Model")
        .reindex(model_order)
        .dropna(subset=required_columns)
        .reset_index()
    )

    if evaluasi_raw.empty:
        st.error("Nama model tidak cocok dengan data evaluasi.")
        st.stop()

    #WARNA DAN FORMAT

    colors = {
        "LightGBM": "#666D76",
        "XGBoost": "#9AA0A8"
    }

    def format_rupiah(value):
        return "Rp " + f"{value:,.0f}".replace(",", ".")

    def format_miliar(value):
        return f"Rp {value / 1e9:.3f} M"

    def get_best(metric, higher_is_better):
        values = evaluasi_raw[metric]

        if higher_is_better:
            index = values.idxmax()
        else:
            index = values.idxmin()

        return evaluasi_raw.loc[index]

    best_r2 = get_best("R2", True)
    best_mae = get_best("MAE", False)
    best_rmse = get_best("RMSE", False)
    best_time = get_best("Training Time (s)", False)

    #KARTU RINGKASAN

    st.markdown(
        """
        <div style="
            font-size: 18px;
            font-weight: 700;
            margin: 4px 0 14px 0;
            color: #E5E7EB;
        ">
            Ringkasan Kinerja
        </div>
        """,
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    card_style = """
        background: #252A32;
        border: 1px solid #3A414B;
        border-radius: 14px;
        padding: 16px 17px;
        min-height: 135px;
        box-shadow: 0 3px 12px rgba(25, 45, 70, 0.04);
    """

    with c1:
        st.markdown(
            f"""
            <div style="{card_style}">
                <div style="font-size:12px;color:#A6ADB7;">
                    R² SCORE · TERBAIK
                </div>
                <div style="
                    font-size:27px;font-weight:750;
                    color:#B9C8DA;margin-top:8px;
                ">
                    {best_r2["R2"]:.4f}
                </div>
                <div style="font-size:12px;color:#A6ADB7;">
                    {best_r2["Model"]}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with c2:
        st.markdown(
            f"""
            <div style="{card_style}">
                <div style="font-size:12px;color:#A6ADB7;">
                    MAE · TERENDAH
                </div>
                <div style="
                    font-size:23px;font-weight:750;
                    color:#B9C8DA;margin-top:8px;
                ">
                    {format_miliar(best_mae["MAE"])}
                </div>
                <div style="font-size:12px;color:#A6ADB7;">
                    {best_mae["Model"]}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with c3:
        st.markdown(
            f"""
            <div style="{card_style}">
                <div style="font-size:12px;color:#A6ADB7;">
                    RMSE · TERENDAH
                </div>
                <div style="
                    font-size:23px;font-weight:750;
                    color:#B9C8DA;margin-top:8px;
                ">
                    {format_miliar(best_rmse["RMSE"])}
                </div>
                <div style="font-size:12px;color:#A6ADB7;">
                    {best_rmse["Model"]}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with c4:
        st.markdown(
            f"""
            <div style="{card_style}">
                <div style="font-size:12px;color:#A6ADB7;">
                    WAKTU PELATIHAN · TERCEPAT
                </div>
                <div style="
                    font-size:27px;font-weight:750;
                    color:#B9C8DA;margin-top:8px;
                ">
                    {best_time["Training Time (s)"]:.4f} s
                </div>
                <div style="font-size:12px;color:#A6ADB7;">
                    {best_time["Model"]}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)

    #MEMBUAT DATA UNTUK GRAFIK

    metric_definitions = [
        {
            "column": "R2",
            "title": "R² Score",
            "description": "Semakin tinggi semakin baik",
            "format": ".4f",
            "higher": True
        },
        {
            "column": "MAE",
            "title": "Mean Absolute Error",
            "description": "Semakin rendah semakin baik",
            "format": "rupiah",
            "higher": False
        },
        {
            "column": "RMSE",
            "title": "Root Mean Squared Error",
            "description": "Semakin rendah semakin baik",
            "format": "rupiah",
            "higher": False
        },
        {
            "column": "Training Time (s)",
            "title": "Waktu Pelatihan",
            "description": "Semakin rendah semakin cepat",
            "format": "detik",
            "higher": False
        }
    ]

    #DASHBOARD GRAFIK PLOTLY

    st.markdown(
        """
        <div style="
            font-size:18px;font-weight:700;
            color:#343A40;margin-bottom:4px;
        ">
            Perbandingan Antaralgoritma
        </div>
        <div style="
            font-size:13px;color:#A6ADB7;
            margin-bottom:12px;
        ">
            Pilih atau arahkan kursor pada grafik untuk melihat
            nilai metrik secara lebih detail.
        </div>
        """,
        unsafe_allow_html=True
    )

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=[
            "R² Score",
            "Mean Absolute Error (MAE)",
            "Root Mean Squared Error (RMSE)",
            "Waktu Pelatihan"
        ],
        vertical_spacing=0.18,
        horizontal_spacing=0.12
    )

    positions = [
        (1, 1), (1, 2), (2, 1), (2, 2)
    ]

    for definition, position in zip(
        metric_definitions, positions
    ):

        metric = definition["column"]
        row, col = position

        for model_name in model_order:

            record = evaluasi_raw[
                evaluasi_raw["Model"] == model_name
            ]

            if record.empty:
                continue

            value = float(record.iloc[0][metric])

            if definition["format"] == "rupiah":
                label = format_miliar(value)
            elif definition["format"] == "detik":
                label = f"{value:.4f} s"
            else:
                label = f"{value:.4f}"

            fig.add_trace(
                go.Bar(
                    x=[value],
                    y=[model_name],
                    orientation="h",
                    name=model_name,
                    legendgroup=model_name,
                    showlegend=(position == (1, 1)),
                    marker=dict(
                        color=colors.get(model_name, "#6B7280"),
                        line=dict(
                            color="rgba(255,255,255,0.8)",
                            width=1
                        )
                    ),
                    text=[label],
                    textposition="outside",
                    cliponaxis=False,
                    hovertemplate=(
                        f"<b>{model_name}</b><br>"
                        f"{definition['title']}: {label}"
                        "<extra></extra>"
                    )
                ),
                row=row,
                col=col
            )

        fig.update_xaxes(
            showgrid=True,
            gridcolor="#46505E",
            zeroline=False,
            showline=False,
            tickfont=dict(size=10, color="#C3CAD4"),
            row=row,
            col=col
        )

        fig.update_yaxes(
            showgrid=False,
            tickfont=dict(size=11, color="#D1D5DB"),
            row=row,
            col=col
        )

    # R² umumnya berada pada skala 0–1.
    # Bila nilai yang ada di luar rentang itu, biarkan skala otomatis.
    if (
        evaluasi_raw["R2"].min() >= 0
        and evaluasi_raw["R2"].max() <= 1
    ):
        fig.update_xaxes(range=[0, 1], row=1, col=1)

    fig.update_layout(
        height=610,
        barmode="group",
        bargap=0.42,
        bargroupgap=0.15,
        template="plotly_dark",
        paper_bgcolor="#17191D",
        plot_bgcolor="#22262D",
        margin=dict(l=22, r=65, t=80, b=30),
        font=dict(
            family="Arial, sans-serif",
            color="#E5E7EB",
            size=12
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.08,
            xanchor="right",
            x=1
        )
    )

    fig.update_annotations(
        font=dict(
            size=13,
            color="#E5E7EB"
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={
            "displayModeBar": False,
            "responsive": True
        }
    )

    # 8. TABEL EVALUASI

    st.markdown(
        """
        <div style="
            font-size:18px;font-weight:700;
            color:#343A40;margin:18px 0 10px 0;
        ">
            Detail Nilai Evaluasi
        </div>
        """,
        unsafe_allow_html=True
    )

    tabel = evaluasi_raw[
        ["Model", "R2", "MAE", "RMSE", "Training Time (s)"]
    ].copy()

    tabel = tabel.rename(
        columns={
            "Model": "Algoritma",
            "R2": "R² Score",
            "MAE": "MAE (Rupiah)",
            "RMSE": "RMSE (Rupiah)",
            "Training Time (s)": "Waktu Pelatihan (detik)"
        }
    )

    tabel["R² Score"] = tabel["R² Score"].map(
        lambda x: f"{x:.4f}"
    )

    for column in ["MAE (Rupiah)", "RMSE (Rupiah)"]:
        tabel[column] = tabel[column].map(format_rupiah)

    tabel["Waktu Pelatihan (detik)"] = (
        tabel["Waktu Pelatihan (detik)"].map(
            lambda x: f"{x:.4f}"
        )
    )

    st.dataframe(
        tabel,
        use_container_width=True,
        hide_index=True
    )

    #INTERPRETASI BERDASARKAN DATA AKTUAL

    st.markdown(
        """
        <div style="
            font-size:18px;font-weight:700;
            color:#343A40;margin:22px 0 10px 0;
        ">
            Interpretasi Hasil
        </div>
        """,
        unsafe_allow_html=True
    )

    st.info(
        f"R² tertinggi diperoleh oleh **{best_r2['Model']}** "
        f"({best_r2['R2']:.4f}). MAE terendah diperoleh oleh "
        f"**{best_mae['Model']}** ({format_rupiah(best_mae['MAE'])}), "
        f"sedangkan RMSE terendah diperoleh oleh "
        f"**{best_rmse['Model']}** ({format_rupiah(best_rmse['RMSE'])}). "
        f"Waktu pelatihan tercepat diperoleh oleh "
        f"**{best_time['Model']}** "
        f"({best_time['Training Time (s)']:.4f} detik)."
    )

    st.caption(
        "R² yang lebih tinggi dan MAE/RMSE yang lebih rendah "
        "menunjukkan kinerja prediksi yang lebih baik pada data uji. "
        "Waktu pelatihan merupakan hasil pengukuran pada eksperimen "
        "ini dan dapat berbeda pada perangkat atau pengulangan lain. "
        "Hasil estimasi bukan jaminan harga transaksi."
    )


# TAB 3: STATISTIK PROPERTI BERDASARKAN KOTA

with tab_statistik:
    st.header("Statistik Harga Properti Jabodetabek")
    st.write(
        "Jelajahi ringkasan harga properti berdasarkan kota dari dataset "
        "yang digunakan dalam penelitian. Statistik ini menggambarkan "
        "harga listing pada dataset, bukan harga transaksi aktual."
    )

    @st.cache_data
    def load_property_data():
        data = pd.read_csv("dataset_cleaning.csv")
        data["harga"] = pd.to_numeric(data["harga"], errors="coerce")
        data = data.dropna(subset=["kota", "harga"]).copy()
        data["kota"] = data["kota"].astype(str).str.strip()
        return data

    try:
        statistik_df = load_property_data()
    except (FileNotFoundError, pd.errors.ParserError) as e:
        st.error(
            f"Dataset statistik tidak dapat dibaca: {e}. "
            "Pastikan dataset_cleaning.csv tersedia di folder aplikasi."
        )
        st.stop()

    daftar_kota = sorted(statistik_df["kota"].dropna().unique().tolist())
    pilihan_kota = st.selectbox(
        "Pilih wilayah",
        ["Seluruh Jabodetabek"] + daftar_kota,
        key="statistik_pilih_kota"
    )

    if pilihan_kota == "Seluruh Jabodetabek":
        data_terpilih = statistik_df.copy()
    else:
        data_terpilih = statistik_df[statistik_df["kota"] == pilihan_kota].copy()

    if data_terpilih.empty:
        st.warning("Tidak ada data untuk wilayah yang dipilih.")
    else:
        rata_rata = data_terpilih["harga"].mean()
        median = data_terpilih["harga"].median()
        harga_min = data_terpilih["harga"].min()
        harga_max = data_terpilih["harga"].max()
        jumlah = len(data_terpilih)

        def rupiah_statistik(nilai):
            return "Rp " + f"{nilai:,.0f}".replace(",", ".")

        k1, k2, k3 = st.columns(3)
        k1.metric("Jumlah listing", f"{jumlah:,}".replace(",", "."))
        k2.metric("Harga rata-rata", rupiah_statistik(rata_rata))
        k3.metric("Harga median", rupiah_statistik(median))

        k4, k5 = st.columns(2)
        k4.metric("Harga terendah", rupiah_statistik(harga_min))
        k5.metric("Harga tertinggi", rupiah_statistik(harga_max))

        st.subheader("Perbandingan Harga Properti Antar Kota")
        ringkasan_kota = (
            statistik_df.groupby("kota")["harga"]
            .agg(Jumlah_Listing="count", Rata_rata="mean", Median="median",
                 Minimum="min", Maksimum="max")
            .reset_index()
            .sort_values("Rata_rata", ascending=False)
        )
        grafik_kota = px.bar(
            ringkasan_kota,
            x="kota",
            y="Rata_rata",
            hover_data={
                "Jumlah_Listing": True,
                "Median": ":,.0f",
                "Minimum": ":,.0f",
                "Maksimum": ":,.0f",
                "Rata_rata": ":,.0f"
            },
            labels={"kota": "Kota", "Rata_rata": "Rata-rata harga (Rp)"},
            title="Rata-rata Harga Listing Berdasarkan Kota"
        )
        grafik_kota.update_layout(
            xaxis_title="Kota", yaxis_title="Rata-rata harga (Rp)",
            yaxis_tickformat="~s", height=450
        )
        st.plotly_chart(grafik_kota, use_container_width=True)

        st.subheader("Distribusi Harga Properti")

        # Konversi harga Rupiah menjadi satuan miliar
        data_distribusi = data_terpilih.copy()
        data_distribusi["harga_miliar"] = (
            data_distribusi["harga"] / 1_000_000_000
        )

        grafik_distribusi = px.histogram(
            data_distribusi,
            x="harga_miliar",
            nbins=30,
            labels={
                "harga_miliar": "Harga Listing (Miliar Rupiah)",
                "count": "Jumlah Properti"
            },
            title=f"Distribusi Harga - {pilihan_kota}"
        )

        grafik_distribusi.update_layout(
            xaxis_title="Harga Listing (Miliar Rupiah)",
            yaxis_title="Jumlah Properti",
            xaxis_ticksuffix=" M",
            xaxis_tickformat=".0f",
            height=400
        )


        grafik_distribusi.update_traces(
            hovertemplate=(
                "Rentang harga: %{x:.2f} M<br>"
                "Jumlah listing: %{y}"
                "<extra></extra>"
            )
        )

        st.plotly_chart(
            grafik_distribusi,
            use_container_width=True
        )

        st.subheader("Ringkasan Statistik per Kota")
        tabel_statistik = ringkasan_kota.rename(columns={
            "kota": "Kota", "Jumlah_Listing": "Jumlah Listing",
            "Rata_rata": "Rata-rata Harga (Rp)", "Median": "Median Harga (Rp)",
            "Minimum": "Harga Minimum (Rp)", "Maksimum": "Harga Maksimum (Rp)"
        }).copy()
        st.dataframe(tabel_statistik, use_container_width=True, hide_index=True)

        st.caption(
            "Sumber: dataset_cleaning.csv. Statistik dihitung dari harga listing "
            "yang tersedia pada dataset penelitian. Nilai rata-rata dapat "
            "dipengaruhi oleh properti dengan harga sangat tinggi."
        )
