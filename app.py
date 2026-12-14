# ================================================================
# APLIKASI DETEKSI FORENSIK CITRA (ELA + MobileNetV2 / CBAM)
# Peneliti : Mochammad Rangga Lesmana (220411100010)
# Institusi: Teknik Informatika - Universitas Trunojoyo Madura (2026)
# Jalankan : streamlit run app.py
# ================================================================
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import keras
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from keras.src.backend.common import global_state
from tensorflow.keras.layers import (Layer, Dense, Conv2D, Activation, Add, Multiply, Reshape,
                                     Concatenate, GlobalAveragePooling2D, GlobalMaxPooling2D)
from tensorflow.keras.models import Model

# ---------------- PATCH KOMPATIBILITAS KERAS 3.13 -> 3.12 ----------------
_orig_dense_init = keras.layers.Dense.__init__

def _patched_dense_init(self, *args, **kwargs):
    kwargs.pop("quantization_config", None)
    _orig_dense_init(self, *args, **kwargs)

keras.layers.Dense.__init__ = _patched_dense_init

# ---------------- KONFIGURASI MODEL ----------------
MODEL_DIR = "models"
MODEL_FILES = {
    ("80:10:10", "Baseline + ELA"): "model_baseline_80-10-10.keras",
    ("80:10:10", "ELA + CBAM"):     "model_usulan_ela_cbam_80-10-10.keras",
    ("70:20:10", "Baseline + ELA"): "model_baseline_70-20-10.keras",
    ("70:20:10", "ELA + CBAM"):     "model_usulan_ela_cbam_70-20-10.keras",
}
ELA_QUALITY, ELA_SCALE, UKURAN, THRESHOLD = 75, 10, 224, 0.5

# Data distribusi sesuai Tabel 3.1 & Tabel 3.2 Skripsi
# Format: (Authentic, Tampered, Total)
SPLIT_INFO = {
    "80:10:10": {
        "train": (5992, 4098, 10090),
        "val":   (749,  512,  1261),
        "test":  (750,  513,  1263),
    },
    "70:20:10": {
        "train": (5243, 3586, 8829),
        "val":   (1498, 1024, 2522),
        "test":  (750,  513,  1263),
    },
}

# ---------------- MODUL CBAM (IDENTIK DENGAN NOTEBOOK) ----------------
class ChannelAttention(Layer):
    def __init__(self, ratio=16, **kwargs):
        super().__init__(**kwargs)
        self.ratio = ratio

    def build(self, input_shape):
        c = input_shape[-1]
        self.shared_dense_one = Dense(c // self.ratio, activation="relu", kernel_initializer="he_normal", use_bias=False)
        self.shared_dense_two = Dense(c, kernel_initializer="he_normal", use_bias=False)

    def call(self, inputs):
        avg = Reshape((1, 1, inputs.shape[-1]))(GlobalAveragePooling2D()(inputs))
        mx = Reshape((1, 1, inputs.shape[-1]))(GlobalMaxPooling2D()(inputs))
        att = Add()([self.shared_dense_two(self.shared_dense_one(avg)), self.shared_dense_two(self.shared_dense_one(mx))])
        return Multiply()([inputs, Activation("sigmoid")(att)])

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"ratio": self.ratio})
        return cfg


class SpatialAttention(Layer):
    def __init__(self, kernel_size=7, **kwargs):
        super().__init__(**kwargs)
        self.conv = Conv2D(filters=1, kernel_size=kernel_size, strides=1, padding="same",
                           activation="sigmoid", kernel_initializer="he_normal", use_bias=False)

    def call(self, inputs):
        pool = Concatenate(axis=-1)([tf.reduce_mean(inputs, axis=-1, keepdims=True),
                                     tf.reduce_max(inputs, axis=-1, keepdims=True)])
        return Multiply()([inputs, self.conv(pool)])

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"kernel_size": self.conv.kernel_size[0]})
        return cfg


CUSTOM = {"ChannelAttention": ChannelAttention, "SpatialAttention": SpatialAttention}

# ---------------- PIPELINE INFERENSI (TIDAK DIUBAH) ----------------
def hitung_ela(bgr, quality=ELA_QUALITY, scale=ELA_SCALE):
    _, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    comp = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    diff = np.abs(bgr.astype(np.float32) - comp.astype(np.float32))
    return np.clip(diff * scale, 0, 255).astype(np.uint8)

def siapkan_masukan(ela_bgr, ekstensi):
    if ekstensi in (".jpg", ".jpeg"):
        _, enc = cv2.imencode(".jpg", ela_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        ela_bgr = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(ela_bgr, cv2.COLOR_BGR2RGB)
    kecil = Image.fromarray(rgb).resize((UKURAN, UKURAN), Image.NEAREST)
    arr = np.asarray(kecil, dtype=np.float32) / 255.0
    return arr[None, ...], np.asarray(kecil)

def prediksi(model, x):
    p = float(model.predict(x, verbose=0)[0][0])      # P(Tampered); kelas 1 = Tampered
    return p, ("Tampered" if p > THRESHOLD else "Authentic")

def peta_atensi(model, x):
    lapis = next((l for l in model.layers if isinstance(l, SpatialAttention)), None)
    if lapis is None:
        return None
    out = Model(inputs=model.input, outputs=lapis.output).predict(x, verbose=0)[0]
    h = out.mean(axis=-1)
    h = (h - h.min()) / (h.max() - h.min() + 1e-8)
    return np.clip(cv2.resize(h, (UKURAN, UKURAN), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)

def tampil_gambar(wadah, img, caption):
    try:
        wadah.image(img, caption=caption, width="stretch")
    except Exception:
        wadah.image(img, caption=caption, use_container_width=True)

@st.cache_resource(show_spinner="Memuat bobot model...")
def muat_model(path):
    if global_state.get_global_attribute("name_scope_stack") is None:
        global_state.set_global_attribute("name_scope_stack", [])
    return tf.keras.models.load_model(path, custom_objects=CUSTOM, compile=False)

# ---------------- STYLING CSS (TEMA TERANG) ----------------
def terapkan_tema():
    st.markdown("""
    <style>
        .stApp {
            background: linear-gradient(180deg, #f8fafc 0%, #eef3f9 100%);
            color: #1e293b;
        }
        [data-testid="stHeader"] {
            background: transparent;
        }
        [data-testid="stSidebar"] {
            background-color: #ffffff;
            border-right: 1px solid #dbe4ef;
        }
        .stApp p, .stApp label, .stApp li, .stApp span {
            color: #1e293b;
        }
        .brand-card {
            background: linear-gradient(145deg, #e0f2fe, #f0f9ff);
            border: 1px solid #bae6fd;
            border-radius: 14px;
            padding: 18px 14px;
            text-align: center;
            margin-bottom: 16px;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.08);
        }
        .brand-title {
            font-size: 1.06rem;
            font-weight: 800;
            color: #0f172a;
            margin-top: 2px;
        }
        .brand-sub {
            font-size: 0.74rem;
            color: #475569;
            margin-top: 2px;
        }
        .side-label {
            font-size: 0.7rem;
            color: #475569;
            font-weight: 700;
            letter-spacing: 0.08em;
            margin-bottom: 6px;
        }
        .status-box {
            background: #ecfdf5;
            border: 1px solid #6ee7b7;
            border-radius: 10px;
            padding: 12px;
            margin-top: 12px;
        }
        .status-title {
            color: #047857;
            font-weight: 700;
            font-size: 0.84rem;
        }
        .status-desc {
            color: #475569;
            font-size: 0.75rem;
            margin-top: 4px;
            line-height: 1.45;
        }
        .hero-card {
            background: linear-gradient(135deg, #ffffff, #eaf4fd);
            border: 1px solid #cfe3f5;
            border-radius: 18px;
            padding: 30px 34px;
            margin-bottom: 22px;
            box-shadow: 0 6px 20px rgba(15, 23, 42, 0.07);
        }
        .badge-pill {
            display: inline-block;
            background: #e0f2fe;
            border: 1px solid #7dd3fc;
            color: #0369a1;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            padding: 5px 14px;
            border-radius: 999px;
            margin-bottom: 12px;
        }
        .hero-heading {
            font-size: 2.05rem;
            font-weight: 800;
            line-height: 1.24;
            color: #0f172a;
            margin-bottom: 12px;
        }
        .hero-highlight {
            background: linear-gradient(90deg, #0369a1, #0d9488);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .hero-sub {
            color: #475569;
            font-size: 0.94rem;
            line-height: 1.62;
            max-width: 820px;
            margin-bottom: 16px;
        }
        .tag-row {
            display: flex;
            flex-wrap: wrap;
            gap: 9px;
        }
        .tech-tag {
            background: #ffffff;
            border: 1px solid #cbd5e1;
            color: #334155;
            font-size: 0.76rem;
            padding: 5px 12px;
            border-radius: 8px;
        }
        .info-card {
            background: #ffffff;
            border: 1px solid #dbe4ef;
            border-top: 3px solid #0284c7;
            border-radius: 14px;
            padding: 18px 20px;
            height: 100%;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
        }
        .info-card-val {
            font-size: 1.55rem;
            font-weight: 800;
            color: #0f172a;
            margin: 6px 0 3px 0;
        }
        .info-card-lbl {
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #475569;
            font-weight: 700;
        }
        .info-card-sub {
            font-size: 0.76rem;
            color: #64748b;
            margin-top: 4px;
        }
        .panel-card {
            background: #ffffff;
            border: 1px solid #dbe4ef;
            border-radius: 16px;
            padding: 20px 22px;
            margin-top: 16px;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
        }
        .result-card-auth {
            background: linear-gradient(145deg, #dcfce7, #f0fdf4);
            border: 1px solid #86efac;
            border-radius: 16px;
            padding: 22px 24px;
            margin-bottom: 14px;
        }
        .result-card-tamp {
            background: linear-gradient(145deg, #fee2e2, #fef2f2);
            border: 1px solid #fca5a5;
            border-radius: 16px;
            padding: 22px 24px;
            margin-bottom: 14px;
        }
        .prob-box {
            background: #f8fafc;
            border: 1px solid #dbe4ef;
            border-radius: 12px;
            padding: 15px;
            text-align: center;
        }
        .bar-bg {
            width: 100%;
            height: 10px;
            background: #e2e8f0;
            border-radius: 999px;
            overflow: hidden;
            margin: 10px 0 16px 0;
        }
        .meta-chip {
            display: inline-block;
            background: #e0f2fe;
            border: 1px solid #bae6fd;
            color: #075985;
            font-size: 0.75rem;
            padding: 4px 10px;
            border-radius: 6px;
            margin-right: 6px;
            margin-top: 8px;
        }
        .placeholder-box {
            background: #ffffff;
            border: 1px dashed #94a3b8;
            border-radius: 16px;
            padding: 54px 24px;
            text-align: center;
            color: #64748b;
        }
        .dist-bar-wrap {
            background: #e2e8f0;
            border-radius: 999px;
            height: 12px;
            width: 100%;
            overflow: hidden;
            margin: 6px 0 12px 0;
        }
    </style>
    """, unsafe_allow_html=True)

# ---------------- ANTARMUKA UTAMA ----------------
def main():
    st.set_page_config(page_title="Forensic Image AI | ELA + MobileNetV2 + CBAM", layout="wide")
    terapkan_tema()

    # --- SIDEBAR ---
    with st.sidebar:
        st.markdown("""
        <div class="brand-card">
            <div class="brand-title">Forensic Image AI</div>
            <div class="brand-sub">MobileNetV2 | ELA | CBAM</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<p class='side-label'>NAVIGASI</p>", unsafe_allow_html=True)
        halaman = st.radio(
            "Menu Navigasi",
            ["Beranda", "Analisis Dataset (EDA)", "Prapemrosesan", "Klasifikasi Manipulasi"],
            label_visibility="collapsed"
        )

        st.markdown("<hr style='border-color: #dbe4ef; margin: 14px 0;'>", unsafe_allow_html=True)
        st.markdown("<p class='side-label'>KONFIGURASI MODEL</p>", unsafe_allow_html=True)
        rasio = st.radio("Rasio pembagian data", ["80:10:10", "70:20:10"])
        jenis = st.radio("Arsitektur", ["Baseline + ELA", "ELA + CBAM"])

        nama_file = MODEL_FILES[(rasio, jenis)]
        path = os.path.join(MODEL_DIR, nama_file)
        model_ada = os.path.exists(path)

        if model_ada:
            st.markdown(f"""
            <div class="status-box">
                <div class="status-title">Model Siap</div>
                <div class="status-desc">
                    <b>{jenis}</b> (Split {rasio})<br>
                    <span style="font-size:0.7rem; color:#64748b;">{nama_file}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.error(f"File model tidak ditemukan:\n{path}")

        st.markdown("""
        <div style="text-align:center; margin-top:24px; font-size:0.74rem; color:#475569; line-height:1.5;">
            <b>Mochammad Rangga Lesmana</b><br>
            NIM 220411100010<br>
            <span style="color:#0369a1;">Teknik Informatika, UTM 2026</span>
        </div>
        """, unsafe_allow_html=True)

    if not model_ada:
        st.stop()
    model = muat_model(path)

    # ================================================================
    # HALAMAN 1: BERANDA
    # ================================================================
    if halaman == "Beranda":
        st.markdown("""
        <div class="hero-card">
            <div class="badge-pill">DIGITAL IMAGE FORENSICS | LIGHTWEIGHT DEEP LEARNING</div>
            <div class="hero-heading">
                Klasifikasi Forensik <span class="hero-highlight">Manipulasi Citra Digital</span> Berbasis MobileNetV2 & CBAM
            </div>
            <div class="hero-sub">
                Sistem klasifikasi biner (<i>Authentic</i> vs <i>Tampered</i>) untuk menklasifikasi rekayasa <i>copy-move</i> dan
                <i>image splicing</i> menggunakan <b>Error Level Analysis (ELA) In-Memory</b> pada <b>12.614 citra</b> dataset
                <b>CASIA v2.0</b> skala penuh tanpa pembatasan format maupun <i>undersampling</i>.
            </div>
            <div class="tag-row">
                <span class="tech-tag">MobileNetV2 (ImageNet Pre-trained)</span>
                <span class="tech-tag">CBAM (CAM r=16, SAM 7x7)</span>
                <span class="tech-tag">ELA In-Memory (Q=75, Scale 10)</span>
                <span class="tech-tag">CASIA v2.0 Full-Scale (12.614 Citra)</span>
                <span class="tech-tag">Stratified Split & Class Weight</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown("""
            <div class="info-card">
                <div class="info-card-val">12.614</div>
                <div class="info-card-lbl">Total Dataset CASIA v2.0</div>
                <div class="info-card-sub">7.491 Authentic | 5.123 Tampered</div>
            </div>
            """, unsafe_allow_html=True)
        with c2:
            st.markdown("""
            <div class="info-card" style="border-top-color:#0d9488;">
                <div class="info-card-val">1,46 : 1</div>
                <div class="info-card-lbl">Rasio Ketimpangan Kelas</div>
                <div class="info-card-sub">Ditangani via Class Weight</div>
            </div>
            """, unsafe_allow_html=True)
        with c3:
            st.markdown("""
            <div class="info-card" style="border-top-color:#6366f1;">
                <div class="info-card-val">1.263</div>
                <div class="info-card-lbl">Sampel Data Uji (10%)</div>
                <div class="info-card-sub">750 Authentic | 513 Tampered</div>
            </div>
            """, unsafe_allow_html=True)
        with c4:
            st.markdown("""
            <div class="info-card" style="border-top-color:#d97706;">
                <div class="info-card-val">51 - 154</div>
                <div class="info-card-lbl">Layer Fine-Tuning</div>
                <div class="info-card-sub">Layer 1-50 Frozen (ImageNet)</div>
            </div>
            """, unsafe_allow_html=True)

        col_a, col_b = st.columns([1.2, 1], gap="large")
        with col_a:
            st.markdown("""
            <div class="panel-card">
                <h4 style="margin-top:0; color:#0f172a;">Alur Kerja Penelitian (Bab III)</h4>
                <p style="color:#475569; font-size:0.88rem; line-height:1.65; margin-bottom:0;">
                    1. <b>Stratified Data Splitting:</b> Pembagian awal dataset menjadi data Latih, Validasi, dan Uji (rasio 80:10:10 dan 70:20:10) sebelum prapemrosesan untuk mencegah <i>data leakage</i>.<br>
                    2. <b>ELA In-Memory (Quality 75, Scale 10):</b> Rekompresi internal ke JPEG sehingga format <i>lossy</i> (JPEG) maupun <i>lossless</i> (BMP, TIFF) dapat diproses seragam.<br>
                    3. <b>Ekstraksi Fitur & Atensi:</b> Backbone MobileNetV2 (<i>fine-tuning</i> layer 51-154) menghasilkan peta fitur 7x7x1280 yang dipertajam oleh CBAM (CAM + SAM) pada Skenario 2.<br>
                    4. <b>Classifier Head:</b> Global Average Pooling, Dense 128 (ReLU), Dropout 0,5, lalu Output 1 Neuron Sigmoid (ambang 0,5).
                </p>
            </div>
            """, unsafe_allow_html=True)
        with col_b:
            st.markdown("""
            <div class="panel-card">
                <h4 style="margin-top:0; color:#0f172a;">Konfigurasi Pelatihan Model</h4>
                <p style="color:#475569; font-size:0.86rem; line-height:1.7; margin-bottom:0;">
                    <b>Resolusi Input:</b> 224 x 224 x 3 piksel (Normalisasi [0, 1])<br>
                    <b>Augmentasi Latih:</b> Horizontal Flip & Brightness (0,9 - 1,1)<br>
                    <b>Optimizer & LR:</b> Adam (Learning Rate awal 0,0001 / 1e-4)<br>
                    <b>Loss Function:</b> Binary Cross-Entropy + Class Weight<br>
                    <b>Batch Size & Callback:</b> 32, EarlyStopping (patience 10), ReduceLROnPlateau (faktor 0,5, patience 5)<br>
                    <b>Pembimbing I:</b> Dr. Bain Khusnul Khotimah, S.T., M.Kom<br>
                    <b>Pembimbing II:</b> Fifin Ayu Mufarroha, S.Kom., M.Kom
                </p>
            </div>
            """, unsafe_allow_html=True)

    # ================================================================
    # HALAMAN 2: ANALISIS DATASET (EDA)
    # ================================================================
    elif halaman == "Analisis Dataset (EDA)":
        st.markdown("""
        <div class="hero-card" style="padding: 24px 30px;">
            <div class="badge-pill">EXPLORATORY DATA ANALYSIS | CASIA V2.0</div>
            <div class="hero-heading" style="font-size: 1.8rem;">
                Komposisi & Distribusi <span class="hero-highlight">Dataset CASIA v2.0</span>
            </div>
            <div class="hero-sub" style="margin-bottom:0;">
                Dataset publik CASIA v2.0 (320x240 hingga 800x600 piksel; format JPEG, BMP, dan TIFF) digunakan secara penuh tanpa pemangkasan kelas (<i>undersampling</i>).
            </div>
        </div>
        """, unsafe_allow_html=True)

        c1, c2 = st.columns([1, 1.15], gap="large")
        with c1:
            st.markdown("""
            <div class="panel-card" style="margin-top:0;">
                <h4 style="margin-top:0; color:#0f172a;">Tabel 3.1 Komposisi Himpunan Data</h4>
                <div style="margin: 14px 0;">
                    <div style="display:flex; justify-content:space-between; font-size:0.86rem;">
                        <span style="color:#047857; font-weight:700;">Authentic (Label 0)</span>
                        <span><b>7.491</b> citra (59,39%)</span>
                    </div>
                    <div class="dist-bar-wrap">
                        <div style="width:59.39%; height:100%; background:#10b981;"></div>
                    </div>
                    <div style="display:flex; justify-content:space-between; font-size:0.86rem;">
                        <span style="color:#b91c1c; font-weight:700;">Tampered (Label 1: Copy-move & Splicing)</span>
                        <span><b>5.123</b> citra (40,61%)</span>
                    </div>
                    <div class="dist-bar-wrap">
                        <div style="width:40.61%; height:100%; background:#ef4444;"></div>
                    </div>
                </div>
                <p style="font-size:0.82rem; color:#475569; margin-bottom:0;">
                    Total keseluruhan berjumlah <b>12.614 citra</b> dengan rasio ketimpangan <b>1,46 : 1</b>.
                    Ketidakseimbangan ditangani secara matematis melalui pembobotan kelas (<i>class weight</i>) saat pelatihan.
                </p>
            </div>
            """, unsafe_allow_html=True)

        with c2:
            info = SPLIT_INFO[rasio]
            tr_a, tr_t, tr_tot = info["train"]
            va_a, va_t, va_tot = info["val"]
            te_a, te_t, te_tot = info["test"]
            p_tr, p_va, p_te = rasio.split(":")

            st.markdown(f"""
            <div class="panel-card" style="margin-top:0;">
                <h4 style="margin-top:0; color:#0f172a;">Tabel 3.2 Distribusi Split Aktif ({rasio})</h4>
                <table style="width:100%; border-collapse:collapse; font-size:0.85rem; color:#334155; margin-top:10px;">
                    <thead>
                        <tr style="border-bottom:1px solid #cbd5e1; color:#0369a1; text-align:left;">
                            <th style="padding:8px 6px;">Subset</th>
                            <th style="padding:8px 6px;">Porsi</th>
                            <th style="padding:8px 6px;">Authentic (0)</th>
                            <th style="padding:8px 6px;">Tampered (1)</th>
                            <th style="padding:8px 6px;">Total</th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr style="border-bottom:1px solid #e2e8f0;">
                            <td style="padding:8px 6px;">Data Latih (Train)</td>
                            <td style="padding:8px 6px;">{p_tr}%</td>
                            <td style="padding:8px 6px;">{tr_a:,}</td>
                            <td style="padding:8px 6px;">{tr_t:,}</td>
                            <td style="padding:8px 6px;"><b>{tr_tot:,}</b></td>
                        </tr>
                        <tr style="border-bottom:1px solid #e2e8f0;">
                            <td style="padding:8px 6px;">Data Validasi (Val)</td>
                            <td style="padding:8px 6px;">{p_va}%</td>
                            <td style="padding:8px 6px;">{va_a:,}</td>
                            <td style="padding:8px 6px;">{va_t:,}</td>
                            <td style="padding:8px 6px;"><b>{va_tot:,}</b></td>
                        </tr>
                        <tr style="border-bottom:1px solid #e2e8f0;">
                            <td style="padding:8px 6px;">Data Uji (Test)</td>
                            <td style="padding:8px 6px;">{p_te}%</td>
                            <td style="padding:8px 6px;">{te_a:,}</td>
                            <td style="padding:8px 6px;">{te_t:,}</td>
                            <td style="padding:8px 6px;"><b>{te_tot:,}</b></td>
                        </tr>
                        <tr style="color:#0f172a; font-weight:700;">
                            <td style="padding:8px 6px;">Total</td>
                            <td style="padding:8px 6px;">100%</td>
                            <td style="padding:8px 6px;">7.491</td>
                            <td style="padding:8px 6px;">5.123</td>
                            <td style="padding:8px 6px;">12.614</td>
                        </tr>
                    </tbody>
                </table>
                <p style="font-size:0.78rem; color:#64748b; margin-top:10px; margin-bottom:0;">
                    Data uji (1.263 citra) dikunci identik pada kedua rasio pembagian data untuk menjamin perbandingan <i>apple-to-apple</i>.
                </p>
            </div>
            """, unsafe_allow_html=True)

    # ================================================================
    # HALAMAN 3: PRAPEMROSESAN ELA
    # ================================================================
    elif halaman == "Prapemrosesan":
        st.markdown("""
        <div class="hero-card" style="padding: 24px 30px;">
            <div class="badge-pill">ERROR LEVEL ANALYSIS (ELA) IN-MEMORY</div>
            <div class="hero-heading" style="font-size: 1.8rem;">
                Simulasi <span class="hero-highlight">Prapemrosesan Forensik</span>
            </div>
            <div class="hero-sub" style="margin-bottom:0;">
                Persamaan ELA: <b>D(i, j) = |I(i, j) - I_comp(i, j)| x 10</b> pada kualitas rekompresi JPEG <b>Q = 75</b>,
                kemudian diseragamkan ke <b>224x224 piksel</b> dan dinormalisasi ke rentang <b>[0, 1]</b>.
            </div>
        </div>
        """, unsafe_allow_html=True)

        berkas_ela = st.file_uploader("Unggah citra untuk simulasi tahapan ELA", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"], key="ela_up")
        if berkas_ela is not None:
            bgr = cv2.imdecode(np.frombuffer(berkas_ela.getvalue(), np.uint8), cv2.IMREAD_COLOR)
            if bgr is not None:
                ekstensi = os.path.splitext(berkas_ela.name)[1].lower()
                ela = hitung_ela(bgr)
                _, tampil = siapkan_masukan(ela, ekstensi)

                col1, col2, col3 = st.columns(3)
                with col1:
                    tampil_gambar(st, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), f"1. Citra Asli ({bgr.shape[1]}x{bgr.shape[0]} px)")
                with col2:
                    tampil_gambar(st, cv2.cvtColor(ela, cv2.COLOR_BGR2RGB), f"2. Peta ELA In-Memory (Q={ELA_QUALITY}, Scale {ELA_SCALE})")
                with col3:
                    tampil_gambar(st, tampil, f"3. Tensor Masukan ({UKURAN}x{UKURAN} px)")
        else:
            st.markdown("""
            <div class="placeholder-box">
                <div style="font-weight:700; color:#334155;">Belum Ada Citra Diunggah</div>
                <div style="font-size:0.84rem; margin-top:4px;">Unggah citra (JPEG, PNG, BMP, atau TIFF) untuk mengamati pendaran anomali kompresi ELA.</div>
            </div>
            """, unsafe_allow_html=True)

    # ================================================================
    # HALAMAN 4: DETEKSI MANIPULASI (INFERENSI MODEL ASLI)
    # ================================================================
    elif halaman == "Klasifikasi Manipulasi":
        st.markdown(f"""
        <div class="hero-card" style="padding: 24px 30px;">
            <div class="badge-pill">AI-POWERED FORENSIC CLASSIFICATION</div>
            <div class="hero-heading" style="font-size: 1.85rem;">
                Prediksi <span class="hero-highlight">Manipulasi Citra Digital</span>
            </div>
            <div class="hero-sub" style="margin-bottom:0;">
                Unggah citra untuk dianalisis secara otomatis oleh bobot terlatih <b>{jenis}</b> pada rasio pembagian data <b>{rasio}</b>.
            </div>
        </div>
        """, unsafe_allow_html=True)

        kiri, kanan = st.columns([1.05, 1], gap="large")

        with kiri:
            st.markdown("#### Sumber Citra")
            berkas = st.file_uploader("Unggah citra", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"], label_visibility="collapsed")

            if berkas is not None:
                bgr = cv2.imdecode(np.frombuffer(berkas.getvalue(), np.uint8), cv2.IMREAD_COLOR)
                if bgr is None:
                    st.error("Citra tidak dapat dibaca.")
                    st.stop()
                ekstensi = os.path.splitext(berkas.name)[1].lower()
                ela = hitung_ela(bgr)
                x, tampil = siapkan_masukan(ela, ekstensi)

                tab_asli, tab_ela = st.tabs(["Citra Asli", f"Peta ELA ({UKURAN}x{UKURAN})"])
                with tab_asli:
                    tampil_gambar(st, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), berkas.name)
                with tab_ela:
                    tampil_gambar(st, tampil, f"Peta ELA (Q={ELA_QUALITY}, Scale {ELA_SCALE})")

                st.markdown(f"""
                <div>
                    <span class="meta-chip">{bgr.shape[1]}x{bgr.shape[0]} px</span>
                    <span class="meta-chip">{UKURAN}x{UKURAN} px</span>
                    <span class="meta-chip">ELA Q={ELA_QUALITY} | x{ELA_SCALE}</span>
                    <span class="meta-chip">{berkas.name}</span>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.info("Unggah satu berkas citra (JPG, PNG, BMP, atau TIFF) di atas untuk memulai analisis forensik.")

        with kanan:
            st.markdown("#### Hasil Klasifikasi")
            if berkas is not None:
                p, label = prediksi(model, x)
                p_tampered_pct = p * 100.0
                p_auth_pct = (1.0 - p) * 100.0

                if label == "Tampered":
                    st.markdown("""
                    <div class="result-card-tamp">
                        <div style="font-size:0.74rem; letter-spacing:0.08em; color:#b91c1c; font-weight:700;">HASIL KLASIFIKASI MODEL</div>
                        <div style="font-size:1.95rem; font-weight:800; color:#b91c1c; margin:6px 0;">Tampered (Termanipulasi)</div>
                        <div style="font-size:0.86rem; color:#475569;">
                            Terklasifikasi ketidaksinkronan tingkat kompresi (indikasi <i>image splicing</i> atau <i>copy-move</i>).
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    bar_color = "linear-gradient(90deg, #f59e0b, #ef4444)"
                    conf_display = p_tampered_pct
                else:
                    st.markdown("""
                    <div class="result-card-auth">
                        <div style="font-size:0.74rem; letter-spacing:0.08em; color:#047857; font-weight:700;">HASIL KLASIFIKASI MODEL</div>
                        <div style="font-size:1.95rem; font-weight:800; color:#047857; margin:6px 0;">Authentic (Asli)</div>
                        <div style="font-size:0.86rem; color:#475569;">
                            Distribusi eror kompresi seragam; tidak ditemukan anomali manipulasi di atas ambang batas.
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    bar_color = "linear-gradient(90deg, #10b981, #0ea5e9)"
                    conf_display = p_auth_pct

                st.markdown(f"""
                <div style="background:#ffffff; border:1px solid #dbe4ef; border-radius:16px; padding:20px; box-shadow:0 2px 8px rgba(15,23,42,0.05);">
                    <div style="display:flex; justify-content:space-between; font-size:0.84rem; color:#475569;">
                        <span>Confidence Score ({label})</span>
                        <span style="color:#0f172a; font-weight:700;">{conf_display:.2f}%</span>
                    </div>
                    <div class="bar-bg">
                        <div style="width:{conf_display:.2f}%; height:100%; background:{bar_color}; border-radius:999px;"></div>
                    </div>
                    <div style="display:grid; grid-template-columns:1fr 1fr; gap:12px;">
                        <div class="prob-box">
                            <div style="font-size:1.45rem; font-weight:800; color:#047857;">{p_auth_pct:.2f}%</div>
                            <div style="font-size:0.78rem; color:#475569; margin-top:4px;">Probabilitas Authentic</div>
                        </div>
                        <div class="prob-box">
                            <div style="font-size:1.45rem; font-weight:800; color:#b91c1c;">{p_tampered_pct:.2f}%</div>
                            <div style="font-size:0.78rem; color:#475569; margin-top:4px;">Probabilitas Tampered</div>
                        </div>
                    </div>
                    <div style="margin-top:14px; font-size:0.78rem; color:#64748b; text-align:center;">
                        Output Sigmoid P(Tampered): <b>{p:.4f}</b> | Ambang Batas: <b>{THRESHOLD}</b>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                if jenis == "ELA + CBAM":
                    h = peta_atensi(model, x)
                    if h is not None:
                        with st.expander("Peta Atensi Spasial CBAM (Merah = Bobot Tinggi)", expanded=True):
                            warna = cv2.applyColorMap((h * 255).astype(np.uint8), cv2.COLORMAP_JET)
                            warna = cv2.cvtColor(warna, cv2.COLOR_BGR2RGB)
                            gabung = cv2.addWeighted(tampil, 0.5, warna, 0.5, 0)
                            a, b = st.columns(2)
                            tampil_gambar(a, warna, "Heatmap Atensi CBAM")
                            tampil_gambar(b, gabung, "Overlay dengan Peta ELA")
            else:
                st.markdown("""
                <div class="placeholder-box">
                    <div style="font-weight:700; color:#334155; font-size:1.05rem;">Menunggu Citra Masukan</div>
                    <div style="font-size:0.84rem; margin-top:6px;">Unggah gambar di panel kiri untuk menampilkan hasil klasifikasi dan probabilitas model.</div>
                </div>
                """, unsafe_allow_html=True)

    st.markdown("<hr style='border-color: #dbe4ef; margin-top:30px;'>", unsafe_allow_html=True)
    st.caption("Catatan: Prediksi dihasilkan langsung oleh model terlatih pada dataset CASIA v2.0 sebagai alat bantu analisis forensik citra digital.")

if __name__ == "__main__":
    main()