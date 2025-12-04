# -*- coding: utf-8 -*-
"""

Auteur : Malik + copilot

Streamlit FFT + Reconstruction (Marche & Amplitude)
- Rééchantillonnage si temps non uniforme (linéaire, pas dt_médian)
- Reconstruction complète et 'Top K' avec K ≤ 10 (par défaut 10)
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from io import BytesIO

st.set_page_config(page_title="FFT & Reconstruction", layout="wide")
st.title("📊 FFT & Reconstruction — Marche / Amplitude")

# =========================
# Helpers
# =========================
def resample_to_uniform(t, x):
    """
    Rééchantillonne (t, x) sur une grille uniforme [t0 .. tN-1] avec dt=dt_médian.
    Retourne: t_u, x_u, fs, info (dict)
    """
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float)

    # Tri par temps + suppression éventuelle de doublons
    order = np.argsort(t)
    t = t[order]
    x = x[order]
    mask_unique = np.concatenate(([True], np.diff(t) > 0))
    t = t[mask_unique]
    x = x[mask_unique]

    if len(t) < 2:
        raise ValueError("Temps insuffisant après nettoyage (besoin d'au moins 2 échantillons).")

    dt_diff = np.diff(t)
    dt_med = float(np.median(dt_diff))

    # Grille uniforme (même durée environ, arrondi pour couvrir la fin)
    N_u = int(np.round((t[-1] - t[0]) / dt_med)) + 1
    t_u = t[0] + np.arange(N_u) * dt_med

    # Interpolation linéaire
    x_u = np.interp(t_u, t, x)

    # Indicateur de non-uniformité
    tol = 1e-6 * max(1.0, dt_med)
    non_uniform = bool(np.max(np.abs(dt_diff - dt_med)) > tol)

    fs = 1.0 / dt_med
    info = {
        "dt_med": dt_med,
        "fs": fs,
        "non_uniform": non_uniform,
        "N_u": N_u
    }
    return t_u, x_u, fs, info

def analyse_fft(signal_u, fs):
    """
    FFT monolatérale (rfft) + reconstructions.
    Retourne: spec_df (fréquences croissantes), top_df (trié par amplitude), X, rec_full
    """
    N = len(signal_u)
    X = np.fft.rfft(signal_u, n=N)
    freqs = np.fft.rfftfreq(N, d=1.0/fs)
    amp = np.abs(X) * 2.0 / N
    spec_df = pd.DataFrame({
        "Fréquence (Hz)": freqs,
        "Amplitude": amp,
        "Période (s)": np.where(freqs != 0, 1.0/freqs, np.nan)
    })
    top_df = spec_df.sort_values("Amplitude", ascending=False)
    rec_full = np.fft.irfft(X, n=N)
    return spec_df, top_df, X, rec_full

def reconstruct_topk(X, N, k):
    """Garde les k plus grands coefficients (en magnitude) sur le spectre rfft, puis IFFT."""
    mag = np.abs(X)
    idx_sorted = np.argsort(mag)[::-1]
    keep = idx_sorted[:k]
    Xk = np.zeros_like(X)
    Xk[keep] = X[keep]
    rec = np.fft.irfft(Xk, n=N)
    return rec, keep

def compute_metrics(x, xr):
    err = x - xr
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    return mae, rmse, err

# =========================
# UI
# =========================
uploaded_file = st.file_uploader(
    "📥 Choisir un fichier Excel (colonnes: Temps, Marche, Amplitude)",
    type=["xlsx", "xls"]
)

with st.sidebar:
    st.header("⚙️ Paramètres")
    # Top K limité à 10 maximum
    topk = st.number_input(
        "Top K fréquences (reconstruction parcimonieuse)",
        min_value=1, max_value=10, value=10, step=1
    )
    show_tables = st.checkbox("Afficher tables Top 10 à l'écran", value=True)
    show_plots = st.checkbox("Afficher les graphiques", value=True)

if not uploaded_file:
    st.info("💡 Charge un Excel contenant **Temps**, **Marche**, **Amplitude**.")
    st.stop()

# =========================
# Lecture & validations
# =========================
try:
    df = pd.read_excel(uploaded_file, engine="openpyxl")
except Exception:
    df = pd.read_excel(uploaded_file)

required = ["Temps", "Marche", "Amplitude"]
if not all(c in df.columns for c in required):
    st.error(f"Le fichier doit contenir les colonnes : {required}")
    st.stop()

df = df.dropna(subset=required).copy()

t = df["Temps"].values
x_m = df["Marche"].values
x_a = df["Amplitude"].values

# =========================
# Rééchantillonnage uniforme (gestion non-uniforme)
# =========================
t_u_m, xm_u, fs_m, info_m = resample_to_uniform(t, x_m)
t_u_a, xa_u, fs_a, info_a = resample_to_uniform(t, x_a)

if info_m["non_uniform"] or info_a["non_uniform"]:
    st.warning("⚠️ Échantillonnage non uniforme détecté. Les signaux ont été **rééchantillonnés linéairement** au pas `dt_médian` avant FFT.")

# =========================
# FFT + Reconstructions
# =========================
spec_m, top_m, X_m, rec_m_full = analyse_fft(xm_u, fs_m)
spec_a, top_a, X_a, rec_a_full = analyse_fft(xa_u, fs_a)

rec_m_topk, keep_m = reconstruct_topk(X_m, len(xm_u), int(topk))
rec_a_topk, keep_a = reconstruct_topk(X_a, len(xa_u), int(topk))

# =========================
# Métriques (comparaison sur grille uniforme)
# =========================
mae_m_full, rmse_m_full, err_m_full = compute_metrics(xm_u, rec_m_full)
mae_a_full, rmse_a_full, err_a_full = compute_metrics(xa_u, rec_a_full)

mae_m_topk, rmse_m_topk, err_m_topk = compute_metrics(xm_u, rec_m_topk)
mae_a_topk, rmse_a_topk, err_a_topk = compute_metrics(xa_u, rec_a_topk)

# =========================
# Résumés & affichage
# =========================
st.subheader("✅ Résultats — Top fréquences (amplitudes)")
col1, col2 = st.columns(2)
with col1:
    st.markdown("**Marche — Top 10**")
    if show_tables:
        st.dataframe(top_m.head(10))
with col2:
    st.markdown("**Amplitude — Top 10**")
    if show_tables:
        st.dataframe(top_a.head(10))

st.subheader("📏 Métriques")
colm, cola = st.columns(2)
with colm:
    st.write("**Marche**")
    st.write(f"Reconstruction complète — MAE: `{mae_m_full:.6g}`, RMSE: `{rmse_m_full:.6g}`")
    st.write(f"Top {topk} fréquences — MAE: `{mae_m_topk:.6g}`, RMSE: `{rmse_m_topk:.6g}`")
with cola:
    st.write("**Amplitude**")
    st.write(f"Reconstruction complète — MAE: `{mae_a_full:.6g}`, RMSE: `{rmse_a_full:.6g}`")
    st.write(f"Top {topk} fréquences — MAE: `{mae_a_topk:.6g}`, RMSE: `{rmse_a_topk:.6g}`")

# =========================
# Graphiques
# =========================
if show_plots:
    st.subheader("📈 Spectres (fréquences croissantes)")
    figS, axS = plt.subplots()
    axS.plot(spec_m["Fréquence (Hz)"], spec_m["Amplitude"], label="Marche")
    axS.plot(spec_a["Fréquence (Hz)"], spec_a["Amplitude"], label="Amplitude", alpha=0.8)
    axS.set_xlabel("Fréquence (Hz)")
    axS.set_ylabel("Amplitude")
    axS.grid(True, alpha=0.3)
    axS.legend()
    st.pyplot(figS)

    st.subheader("🧪 Comparaison temporelle (sur grille uniforme)")
    # Marche
    figM, axM = plt.subplots()
    axM.plot(t_u_m, xm_u, label="Original (rééchantillonné)")
    axM.plot(t_u_m, rec_m_full, label="Reconstruit (full)", alpha=0.9)
    axM.plot(t_u_m, rec_m_topk, label=f"Reconstruit (Top {topk})", alpha=0.9)
    axM.set_title("Marche : Original vs Reconstruit")
    axM.set_xlabel("Temps (s)"); axM.set_ylabel("Amplitude")
    axM.grid(True, alpha=0.3); axM.legend()
    st.pyplot(figM)

    # Amplitude
    figA, axA = plt.subplots()
    axA.plot(t_u_a, xa_u, label="Original (rééchantillonné)")
    axA.plot(t_u_a, rec_a_full, label="Reconstruit (full)", alpha=0.9)
    axA.plot(t_u_a, rec_a_topk, label=f"Reconstruit (Top {topk})", alpha=0.9)
    axA.set_title("Amplitude : Original vs Reconstruit")
    axA.set_xlabel("Temps (s)"); axA.set_ylabel("Amplitude")
    axA.grid(True, alpha=0.3); axA.legend()
    st.pyplot(figA)

# =========================
# Export Excel
# =========================
st.subheader("📤 Export Excel")

output = BytesIO()
with pd.ExcelWriter(output, engine="openpyxl") as writer:
    # Spectres complets
    spec_m.to_excel(writer, sheet_name="Spectre_Marche_Complet", index=False)
    spec_a.to_excel(writer, sheet_name="Spectre_Amplitude_Complet", index=False)

    # Top 10
    top_m.head(10).to_excel(writer, sheet_name="Top10_Marche", index=False)
    top_a.head(10).to_excel(writer, sheet_name="Top10_Amplitude", index=False)

    # Comparaisons (sur grille uniforme)
    pd.DataFrame({
        "Temps (s)": t_u_m,
        "Original (rééchant.)": xm_u,
        "Reconstruit_full": rec_m_full,
        f"Reconstruit_top{topk}": rec_m_topk,
        "Erreur_full": xm_u - rec_m_full,
        f"Erreur_top{topk}": xm_u - rec_m_topk
    }).to_excel(writer, sheet_name="Comparaison_Marche", index=False)

    pd.DataFrame({
        "Temps (s)": t_u_a,
        "Original (rééchant.)": xa_u,
        "Reconstruit_full": rec_a_full,
        f"Reconstruit_top{topk}": rec_a_topk,
        "Erreur_full": xa_u - rec_a_full,
        f"Erreur_top{topk}": xa_u - rec_a_topk
    }).to_excel(writer, sheet_name="Comparaison_Amplitude", index=False)

    # Métriques
    pd.DataFrame([
        {"Signal":"Marche", "Type":"Full", "MAE":mae_m_full, "RMSE":rmse_m_full},
        {"Signal":"Marche", f"Type":"Top{topk}", "MAE":mae_m_topk, "RMSE":rmse_m_topk},
        {"Signal":"Amplitude", "Type":"Full", "MAE":mae_a_full, "RMSE":rmse_a_full},
        {"Signal":"Amplitude", f"Type":"Top{topk}", "MAE":mae_a_topk, "RMSE":rmse_a_topk},
    ]).to_excel(writer, sheet_name="Metriques", index=False)

st.download_button("📥 Télécharger les résultats (Excel)", data=output.getvalue(),
                   file_name="fft_reconstruction_top10.xlsx")
