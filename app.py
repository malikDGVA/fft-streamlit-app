import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from io import BytesIO

st.set_page_config(page_title="Analyse FFT", layout="wide")
st.title("📊 Analyse FFT - Marche & Amplitude")

uploaded_file = st.file_uploader("Choisir un fichier Excel", type=["xlsx", "xls"])

if uploaded_file:
    df = pd.read_excel(uploaded_file)
    
    # Vérification des colonnes
    if not all(col in df.columns for col in ["Temps", "Marche", "Amplitude"]):
        st.error("Le fichier doit contenir les colonnes : Temps, Marche, Amplitude")
    else:
        t = df["Temps"].values
        signal_marche = df["Marche"].values
        signal_amplitude = df["Amplitude"].values

        N = len(t)
        dt = t[1] - t[0]

        def calcul_fft(signal):
            fft_vals = np.fft.rfft(signal)
            freqs = np.fft.rfftfreq(N, d=dt)
            magnitude = np.abs(fft_vals) * 2 / N
            spectre = pd.DataFrame({
                "Fréquence (Hz)": freqs,
                "Amplitude": magnitude,
                "Période (s)": 1 / freqs
            })
            return spectre.sort_values(by="Amplitude", ascending=False)

        spectre_marche = calcul_fft(signal_marche)
        spectre_amplitude = calcul_fft(signal_amplitude)

        # Résumé
        st.subheader("✅ Résultats")
        col1, col2 = st.columns(2)
        with col1:
            st.write("**Top 15 fréquences - Marche**")
            st.dataframe(spectre_marche.head(15))
        with col2:
            st.write("**Top 15 fréquences - Amplitude**")
            st.dataframe(spectre_amplitude.head(15))

        # Graphiques
        st.subheader("📈 Spectres")
        fig1, ax1 = plt.subplots()
        ax1.plot(spectre_marche["Fréquence (Hz)"], spectre_marche["Amplitude"])
        ax1.set_title("Spectre Marche")
        ax1.set_xlabel("Fréquence (Hz)")
        ax1.set_ylabel("Amplitude")
        st.pyplot(fig1)

        fig2, ax2 = plt.subplots()
        ax2.plot(spectre_amplitude["Fréquence (Hz)"], spectre_amplitude["Amplitude"], color='orange')
        ax2.set_title("Spectre Amplitude")
        ax2.set_xlabel("Fréquence (Hz)")
        ax2.set_ylabel("Amplitude")
        st.pyplot(fig2)

        # Export Excel
        output = BytesIO()
        with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
            spectre_marche.head(15).to_excel(writer, sheet_name="Marche", index=False)
            spectre_amplitude.head(15).to_excel(writer, sheet_name="Amplitude", index=False)
        st.download_button("📥 Télécharger les résultats Excel", data=output.getvalue(), file_name="frequences_signaux.xlsx")

        # Export PNG
        img_buffer1 = BytesIO()
        fig1.savefig(img_buffer1, format='png')
        img_buffer2 = BytesIO()
        fig2.savefig(img_buffer2, format='png')

        st.download_button("📥 Télécharger Spectre Marche (PNG)", data=img_buffer1.getvalue(), file_name="spectre_marche.png")
        st.download_button("📥 Télécharger Spectre Amplitude (PNG)", data=img_buffer2.getvalue(), file_name="spectre_amplitude.png")
