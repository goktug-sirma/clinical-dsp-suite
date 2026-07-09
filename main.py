import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import fft, fftfreq

from database.data_manager import load_data, save_data, delete_patient
from dsp.signal_engine import generate_advanced_ecg_signal, apply_digital_filters, compute_spectrogram
from ai.diagnostics import analyze_cardiac_intelligence
from ai.ml_classifier import train_static_cardiac_model, predict_pathology_with_ml

if 'ml_model' not in st.session_state:
    st.session_state['ml_model'] = train_static_cardiac_model()

st.set_page_config(page_title="Clinical Research Suite v4.1", layout="wide")
st.title("🏥 Clinical Intelligence Platform & Advanced DSP Labs (v4.1)")
st.markdown("Architectural Paradigm: Decoupled UI, High-Res STFT Spectrograms, and Calibrated Random Forest Model.")

db_data = load_data()
patients = db_data["patients"]

with st.sidebar:
    st.header("👤 Patient Registration")
    with st.form("patient_form", clear_on_submit=True):
        f_name = st.text_input("First Name")
        l_name = st.text_input("Last Name")
        age = st.number_input("Age", min_value=1, max_value=120, value=30)
        gender = st.selectbox("Gender", ["Male", "Female", "Other"])
        height = st.number_input("Height (cm)", min_value=50.0, max_value=250.0, value=175.0, step=0.5)
        weight = st.number_input("Weight (kg)", min_value=10.0, max_value=300.0, value=70.0, step=0.5)
        hr = st.number_input("Heart Rate (bpm)", min_value=30, max_value=200, value=72)
        sys = st.number_input("Systolic BP (mmHg)", min_value=50, max_value=250, value=120)
        dia = st.number_input("Diastolic BP (mmHg)", min_value=30, max_value=150, value=80)
        submit_btn = st.form_submit_button(label="➕ Add Patient")

    if submit_btn:
        if f_name.strip() and l_name.strip():
            db_data["last_id"] += 1
            next_id = db_data["last_id"]
            bmi = round(weight / ((height / 100) ** 2), 1)
            bmi_status = "Underweight" if bmi < 18.5 else "Normal" if bmi < 25 else "Overweight" if bmi < 30 else "Obese"
            
            new_patient = {
                "id": next_id, "first_name": f_name.strip(), "last_name": l_name.strip(),
                "age": age, "gender": gender, "height": height, "weight": weight,
                "bmi": bmi, "bmi_status": bmi_status,
                "vitals": {"heart_rate": hr, "blood_pressure": f"{sys}/{dia}"}
            }
            db_data["patients"].append(new_patient)
            save_data(db_data)
            st.success(f"Success: {f_name} {l_name} added!")
            st.rerun()

tab1, tab2, tab3 = st.tabs(["📋 Clinical Database", "📊 Analytics Dashboard", "🔬 Advanced AI & Spectrogram Lab"])

with tab1:
    st.subheader("Registered Patients")
    if not patients:
        st.info("No patients registered yet.")
    else:
        display_data = [{
            "ID": p["id"], "Full Name": f"{p['first_name']} {p['last_name']}",
            "Age": p["age"], "Gender": p["gender"], "Height/Weight": f"{p['height']}/{p['weight']}",
            "BMI (Status)": f"{p['bmi']} ({p['bmi_status']})",
            "HR (bpm)": p.get("vitals", {}).get("heart_rate", "-"),
            "BP (mmHg)": p.get("vitals", {}).get("blood_pressure", "-/-")
        } for p in patients]
        st.dataframe(display_data, use_container_width=True, hide_index=True)
        
        st.markdown("---")
        patient_ids = [p["id"] for p in patients]
        delete_id = st.selectbox("Select Patient ID to delete:", [None] + patient_ids, key="del_sel")
        if st.button("🗑️ Delete Selected Patient", type="secondary") and delete_id is not None:
            db_data = delete_patient(db_data, delete_id)
            st.warning(f"Patient ID {delete_id} deleted.")
            st.rerun()

with tab2:
    st.subheader("Real-time Clinical Visualizations")
    if not patients:
        st.info("Add data to unlock analytics.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("### BMI Distribution")
            cats = ["Underweight", "Normal", "Overweight", "Obese"]
            counts = [[p.get("bmi_status", "Normal") for p in patients].count(c) for c in cats]
            fig1, ax1 = plt.subplots()
            ax1.bar(cats, counts, color=['#5dade2', '#58d68d', '#f5b041', '#ec7063'], edgecolor='black', alpha=0.8)
            st.pyplot(fig1)
        with col2:
            st.markdown("### Age vs. Heart Rate Mapping")
            fig2, ax2 = plt.subplots()
            ax2.scatter([p["age"] for p in patients], [p.get("vitals", {}).get("heart_rate", 72) for p in patients], color='#9b59b6', s=120, edgecolors='black')
            ax2.axhspan(60, 100, color='#58d68d', alpha=0.15, label='Normal Range')
            ax2.set_xlabel("Age"), ax2.set_ylabel("Heart Rate (bpm)"), ax2.legend(), ax2.grid(True, linestyle='--')
            st.pyplot(fig2)

with tab3:
    st.subheader("🔬 Real-time Short-Time Fourier Transform & Random Forest Core")
    if not patients:
        st.info("Register a patient to access the v4.1 Research Suite.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            patient_options = {f"ID {p['id']}: {p['first_name']} {p['last_name']}": p for p in patients}
            selected_patient_key = st.selectbox("Select Patient for Screening:", list(patient_options.keys()))
            selected_patient = patient_options[selected_patient_key]
            p_hr = selected_patient.get("vitals", {}).get("heart_rate", 72)
        with c2:
            sim_pathology = st.selectbox("Simulate Clinical Pathology Scenario:", ["Normal Sinus Rhythm", "Arrhythmia (PVC)"])
        
        sampling_rate = 250
        time, noisy_signal, clean_reference = generate_advanced_ecg_signal(heart_rate=p_hr, pathology=sim_pathology, sampling_rate=sampling_rate)
        filtered_signal = apply_digital_filters(noisy_signal, sampling_rate=sampling_rate)
        
        peaks, computed_hr, sdnn, ai_diag, ai_sev, qt_ms = analyze_cardiac_intelligence(time, filtered_signal, sampling_rate=sampling_rate)
        
        r_r_intervals_ms = np.diff(np.array(peaks)) / sampling_rate * 1000.0 if len(peaks) > 1 else np.array([])
        ml_diagnosis, ml_confidence = predict_pathology_with_ml(st.session_state['ml_model'], r_r_intervals_ms, filtered_signal)
        
        st.markdown("### 🤖 Live Machine Learning Classifier Output")
        ml_col1, ml_col2 = st.columns([3, 1])
        with ml_col1:
            if "Normal" in ml_diagnosis:
                st.success(f"🧠 **Random Forest Prediction:** {ml_diagnosis}")
            else:
                st.error(f"🚨 **Random Forest Pathological Detection:** {ml_diagnosis}")
        with ml_col2:
            st.metric(label="ML Model Confidence", value=f"{ml_confidence} %")

        pane1, pane2 = st.columns([3, 2])
        
        with pane1:
            st.markdown("#### ⏳ Filtered Signal & Live Time-Frequency Spectrogram")
            
            # Akademik şablonu zorla devreye sokuyoruz
            fig_time, (ax_sig, ax_spec) = plt.subplots(2, 1, figsize=(10, 7.5))
            fig_time.subplots_adjust(hspace=0.38)
            
            ax_sig.plot(time, filtered_signal, color='#2b6cb0', linewidth=1.8, label='Filtered ECG')
            if len(peaks) > 0:
                ax_sig.scatter(time[peaks], filtered_signal[peaks], color='#dd6b20', marker='o', s=60, zorder=5, label='Detected R-Peaks')
            ax_sig.set_title("Cascaded Filter Output (Time Domain)", fontsize=10, weight='bold')
            ax_sig.set_ylabel("Amplitude (mV)", fontsize=9)
            ax_sig.set_xlim(0, 4)
            ax_sig.legend(loc='upper right', fontsize=8)
            
            # Yüksek Çözünürlüklü MAGMA Spektrogram Motoru
            spec_times, spec_freqs, spec_data = compute_spectrogram(filtered_signal, sampling_rate)
            pcm = ax_spec.pcolormesh(spec_times, spec_freqs, 10 * np.log10(spec_data + 1e-10), cmap='magma', shading='gouraud')
            ax_spec.set_title("Short-Time Fourier Transform Spectrogram (Time-Frequency Domain)", fontsize=10, weight='bold')
            ax_spec.set_xlabel("Time (seconds)", fontsize=9)
            ax_spec.set_ylabel("Frequency (Hz)", fontsize=9)
            ax_spec.set_ylim(0, 45) 
            
            cbar = fig_time.colorbar(pcm, ax=ax_spec, pad=0.02, aspect=15)
            cbar.set_label('Power Spectral Density (dB/Hz)', fontsize=8)
            
            st.pyplot(fig_time)
            
        with pane2:
            st.markdown("#### ⚡ Standard FFT Magnitude Spectrum")
            N = len(time)
            xf = fftfreq(N, 1 / sampling_rate)[:N//2]
            fft_noisy_side = 2.0/N * np.abs(fft(noisy_signal)[0:N//2])
            fft_filtered_side = 2.0/N * np.abs(fft(filtered_signal)[0:N//2])
            
            fig_freq, ax_f = plt.subplots(figsize=(7, 6.3))
            ax_f.plot(xf, fft_noisy_side, color='#e53e3e', linewidth=0.8, alpha=0.35, label='Raw Input')
            ax_f.plot(xf, fft_filtered_side, color='#38a169', linewidth=1.5, label='Filtered Output')
            ax_f.set_title("Fourier Transformation Power Profile", fontsize=10, weight='bold')
            ax_f.set_xlabel("Frequency (Hz)", fontsize=9)
            ax_f.set_ylabel("Magnitude", fontsize=9)
            ax_f.set_xlim(0, 75)
            ax_f.set_ylim(0, 0.35)
            ax_f.legend(loc='upper right', fontsize=9)
            st.pyplot(fig_freq)