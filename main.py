import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import fft, fftfreq

# Custom Modüllerimizi Kurumsal Yapıdan Import Ediyoruz
from database.data_manager import load_data, save_data, delete_patient
from dsp.signal_engine import generate_advanced_ecg_signal, apply_digital_filters
from ai.diagnostics import analyze_cardiac_intelligence

# --- STREAMLIT WEB APP ---
st.set_page_config(page_title="Clinical Patient Management v3.0-Moduler", layout="wide")

st.title("🏥 Clinical Intelligence Engine & Advanced DSP Research Suite (Modüler)")
st.markdown("Enterprise-Grade Architecture: Decoupled UI, Data, Filter-Pipelines, and Expert AI Engine.")

db_data = load_data()
patients = db_data["patients"]

# Layout: Sidebar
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

# Main Screen Tabs
tab1, tab2, tab3 = st.tabs(["📋 Clinical Database", "📊 Analytics Dashboard", "👁️ AI Cardiology Research Center"])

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
    st.subheader("👁️ Automated Neural Pattern Recognition & Segmentation Lab")
    if not patients:
        st.info("Register a patient to access the AI Diagnostic suite.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            patient_options = {f"ID {p['id']}: {p['first_name']} {p['last_name']}": p for p in patients}
            selected_patient_key = st.selectbox("Select Patient for Screening:", list(patient_options.keys()))
            selected_patient = patient_options[selected_patient_key]
            p_hr = selected_patient.get("vitals", {}).get("heart_rate", 72)
        with c2:
            sim_pathology = st.selectbox("Simulate Clinical Pathology Scenario:", 
                                         ["Normal Sinus Rhythm", "Arrhythmia (PVC)"])
        
        # Modüllerimizden fonksiyonları çağırıyoruz
        sampling_rate = 250
        time, noisy_signal, clean_reference = generate_advanced_ecg_signal(heart_rate=p_hr, pathology=sim_pathology, sampling_rate=sampling_rate)
        filtered_signal = apply_digital_filters(noisy_signal, sampling_rate=sampling_rate)
        peaks, computed_hr, sdnn, ai_diagnosis, ai_severity, qt_ms = analyze_cardiac_intelligence(time, filtered_signal, sampling_rate=sampling_rate)
        
        st.markdown("### 🧠 Real-time AI Automated Diagnosis Board")
        if ai_severity == "Error":
            st.error(f"🚨 **CRITICAL DIAGNOSIS:** {ai_diagnosis} | Computed HR: {computed_hr} BPM | SDNN: {sdnn} ms")
        elif ai_severity == "Warning":
            st.warning(f"⚠️ **PHYSIOLOGICAL ALERT:** {ai_diagnosis} | Computed HR: {computed_hr} BPM")
        else:
            st.success(f"✅ **CARDIOVASCULAR HEALTH:** {ai_diagnosis} | Computed HR: {computed_hr} BPM")
            
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        with col_m1:
            st.metric(label="Calculated R-R Mean", value=f"{round(60000.0/computed_hr, 1) if computed_hr>0 else 0} ms")
        with col_m2:
            st.metric(label="Automated QT-Segment", value=f"{qt_ms} ms")
        with col_m3:
            st.metric(label="Autonomic Jitter (SDNN)", value=f"{sdnn} ms")
        with col_m4:
            st.metric(label="Clinical State", value="⚠️ Ventricular Focus" if sim_pathology == "Arrhythmia (PVC)" else "Stable Sinus")

        pane1, pane2 = st.columns([3, 2])
        
        with pane1:
            st.markdown("#### ⏳ Time-Domain Diagnostic Waveform")
            fig_time, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
            
            ax1.plot(time, noisy_signal, color='#e74c3c', linewidth=0.9, alpha=0.7)
            ax1.set_ylabel("Amplitude")
            ax1.grid(True, linestyle=':')
            
            ax2.plot(time, filtered_signal, color='#1abc9c', linewidth=1.5)
            if len(peaks) > 0:
                ax2.scatter(time[peaks], filtered_signal[peaks], color='#9b59b6', marker='*', s=150, zorder=5, label='AI Detected R-Peak')
                if sim_pathology == "Arrhythmia (PVC)" and len(peaks) >= 3:
                    pvc_time = time[peaks[2]]
                    ax2.axvspan(pvc_time - 0.2, pvc_time + 0.3, color='#e74c3c', alpha=0.15, label='Abnormal Ventricular Pattern')
            ax2.set_xlabel("Time (seconds)")
            ax2.set_ylabel("Amplitude")
            ax2.grid(True, linestyle=':')
            ax2.legend(loc='upper right', fontsize=8)
            st.pyplot(fig_time)
            
        with pane2:
            st.markdown("#### ⚡ Fourier Magnitude Spectrum (FFT)")
            N = len(time)
            xf = fftfreq(N, 1 / sampling_rate)[:N//2]
            fft_noisy_side = 2.0/N * np.abs(fft(noisy_signal)[0:N//2])
            fft_filtered_side = 2.0/N * np.abs(fft(filtered_signal)[0:N//2])
            
            fig_freq, ax_f = plt.subplots(figsize=(7, 6))
            ax_f.plot(xf, fft_noisy_side, color='#e74c3c', linewidth=0.9, alpha=0.5, label='Pre-Filter')
            ax_f.plot(xf, fft_filtered_side, color='#1abc9c', linewidth=1.3, label='Clean')
            ax_f.set_xlim(0, 80)
            ax_f.set_ylim(0, 0.4)
            ax_f.grid(True, linestyle=':')
            ax_f.legend(loc='upper right')
            st.pyplot(fig_freq)