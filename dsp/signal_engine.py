import numpy as np
from scipy.signal import iirnotch, filtfilt, butter, spectrogram

def generate_advanced_ecg_signal(heart_rate, pathology="Normal Sinus Rhythm", duration=4, sampling_rate=250):
    total_samples = duration * sampling_rate
    t = np.linspace(0, duration, total_samples)
    
    bps = heart_rate / 60.0
    period = 1.0 / bps
    clean_ecg = np.zeros(total_samples)
    
    jitter = 0.012 if pathology != "Arrhythmia (PVC)" else 0.04
    beat_count = int(duration * bps) + 1
    
    for i in range(beat_count):
        beat_center = i * period + np.random.normal(0, jitter)
        if beat_center > duration or beat_center < 0:
            continue
            
        r_amp, r_width, t_amp, t_delay = 1.2, 0.015, 0.25, 0.2
        
        if pathology == "Arrhythmia (PVC)" and i == 2:
            beat_center -= 0.15
            r_amp = 1.6         
            r_width = 0.045     
            t_amp = -0.4        
            t_delay = 0.25
            
        p_wave = 0.12 * np.exp(-((t - (beat_center - 0.15)) / 0.025)**2)
        q_wave = -0.15 * np.exp(-((t - (beat_center - 0.05)) / 0.005)**2)
        r_wave = r_amp * np.exp(-((t - beat_center) / r_width)**2)
        s_wave = -0.25 * np.exp(-((t + 0.04 - beat_center) / 0.010)**2)
        t_wave = t_amp * np.exp(-((t - (beat_center + t_delay)) / 0.045)**2)
        
        clean_ecg += p_wave + q_wave + r_wave + s_wave + t_wave
        
    powerline_noise = 0.30 * np.sin(2 * np.pi * 50 * t) 
    baseline_wander = 0.20 * np.sin(2 * np.pi * 0.45 * t) 
    emg_noise = np.random.normal(0, 0.035, total_samples) 
    
    noisy_ecg = clean_ecg + powerline_noise + baseline_wander + emg_noise
    return t, noisy_ecg, clean_ecg

def apply_digital_filters(noisy_signal, sampling_rate=250):
    b_notch, a_notch = iirnotch(w0=50.0, Q=25.0, fs=sampling_rate)
    notch_filtered = filtfilt(b_notch, a_notch, noisy_signal)
    
    nyquist = 0.5 * sampling_rate
    low = 0.5 / nyquist
    high = 45.0 / nyquist
    b_band, a_band = butter(N=3, Wn=[low, high], btype='band')
    fully_filtered = filtfilt(b_band, a_band, notch_filtered)
    
    return fully_filtered

def compute_spectrogram(signal, sampling_rate=250):
    # Çözünürlüğü jilet gibi yapmak için nperseg 128'e, overlap 110'a çekildi
    frequencies, times, spectrogram_data = spectrogram(signal, fs=sampling_rate, nperseg=128, noverlap=110)
    return times, frequencies, spectrogram_data