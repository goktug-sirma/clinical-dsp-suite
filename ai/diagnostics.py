import numpy as np

def analyze_cardiac_intelligence(t, ecg_signal, sampling_rate=250):
    threshold = 0.52 * np.max(ecg_signal)
    peak_indices = []
    min_distance = int(0.25 * sampling_rate) 
    
    i = 1
    while i < len(ecg_signal) - 1:
        if ecg_signal[i] > threshold and ecg_signal[i] > ecg_signal[i-1] and ecg_signal[i] > ecg_signal[i+1]:
            peak_indices.append(i)
            i += min_distance 
        else:
            i += 1
            
    detected_hr = 0.0
    sdnn = 0.0
    diagnosis = "Normal Sinus Rhythm"
    severity = "Success" 
    qt_interval_ms = 0.0
    
    if len(peak_indices) > 1:
        r_r_intervals = np.diff(np.array(peak_indices)) / sampling_rate * 1000.0 
        mean_r_r = np.mean(r_r_intervals)
        detected_hr = round(60000.0 / mean_r_r, 1)
        sdnn = round(np.std(r_r_intervals), 1)
        
        max_diff = np.max(r_r_intervals) - np.min(r_r_intervals)
        if max_diff > 180.0: 
            diagnosis = "Premature Ventricular Contraction (PVC) Detected"
            severity = "Error"
        elif detected_hr > 100:
            diagnosis = "Sinus Tachycardia"
            severity = "Warning"
        elif detected_hr < 60:
            diagnosis = "Sinus Bradycardia"
            severity = "Warning"
            
        qt_interval_ms = round(mean_r_r * 0.42, 1) 
        
    return peak_indices, detected_hr, sdnn, diagnosis, severity, qt_interval_ms