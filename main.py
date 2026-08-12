import os
import logging
import pandas as pd
import numpy as np
import mne

# -------------------------------
# CONFIGURATION
# -------------------------------

DATA_ROOT = './data'
EEG_FOLDERS = ['ecg', 'emg', 'mov']
OUTPUT_DIR = './output'
os.makedirs(OUTPUT_DIR, exist_ok=True)

TEST_MODE = True

WINDOW_SIZE = 300  # 5 min
WINDOW_STRIDE = 60  # 1 min

LOG_FORMAT = '%(asctime)s %(levelname)s: %(message)s'
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)

# -------------------------------
# FEATURE EXTRACTION
# -------------------------------

def extract_basic_stats(data, prefix):
    data = np.asarray(data).flatten()
    if data.size == 0 or np.any(np.isnan(data)) or np.any(np.isinf(data)):
        return {f'{prefix}_mean': np.nan, f'{prefix}_std': np.nan}
    return {
        f'{prefix}_mean': np.mean(data),
        f'{prefix}_std': np.std(data)
    }

# -------------------------------
# MAIN PIPELINE
# -------------------------------

def process_subjects(test_mode=TEST_MODE):
    final_rows = []

    subjects = sorted([f for f in os.listdir(DATA_ROOT) if f.startswith('sub-')])
    if test_mode:
        subjects = subjects[:1]

    for subject in subjects:
        subject_path = os.path.join(DATA_ROOT, subject)
        sessions = sorted([f for f in os.listdir(subject_path) if f.startswith('ses-')])
        if test_mode:
            sessions = sessions[:1]

        for session in sessions:
            session_path = os.path.join(subject_path, session)

            # -------------------------------
            # PRELOAD ALL MODALITY DATA
            # -------------------------------
            modality_data = {}

            for eeg_folder in EEG_FOLDERS:
                modality_path = os.path.join(session_path, eeg_folder)
                if not os.path.exists(modality_path):
                    logging.info(f"Skipping {subject}/{session}/{eeg_folder} (no folder)")
                    continue

                edf_files = [f for f in os.listdir(modality_path) if f.endswith('.edf')]
                if not edf_files:
                    logging.info(f"Skipping {subject}/{session}/{eeg_folder} (no EDF files)")
                    continue

                if test_mode:
                    edf_files = edf_files[:1]

                edf_path = os.path.join(modality_path, edf_files[0])
                logging.info(f"Loading {subject}/{session}/{eeg_folder} → {edf_files[0]}")

                try:
                    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
                    modality_data[eeg_folder] = raw
                except Exception as e:
                    logging.error(f"Failed to read {edf_path}: {e}")
                    continue

            # -------------------------------
            # FIND COMMON DURATION
            # -------------------------------
            if not modality_data:
                logging.warning(f"No valid modalities for {subject}/{session} — skipping.")
                continue

            min_duration_sec = min(raw.n_times / raw.info['sfreq'] for raw in modality_data.values())
            logging.info(f"Common duration for {subject}/{session} → {min_duration_sec:.2f} sec")

            # -------------------------------
            # SLIDE WINDOWS
            # -------------------------------
            start_time = 0
            while start_time + WINDOW_SIZE <= min_duration_sec:
                window_end = start_time + WINDOW_SIZE
                logging.info(f"Extracting window {start_time}-{window_end} sec...")

                row = {
                    'subject': subject,
                    'session': session,
                    'window_start': start_time,
                    'label': 0  # placeholder — will be updated later
                }

                for modality_name, raw in modality_data.items():
                    try:
                        raw_window = raw.copy().crop(tmin=start_time, tmax=window_end)
                        for ch_name in raw_window.ch_names:
                            ch_lower = ch_name.lower()
                            data = raw_window.get_data(picks=[ch_name])[0]

                            if 'ecg' in ch_lower:
                                row.update(extract_basic_stats(data, 'ECG'))
                            elif 'emg' in ch_lower:
                                row.update(extract_basic_stats(data, 'EMG'))
                            elif 'acc' in ch_lower:
                                row.update(extract_basic_stats(data, f'ACC_{ch_name}'))
                            elif 'eda' in ch_lower:
                                row.update(extract_basic_stats(data, 'EDA'))
                            elif 'temp' in ch_lower:
                                row.update(extract_basic_stats(data, 'TEMP'))
                    except Exception as e:
                        logging.warning(f"Failed to extract from {modality_name} at window {start_time}-{window_end}: {e}")

                final_rows.append(row)
                start_time += WINDOW_STRIDE

    return final_rows

# -------------------------------
# SAVE FINAL DATASET
# -------------------------------

def save_final_dataset(final_rows, output_dir=OUTPUT_DIR, filename='final_dataset_auraalert_combined.csv'):
    final_df = pd.DataFrame(final_rows)
    output_path = os.path.join(output_dir, filename)
    final_df.to_csv(output_path, index=False)
    logging.info(f"✅ FINAL DATASET SAVED: {output_path}")
    logging.info(f"Dataset shape: {final_df.shape}")
    logging.info("🚀 DONE!")

# -------------------------------
# ENTRY POINT
# -------------------------------

if __name__ == "__main__":
    rows = process_subjects(test_mode=TEST_MODE)
    save_final_dataset(rows, OUTPUT_DIR, 'final_dataset_auraalert_combined.csv')
