import pandas as pd
import json

# -------------------------------
# CONFIGURATION
# -------------------------------

DATASET_PATH = './output/final_dataset_auraalert_combined.csv'
EVENTS_PATH = './data/demo_events.json'  # 🚀 JSON version!
PRE_ICTAL_WINDOW = 3600  # seconds → 1 hour before seizure

# -------------------------------
# LOAD DATA
# -------------------------------

df = pd.read_csv(DATASET_PATH)

# Load events from JSON
with open(EVENTS_PATH, 'r') as f:
    events_data = json.load(f)

# -------------------------------
# BUILD SEIZURE EVENT LIST
# -------------------------------

seizure_events = []

for event in events_data:
    if event['eventType'].startswith('sz'):
        onset = float(event['onset'])
        duration = float(event['duration'])
        seizure_events.append( (onset, onset + duration) )

print(f"Found {len(seizure_events)} seizure events.")

# -------------------------------
# LABEL WINDOWS
# -------------------------------

def label_window(window_start, window_end, seizure_events):
    for seizure_start, seizure_end in seizure_events:
        if seizure_start - PRE_ICTAL_WINDOW <= window_end <= seizure_start:
            return 1  # pre-ictal
    return 0  # interictal

for idx, row in df.iterrows():
    window_start = row['window_start']
    window_end = window_start + 300  # WINDOW_SIZE = 300 sec
    df.at[idx, 'label'] = label_window(window_start, window_end, seizure_events)

# -------------------------------
# SAVE LABELED DATASET
# -------------------------------

output_path = './output/final_dataset_auraalert_labeled.csv'
df.to_csv(output_path, index=False)
print(f"✅ LABELED DATASET SAVED: {output_path}")
print(f"Shape: {df.shape}")
print("🚀 DONE!")
