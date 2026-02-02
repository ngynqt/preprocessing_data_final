import pandas as pd
import numpy as np
import librosa
from tqdm import tqdm

def extract_escalation_features(df_path):
    df = pd.read_parquet(df_path)
    acoustic_features = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Acoustic Extraction"):
        y, sr = librosa.load(row['path'], sr=16000)

        # 1. RMS Energy (Độ to)
        rms = librosa.feature.rms(y=y)
        energy_mean = np.mean(rms)
        energy_std = np.std(rms)

        # 2. Pitch (F0 - Cao độ)
        pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
        pitch = pitches[pitches > 0]
        pitch_mean = np.mean(pitch) if len(pitch) > 0 else 0
        pitch_max = np.max(pitch) if len(pitch) > 0 else 0

        acoustic_features.append({
            'energy_mean': energy_mean,
            'energy_std': energy_std,
            'pitch_mean': pitch_mean,
            'pitch_max': pitch_max,
            'zcr': np.mean(librosa.feature.zero_crossing_rate(y))
        })

    df_acoustic = pd.DataFrame(acoustic_features)
    df_final = pd.concat([df, df_acoustic], axis=1)
    df_final.to_parquet("processed_data/step2_enriched.parquet")

# Chạy sau khi có step1_features.parquet
extract_escalation_features("processed_data/step1_features.parquet")