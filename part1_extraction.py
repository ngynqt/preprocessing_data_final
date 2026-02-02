import torch
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from pathlib import Path
from tqdm import tqdm
from transformers import Wav2Vec2Model, Wav2Vec2Processor
import ssl
import certifi
import os

# Disable SSL verification for torch.hub
ssl._create_default_https_context = ssl._create_unverified_context

# Set offline mode if needed
os.environ['HF_HUB_OFFLINE'] = '0'
os.environ['TRANSFORMERS_OFFLINE'] = '0'

# Cấu hình
TARGET_SR = 16000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 64

class AudioHeavyProcessor:
    def __init__(self, base_dir='processed_data'):
        self.base_dir = Path(base_dir)
        self.wav_dir = self.base_dir / "segments"
        self.wav_dir.mkdir(parents=True, exist_ok=True)

        # 1. Silero VAD
        self.vad_model, utils = torch.hub.load(repo_or_dir="snakers4/silero-vad", model="silero_vad", trust_repo=True)
        self.get_speech_ts = utils[0]

        # 2. Wav2Vec2
        print("Loading Wav2Vec2 processor...")
        self.processor = Wav2Vec2Processor.from_pretrained(
            "facebook/wav2vec2-base",
            force_download=False
        )
        print("Loading Wav2Vec2 model...")
        self.ssl_model = Wav2Vec2Model.from_pretrained(
            "facebook/wav2vec2-base",
            force_download=False
        ).to(DEVICE).eval()
        print("Models loaded successfully!")

    @torch.inference_mode()
    def extract_emb(self, audios):
        inputs = self.processor(audios, sampling_rate=TARGET_SR, return_tensors="pt", padding=True)
        input_values = inputs.input_values.to(DEVICE)
        outputs = self.ssl_model(input_values)
        return torch.mean(outputs.last_hidden_state, dim=1).cpu().numpy()

    def run(self, video_paths):
        metadata = []
        audio_batch, info_batch = [], []

        for p in tqdm(video_paths, desc="GPU Processing"):
            try:
                # Load & Normalize
                y, _ = librosa.load(p, sr=TARGET_SR, mono=True)
                y_norm = librosa.util.normalize(y)

                # VAD
                speech_ts = self.get_speech_ts(torch.from_numpy(y_norm), self.vad_model, sampling_rate=TARGET_SR)
                v_id = Path(p).stem

                for i, ts in enumerate(speech_ts):
                    seg = y_norm[ts['start']:ts['end']]
                    if 1.5 <= len(seg)/TARGET_SR <= 4.0:
                        s_path = self.wav_dir / f"{v_id}_s{i}.wav"
                        sf.write(s_path, seg, TARGET_SR)

                        audio_batch.append(seg)
                        info_batch.append({'video_id': v_id, 'path': str(s_path)})

                        if len(audio_batch) >= BATCH_SIZE:
                            embs = self.extract_emb(audio_batch)
                            for info, emb in zip(info_batch, embs):
                                info['embedding'] = emb
                                metadata.append(info)
                            audio_batch, info_batch = [], []
            except Exception as e:
                print(f"Error processing {p}: {e}")
                continue
        
        # Process remaining batch
        if audio_batch:
            embs = self.extract_emb(audio_batch)
            for info, emb in zip(info_batch, embs):
                info['embedding'] = emb
                metadata.append(info)
        
        if metadata:
            pd.DataFrame(metadata).to_parquet(self.base_dir / "step1_features.parquet")
            print(f"Processed {len(metadata)} segments")
        else:
            print("No valid audio segments found")

if __name__ == "__main__":
    paths = list(Path("raw_data").glob("**/*.wav"))
    AudioHeavyProcessor().run(paths)