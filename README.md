# Audio Escalation Detection Project

This project processes audio data to detect escalation patterns using deep learning and acoustic features.

## Project Structure

```
projectDS/
├── part1_extraction.py      # Extract audio segments and embeddings
├── part2.py                  # Extract acoustic features
├── part3.py                  # Create pseudo-labels for training
├── config.ipynb              # Configuration notebook
├── notebook/
│   └── preprocessing_audio.ipynb  # Data exploration and visualization
├── processed_data/           # Processed features (excluded from git)
└── raw_data/                 # Raw audio files (excluded from git)
```

## Setup

1. Create a virtual environment:
```bash
python -m venv audio_env
```

2. Activate the environment:
```bash
# Windows
audio_env\Scripts\activate
```

3. Install dependencies:
```bash
pip install torch librosa numpy pandas soundfile transformers tqdm scikit-learn fastparquet matplotlib
```

## Usage

### Step 1: Extract Audio Segments and Embeddings
```bash
python part1_extraction.py
```
This will:
- Load audio files from `raw_data/`
- Apply Voice Activity Detection (VAD) using Silero VAD
- Extract Wav2Vec2 embeddings
- Save segments to `processed_data/segments/`
- Create `step1_features.parquet`

### Step 2: Extract Acoustic Features
```bash
python part2.py
```
This extracts escalation-related features:
- RMS Energy (volume)
- Pitch (F0)
- Zero Crossing Rate
- Outputs: `step2_enriched.parquet`

### Step 3: Create Pseudo-Labels
```bash
python part3.py
```
- Uses K-Means clustering to create escalation scores (0-1)
- Outputs: `final_training_set.parquet`

## Models Used

- **Silero VAD**: Voice Activity Detection
- **Wav2Vec2**: Self-supervised speech representation
- **MiniBatchKMeans**: Clustering for pseudo-labeling

## Requirements

- Python 3.10+
- PyTorch
- Transformers
- Librosa
- Scikit-learn
- Pandas
- NumPy
