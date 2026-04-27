import os
import io
import numpy as np
import librosa
from fastapi import FastAPI, File, UploadFile, HTTPException, Security
from fastapi.security.api_key import APIKeyHeader
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ── Load model once at startup ──────────────────────────────────────────────
import tensorflow as tf

MODEL_PATH = os.getenv("MODEL_PATH", "asthma_model_final.keras")

# compile=False skips restoring the custom focal_loss used during training.
# We only need the weights for inference — loss functions are irrelevant at prediction time.
model = tf.keras.models.load_model(MODEL_PATH, compile=False)

# ── API Key auth ─────────────────────────────────────────────────────────────
API_KEY = os.getenv("API_KEY", "changeme")          # Set this in Railway env vars
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

def verify_api_key(key: str = Security(api_key_header)):
    if key != API_KEY:
        raise HTTPException(status_code=403, detail="Invalid or missing API key")
    return key

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Asthma Detection API",
    description="Upload a WAV file and get an asthma/wheeze prediction.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Preprocessing (mirrors your training pipeline exactly) ───────────────────
SR = 22050
DURATION = 3.0
N_MELS = 224
TARGET_LEN = int(DURATION * SR)


def preprocess_audio(audio_bytes: bytes) -> np.ndarray:
    """Convert raw WAV bytes → (1, 224, 224, 3) float32 tensor."""
    y, _ = librosa.load(io.BytesIO(audio_bytes), sr=SR, duration=DURATION)

    if len(y) == 0:
        raise ValueError("Audio file is empty or unreadable.")

    y = librosa.util.normalize(y)

    # Pad / trim to exactly 3 seconds
    if len(y) > TARGET_LEN:
        y = y[:TARGET_LEN]
    else:
        y = np.pad(y, (0, TARGET_LEN - len(y)))

    # Mel spectrogram → dB
    ps = librosa.feature.melspectrogram(y=y, sr=SR, n_mels=N_MELS, fmin=50, fmax=4000)
    ps_db = librosa.power_to_db(ps, ref=np.max)

    # Resize width to 224
    if ps_db.shape[1] < N_MELS:
        ps_db = np.pad(ps_db, ((0, 0), (0, N_MELS - ps_db.shape[1])))
    else:
        ps_db = ps_db[:, :N_MELS]

    # Standardize
    ps_std = (ps_db - ps_db.mean()) / (ps_db.std() + 1e-6)

    # Expand to 3 channels (RGB)
    ps_rgb = np.repeat(ps_std[..., np.newaxis], 3, axis=-1).astype(np.float32)

    return np.expand_dims(ps_rgb, axis=0)   # (1, 224, 224, 3)


# ── Response schema ───────────────────────────────────────────────────────────
class PredictionResponse(BaseModel):
    prediction: str          # "Asthma/Wheeze" or "Normal"
    confidence: float        # 0.0 – 1.0
    raw_score: float         # raw sigmoid output


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {"status": "ok", "message": "Asthma Detection API is running."}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict", response_model=PredictionResponse)
async def predict(
    file: UploadFile = File(..., description="WAV audio file (≤ 10 MB)"),
    _: str = Security(verify_api_key),
):
    # Basic validation
    if not file.filename.lower().endswith(".wav"):
        raise HTTPException(status_code=400, detail="Only .wav files are accepted.")

    contents = await file.read()
    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File too large. Max 10 MB.")

    try:
        tensor = preprocess_audio(contents)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Audio processing failed: {e}")

    score = float(model.predict(tensor, verbose=0)[0][0])
    label = "Asthma/Wheeze" if score >= 0.5 else "Normal"
    confidence = score if score >= 0.5 else 1.0 - score

    return PredictionResponse(
        prediction=label,
        confidence=round(confidence, 4),
        raw_score=round(score, 4),
    )
