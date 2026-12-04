"""ECAC Section 16: adapter for the professor's base_app.

Copy this file to base_app/student_pipeline.py, replacing only that file.
It loads the frozen Section 14 pipeline; it NEVER retrains or overwrites it.
Run the professor's original app with:
    python -m streamlit run base_app/app.py
from the repository root.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import hashlib

import joblib
import numpy as np
import pandas as pd

QUADRANTS = ("Q1", "Q2", "Q3", "Q4")
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset" / "build" / "MERGE_ECAC"
METADATA_CSV = DATA / "merge_ecac" / "metadata.csv"
TEST_CSV = DATA / "merge_ecac" / "test_songs.csv"
FROZEN_MODEL = DATA / "features" / "sec14_final_pipeline.joblib"
CACHE_DIR = Path(__file__).resolve().parent / "cache"

AST_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
MINILM_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
RESNET_MODEL = "microsoft/resnet-18"


def _cached_file_vector(path, family, compute):
    """Cache embeddings by model family and input content (not user-supplied filename)."""
    path = Path(path)
    hash_ = hashlib.sha256()
    hash_.update(family.encode("utf-8"))
    hash_.update(b"\0")
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hash_.update(chunk)
    directory = CACHE_DIR / family
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / (hash_.hexdigest() + ".npy")
    if output.exists():
        return np.load(output)
    values = np.asarray(compute(path), dtype=np.float64).reshape(-1)
    if not np.isfinite(values).all():
        raise ValueError(f"Invalid {family} embedding")
    np.save(output, values)
    return values


@lru_cache(maxsize=1)
def _get_model():
    if not FROZEN_MODEL.is_file():
        raise FileNotFoundError(f"Modelo final não encontrado: {FROZEN_MODEL}")
    # Only load trusted models produced by this project: joblib is not safe for untrusted files.
    bundle = joblib.load(FROZEN_MODEL)
    pipeline = bundle["pipeline"]
    names = list(bundle["feature_names"])
    if len(names) != 1664 or len(set(names)) != len(names):
        raise ValueError("Esperadas 1664 características distintas na secção 14")
    return pipeline, names


@lru_cache(maxsize=1)
def _ast():
    from transformers import ASTFeatureExtractor, ASTModel
    pre = ASTFeatureExtractor.from_pretrained(AST_MODEL)
    model = ASTModel.from_pretrained(AST_MODEL)
    model.eval()
    return pre, model


@lru_cache(maxsize=1)
def _minilm():
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(MINILM_MODEL, device="cpu")
    model.eval()
    return model


@lru_cache(maxsize=1)
def _resnet():
    from transformers import AutoImageProcessor, ResNetModel
    pre = AutoImageProcessor.from_pretrained(RESNET_MODEL)
    model = ResNetModel.from_pretrained(RESNET_MODEL)
    model.eval()
    return pre, model


def _audio_vector(path):
    import librosa
    import torch
    y, _ = librosa.load(str(path), sr=16000, mono=True)
    if y.size == 0:
        raise ValueError("Áudio vazio")
    width = 5 * 16000
    if y.size < width:
        y = np.pad(y, (0, width - y.size))
    positions = [0, max(0, (len(y) - width) // 2), max(0, len(y) - width)]
    pre, model = _ast()
    vectors = []
    for pos in positions:
        inputs = pre(y[pos:pos + width], sampling_rate=16000, return_tensors="pt")
        with torch.inference_mode():
            outputs = model(**inputs)
        vectors.append(outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy())
    return np.mean(vectors, axis=0)


def _lyrics_vector(path):
    text = Path(path).read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        raise ValueError("Letra vazia")
    model = _minilm()
    tokenizer = model.tokenizer
    tokens = tokenizer.encode(text, add_special_tokens=False, verbose=False)
    limit = model.max_seq_length - 2
    if limit <= 0:
        raise ValueError("Comprimento de tokens inválido")
    chunks = [
        tokenizer.decode(tokens[i:i + limit], skip_special_tokens=True)
        for i in range(0, len(tokens), limit)
    ]
    vectors = model.encode(chunks, batch_size=4, convert_to_numpy=True, show_progress_bar=False)
    return np.mean(vectors, axis=0)


def _cover_vector(path):
    import torch
    from PIL import Image
    with Image.open(path) as src:
        photo = src.convert("RGB")
    pre, model = _resnet()
    inputs = pre(images=photo, return_tensors="pt")
    with torch.inference_mode():
        outputs = model(**inputs)
    return outputs.last_hidden_state.mean(dim=(2, 3)).squeeze().cpu().numpy()


def _features(path, prefix, count, extractor, cache_name):
    if path is None:
        vector = np.full(count, np.nan, dtype=np.float64)
    else:
        vector = _cached_file_vector(path, cache_name, extractor)
    if vector.shape != (count,):
        raise ValueError(f"Dimensão {prefix}: {vector.shape}, esperada {(count,)}")
    return {f"{prefix}_{i:03d}": float(value) for i, value in enumerate(vector)}


def metadata_features(metadata: dict | None) -> dict:
    # The final model was trained exclusively on AST, MiniLM and ResNet embeddings.
    # Artist, Title, Duration, Year and Quadrant must NOT enter the fitted classifier.
    return {}


def audio_features(audio_path=None) -> dict:
    return _features(audio_path, "ast", 768, _audio_vector, "ast_v1_3x5sec")


def lyric_features(lyrics_path=None) -> dict:
    return _features(lyrics_path, "minilm", 384, _lyrics_vector, "minilm_v1_tokens")


def cover_features(cover_path=None) -> dict:
    return _features(cover_path, "resnet", 512, _cover_vector, "resnet_v1")


def feature_row(metadata, audio_path=None, lyrics_path=None, cover_path=None) -> dict:
    row = metadata_features(metadata)
    row.update(audio_features(audio_path))
    row.update(lyric_features(lyrics_path))
    row.update(cover_features(cover_path))
    return row


def predict(metadata, audio_path=None, lyrics_path=None, cover_path=None, model_path=None) -> dict:
    """Official app contract: returns quadrant and all four probability keys."""
    if all(path is None for path in (audio_path, lyrics_path, cover_path)):
        raise ValueError("Forneça pelo menos áudio, letra ou capa para classificar")
    if model_path is not None and Path(model_path).resolve() != FROZEN_MODEL.resolve():
        raise ValueError("Este adaptador utiliza exclusivamente o pipeline final da secção 14")
    pipeline, names = _get_model()
    row = feature_row(metadata, audio_path, lyrics_path, cover_path)
    if set(names) != set(row):
        raise ValueError(f"Colunas divergentes: faltantes={len(set(names)-set(row))}; extras={len(set(row)-set(names))}")
    frame = pd.DataFrame([[row[name] for name in names]], columns=names)
    label = str(pipeline.predict(frame)[0])
    p = pipeline.predict_proba(frame)[0]
    probabilities = {q: 0.0 for q in QUADRANTS}
    for cls, score in zip(pipeline.classes_, p):
        probabilities[str(cls)] = float(score)
    return {"quadrant": label, "probabilities": probabilities}


def train(metadata_csv=None, test_csv=None, model_path=None) -> Path:
    """Guard against accidental replacement of the already-trained model."""
    raise RuntimeError(
        "O pipeline ECAC já foi treinado e congelado na secção 14. "
        "Use dataset/build/MERGE_ECAC/features/sec14_final_pipeline.joblib; "
        "não execute treino nesta aplicação."
    )


if __name__ == "__main__":
    model, feature_names = _get_model()
    print(f"Pipeline final encontrado: {FROZEN_MODEL}")
    print(f"Características: {len(feature_names)}; classes: {list(model.classes_)}")
    print("Abra a aplicação: python -m streamlit run base_app/app.py")
