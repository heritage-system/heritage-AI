# app/model_text.py
import numpy as np
from sentence_transformers import SentenceTransformer

_model_text = SentenceTransformer("all-MiniLM-L6-v2")

def text_to_embedding(text: str) -> np.ndarray:
    emb = _model_text.encode(text, convert_to_numpy=True)
    emb = emb / np.linalg.norm(emb)
    return emb.astype("float32")
