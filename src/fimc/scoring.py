from typing import Dict, List, Sequence
import math, re

import numpy as np


def _tok(t: str) -> List[str]:
    return re.findall(r"[a-z0-9+#.]+", t.lower())


class LexicalBM25:
    name = "bm25"

    def __init__(self, corpus_texts: Sequence[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [_tok(t) for t in corpus_texts]
        self.N = len(self.docs)
        self.avgdl = sum(len(d) for d in self.docs) / max(1, self.N)
        df = {}
        for d in self.docs:
            for w in set(d):
                df[w] = df.get(w, 0) + 1
        self.idf = {w: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for w, n in df.items()}
        self.default_idf = math.log(1 + (self.N + 0.5) / 0.5)

    def _score_doc(self, doc_tokens: List[str], query_tokens: List[str]) -> float:
        dl = len(doc_tokens)
        tf = {}
        for w in doc_tokens:
            tf[w] = tf.get(w, 0) + 1
        norm = self.k1 * (1 - self.b + self.b * dl / max(1e-9, self.avgdl))
        s = 0.0
        for q in query_tokens:
            f = tf.get(q, 0)
            if f:
                s += self.idf.get(q, self.default_idf) * f * (self.k1 + 1) / (f + norm)
        return s

    def score_job(self, job_text: str) -> np.ndarray:
        q = _tok(job_text)
        return np.asarray([self._score_doc(d, q) for d in self.docs], dtype=float)

    def score_texts(self, texts: Sequence[str], job_text: str) -> np.ndarray:
        q = _tok(job_text)
        return np.asarray([self._score_doc(_tok(t), q) for t in texts], dtype=float)


class TfidfCosine:
    name = "tfidf"

    def __init__(self, corpus_texts: Sequence[str]):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(sublinear_tf=True, min_df=2, ngram_range=(1, 2))
        self.M = self.vec.fit_transform(corpus_texts)

    def score_job(self, job_text: str) -> np.ndarray:
        from sklearn.metrics.pairwise import cosine_similarity
        return cosine_similarity(self.vec.transform([job_text]), self.M).ravel()

    def score_texts(self, texts: Sequence[str], job_text: str) -> np.ndarray:
        from sklearn.metrics.pairwise import cosine_similarity
        return cosine_similarity(self.vec.transform([job_text]),
                                 self.vec.transform(list(texts))).ravel()


class DenseEncoder:
    name = "bge-m3"

    def __init__(self, model_id: str = "BAAI/bge-m3", device: str = "cuda:0",
                 batch_size: int = 16, max_len: int = 2048, dtype=None):
        import torch
        from transformers import AutoTokenizer, AutoModel
        self.torch = torch
        self.device = device
        self.max_len = max_len
        self.bs = batch_size
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(
            model_id, use_safetensors=True,
            dtype=dtype or torch.float16).to(device).eval()

    @property
    def peak_vram_gb(self) -> float:
        return self.torch.cuda.max_memory_allocated(self.device) / 1e9

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        torch = self.torch
        out = []
        with torch.inference_mode():
            for i in range(0, len(texts), self.bs):
                b = self.tok(list(texts[i:i + self.bs]), padding=True, truncation=True,
                             max_length=self.max_len, return_tensors="pt").to(self.device)
                h = self.model(**b).last_hidden_state[:, 0]
                out.append(torch.nn.functional.normalize(h, dim=-1).float().cpu().numpy())
        return np.concatenate(out, axis=0)


def minmax_to_100(x: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(x)), float(np.max(x))
    if hi - lo < 1e-12:
        return np.full_like(x, 50.0)
    return 100.0 * (x - lo) / (hi - lo)
