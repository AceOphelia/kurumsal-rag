"""Metinleri vektöre çeviren katman."""

from threading import Lock
from typing import Protocol


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class FastEmbedEmbedder:
    """fastembed (ONNX, CPU) ile yerel embedding. Model ilk kullanımda indirilir ve yüklenir."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model = None
        self._lock = Lock()

    def _get_model(self):
        with self._lock:
            if self._model is None:
                from fastembed import TextEmbedding  # ağır import: yalnızca gerektiğinde

                self._model = TextEmbedding(model_name=self.model_name)
            return self._model

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return [vector.tolist() for vector in self._get_model().embed(texts)]
