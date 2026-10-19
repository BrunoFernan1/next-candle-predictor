"""Sequências para a rede: a linha t vira a janela das features de t-L+1 até t.

As sequências são montadas sob demanda (por lote) a partir da matriz de features inteira,
sem materializar [n, L, F] na memória. Só usam o passado de t, então não vazam o futuro.
"""
import numpy as np
import torch


class Standardizer:
    """z-score com média/desvio ajustados SÓ nas linhas de treino do fold."""

    def fit(self, X: np.ndarray) -> "Standardizer":
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        self.std_ = np.where(std > 0, std, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mean_) / self.std_).astype(np.float32)


def valid_positions(positions: np.ndarray, length: int) -> np.ndarray:
    """Posições com histórico suficiente para uma janela completa."""
    positions = np.asarray(positions)
    return positions[positions >= length - 1]


def gather(X: torch.Tensor, positions: torch.Tensor, length: int) -> torch.Tensor:
    """[lote, L, F]: para cada posição p, as linhas p-L+1 .. p (em ordem temporal)."""
    offsets = torch.arange(-length + 1, 1)
    return X[positions.unsqueeze(1) + offsets]
