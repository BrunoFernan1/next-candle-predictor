"""Rede recorrente multi-saída (GRU/LSTM -> 1 logit por horizonte) e seu treino."""
import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from ncp.config import get_settings
from ncp.training.sequences import Standardizer, gather, valid_positions


@dataclass(frozen=True)
class DLConfig:
    arch: str            # "gru" | "lstm"
    length: int          # L candles na sequência
    hidden: int
    seed: int = 0

    @property
    def name(self) -> str:
        return f"{self.arch}_L{self.length}_h{self.hidden}"


def configured_grid(seed: int) -> list[DLConfig]:
    cfg = get_settings()["dl"]
    return [DLConfig(a, L, h, seed) for a in cfg["architectures"]
            for L in cfg["sequence_lengths"] for h in cfg["hidden_sizes"]]


class SeqNet(nn.Module):
    def __init__(self, arch: str, n_features: int, hidden: int, n_outputs: int):
        super().__init__()
        rnn = {"gru": nn.GRU, "lstm": nn.LSTM}[arch]
        self.rnn = rnn(n_features, hidden, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden, n_outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        return self.head(out[:, -1])


def masked_bce(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Entropia cruzada média só nos horizontes com target (sem fim de semana)."""
    loss = nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
    return (loss * mask).sum() / mask.sum().clamp(min=1)


class SequenceModel:
    """Treina em posições de uma matriz de features e prevê P(alta) por horizonte."""

    def __init__(self, config: DLConfig):
        self.config = config
        self.train_cfg = get_settings()["dl"]

    # ------------------------------------------------------------ treino
    def fit(self, X: np.ndarray, Y: np.ndarray, train_pos: np.ndarray, purge: int) -> "SequenceModel":
        """X: [N, F] features de todas as linhas; Y: [N, H] targets (NaN = sem target)."""
        c, t = self.config, self.train_cfg
        torch.manual_seed(c.seed)
        rng = np.random.default_rng(c.seed)

        train_pos = valid_positions(np.sort(train_pos), c.length)
        train_pos = train_pos[~np.isnan(Y[train_pos]).all(axis=1)]
        n_val = max(1, int(len(train_pos) * t["validation_fraction"]))
        val_pos = train_pos[-n_val:]
        fit_pos = train_pos[: max(0, len(train_pos) - n_val - purge)]   # purga antes da validação

        self.scaler = Standardizer().fit(X[fit_pos])
        Xt = torch.from_numpy(self.scaler.transform(X))
        Yt = torch.from_numpy(np.nan_to_num(Y).astype(np.float32))
        Mt = torch.from_numpy((~np.isnan(Y)).astype(np.float32))

        self.net = SeqNet(c.arch, X.shape[1], c.hidden, Y.shape[1])
        opt = torch.optim.Adam(self.net.parameters(), lr=t["learning_rate"])
        val_idx = torch.from_numpy(val_pos)
        best, best_state, waited = float("inf"), None, 0
        self.history_ = []
        for epoch in range(t["max_epochs"]):
            self.net.train()
            order = rng.permutation(fit_pos)
            for start in range(0, len(order), t["batch_size"]):
                batch = torch.from_numpy(order[start:start + t["batch_size"]])
                opt.zero_grad()
                loss = masked_bce(self.net(gather(Xt, batch, c.length)), Yt[batch], Mt[batch])
                loss.backward()
                opt.step()
            val_loss = self._loss(Xt, Yt, Mt, val_idx)
            self.history_.append(val_loss)
            if val_loss < best - 1e-6:
                best, best_state, waited = val_loss, copy.deepcopy(self.net.state_dict()), 0
            else:
                waited += 1
                if waited >= t["patience"]:
                    break
        self.net.load_state_dict(best_state)
        self.net.eval()
        self.best_val_loss_, self.epochs_ = best, len(self.history_)
        return self

    @torch.no_grad()
    def _loss(self, Xt, Yt, Mt, idx) -> float:
        self.net.eval()
        total, weight = 0.0, 0.0
        for start in range(0, len(idx), 4096):
            b = idx[start:start + 4096]
            m = Mt[b]
            total += float(masked_bce(self.net(gather(Xt, b, self.config.length)), Yt[b], m)) * float(m.sum())
            weight += float(m.sum())
        return total / max(weight, 1.0)

    # ------------------------------------------------------------ previsão
    @torch.no_grad()
    def predict_proba(self, X: np.ndarray, positions: np.ndarray) -> np.ndarray:
        """[len(positions), H] probabilidades; posições sem histórico suficiente não são aceitas."""
        positions = np.asarray(positions)
        if (positions < self.config.length - 1).any():
            raise ValueError(f"posições sem {self.config.length} candles de histórico")
        Xt = torch.from_numpy(self.scaler.transform(X))
        out = []
        for start in range(0, len(positions), 4096):
            b = torch.from_numpy(positions[start:start + 4096])
            out.append(torch.sigmoid(self.net(gather(Xt, b, self.config.length))).numpy())
        return np.concatenate(out) if out else np.empty((0, self.net.head.out_features))


def ensemble_proba(models: list[SequenceModel], X: np.ndarray, positions: np.ndarray) -> np.ndarray:
    return np.mean([m.predict_proba(X, positions) for m in models], axis=0)
