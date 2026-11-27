import math

import numpy as np
import torch
from torch import nn

from .proto.lab_pb2 import Observation


SCHEMA = "obs-v1:grid-v1"
EXACT_CLOCK_SCHEMA = "obs-v2:grid-v1"
VALUE_SCHEMA = "boundary-v1"
ACTIONS = 6
GLOBALS = 32
EVENT = 6


def batch_observations(records, device, exact_blind_clock=False):
    card_rows, global_rows, histories, legal_bits = [], [], [], []
    for data in records:
        row = Observation.FromString(data)
        if (
            len(row.cards) != 7
            or len(row.globals) != GLOBALS
            or len(row.history) % EVENT
            or not 0 < row.legal < 1 << ACTIONS
            or row.exact_blind_clock != exact_blind_clock
        ):
            raise ValueError("unsupported observation layout")
        card_rows.append(list(row.cards))
        global_rows.append(list(row.globals))
        histories.append(list(row.history))
        legal_bits.append(row.legal)
    n = len(histories)
    if not n:
        raise ValueError("empty observation batch")

    # Collate into contiguous buffers before creating tensors; avoid small
    # tensor allocations and slice assignments for every observation.
    cards = torch.from_numpy(np.asarray(card_rows, dtype=np.int64))
    g = torch.from_numpy(np.asarray(global_rows, dtype=np.float32))
    bits = np.asarray(legal_bits, dtype=np.uint8)[:, None]
    legal = torch.from_numpy((bits & (1 << np.arange(ACTIONS, dtype=np.uint8))) != 0)
    sizes = [len(hist) for hist in histories]
    length = max(sizes) // EVENT
    if length:
        flat = np.zeros((n, length * EVENT), dtype=np.int64)
        for i, (hist, size) in enumerate(zip(histories, sizes)):
            if size:
                flat[i, :size] = hist
        events = torch.from_numpy(flat.reshape(n, length, EVENT))
        padding = torch.from_numpy(np.arange(length) >= np.asarray(sizes)[:, None] // EVENT)
    else:
        events = torch.zeros((n, 0, EVENT), dtype=torch.long)
        padding = torch.ones((n, 0), dtype=torch.bool)
    return tuple(x.to(device) for x in (cards, g, events, padding, legal))


def batch_boundaries(records, device):
    rows = []
    for raw in records:
        row = Observation.FromString(raw)
        if (
            len(row.cards) != 7
            or any(row.cards)
            or row.legal
            or row.history
            or row.exact_blind_clock
            or len(row.globals) != GLOBALS
            or row.globals[0] != 0
            or row.globals[5] != 0
        ):
            raise ValueError("Value requires a public fresh-hand boundary")
        active = sum(row.globals[i] > 0 for i in (19, 23, 27))
        if active not in (2, 3) or active != row.globals[1]:
            raise ValueError("invalid active seats at Value boundary")
        rows.append(list(row.globals))
    return torch.tensor(rows, dtype=torch.float32, device=device)


def boundary_mask(globals_):
    return globals_[:, [19, 23, 27]] > 0


class ValueNetwork(nn.Module):
    """One probability distribution over the remaining tournament winners."""

    def __init__(self, width=128, blocks=3):
        super().__init__()
        self.features = nn.Linear(GLOBALS + 6, width)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
            for _ in range(blocks)
        )
        self.output = nn.Linear(width, 3)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, g):
        chips = g[:, [16, 20, 24]] + g[:, [17, 21, 25]]
        share = chips / g[:, 15:16].clamp_min(1)
        relative = torch.log1p(chips / g[:, 7:8].clamp_min(1))
        x = self.features(torch.cat((torch.log1p(g) / 5, share, relative), dim=1))
        for block in self.blocks:
            x = x + block(x)
        # Start at the chip share baseline and learn a residual in log space.
        return share.clamp_min(1e-12).log() + self.output(x)


class PokerNetwork(nn.Module):
    def __init__(self, width=128, blocks=3):
        super().__init__()
        if width < 32 or width % 32 or blocks < 1:
            raise ValueError("width must be divisible by 32 and blocks positive")
        self.width = width
        self.cls = nn.Parameter(torch.empty(1, 1, width))
        nn.init.normal_(self.cls, std=0.02)
        self.card = nn.Embedding(53, width, padding_idx=0)
        self.rank = nn.Embedding(14, width, padding_idx=0)
        self.suit = nn.Embedding(5, width, padding_idx=0)
        self.card_group = nn.Embedding(4, width)
        self.register_buffer(
            "groups", torch.tensor([0, 0, 1, 1, 1, 2, 3]), persistent=False
        )
        self.actor = nn.Embedding(3, width)
        self.action = nn.Embedding(3, width)
        self.street = nn.Embedding(4, width)
        self.event_amount = nn.Sequential(nn.Linear(3, width), nn.GELU(), nn.Linear(width, width))
        self.global_token = nn.Sequential(
            nn.Linear(GLOBALS + ACTIONS + 10, width), nn.GELU(), nn.Linear(width, width)
        )
        layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=width // 32,
            dim_feedforward=4 * width,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, blocks, norm=nn.LayerNorm(width), enable_nested_tensor=False
        )
        self.head = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, ACTIONS))
        # TransformerEncoder initially clones its layers, so initialize
        # their weight matrices independently.
        for block in self.encoder.layers:
            for parameter in block.parameters():
                if parameter.dim() > 1:
                    nn.init.xavier_uniform_(parameter)

    def history_positions(self, length, device):
        pos = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(-1)
        freqs = torch.exp(
            torch.arange(0, self.width, 2, device=device) * (-math.log(10000) / self.width)
        )
        return torch.stack((torch.sin(pos * freqs), torch.cos(pos * freqs)), dim=-1).flatten(1)

    def use_training_encoder_path(self):
        # The fused eval encoder can change the sign of a small regret on
        # CUDA. Only this model takes the same unfused path as the fit;
        # inference_mode still prevents gradients. Do not enable dropout.
        for layer in self.encoder.layers:
            if layer.self_attn.dropout or any(d.p for d in (layer.dropout, layer.dropout1, layer.dropout2)):
                raise ValueError("training encoder path requires zero dropout")
        self.encoder.train()

    def forward(self, cards, g, events, padding, legal):
        missing = cards == 0
        rank = ((cards - 1) % 13 + 1).masked_fill(missing, 0)
        suit = ((cards - 1) // 13 + 1).masked_fill(missing, 0)
        card = self.card(cards) + self.rank(rank) + self.suit(suit) + self.card_group(self.groups)

        bb = g[:, 7:8].clamp_min(1)
        relative = torch.log1p(g[:, [8, 9, 10, 11, 16, 20, 24, 17, 21, 25]] / bb)
        globals_token = self.global_token(torch.cat((torch.log1p(g) / 5, legal, relative), dim=1))
        history = (
            self.actor(events[:, :, 0])
            + self.action(events[:, :, 1])
            + self.street(events[:, :, 2])
            + self.event_amount(torch.log1p(events[:, :, 3:].float() / bb[:, None, :]))
            + self.history_positions(events.shape[1], events.device)
        )
        tokens = torch.cat((self.cls.expand(cards.shape[0], 1, -1), globals_token[:, None], card, history), dim=1)
        core_padding = torch.zeros((cards.shape[0], 2), device=cards.device, dtype=torch.bool)
        mask = torch.cat((core_padding, missing, padding), dim=1)
        return self.head(self.encoder(tokens, src_key_padding_mask=mask)[:, 0])
