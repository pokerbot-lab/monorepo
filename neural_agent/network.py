import math

import numpy as np
import torch
from torch import nn

from .proto.lab_pb2 import Observation


SCHEMA = "obs-v1:grid-v1"
EXACT_CLOCK_SCHEMA = "obs-v2:grid-v1"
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


class PokerNetwork(nn.Module):
    def __init__(self, width=128, blocks=3, ffn=None):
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
            dim_feedforward=ffn or 4 * width,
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

    def history_positions(self, length: int, device: torch.device):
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

    def encode(self, cards, g, events, padding, legal, nominal):
        missing = cards == 0
        rank = ((cards - 1) % 13 + 1).masked_fill(missing, 0)
        suit = ((cards - 1) // 13 + 1).masked_fill(missing, 0)
        card = self.card(cards) + self.rank(rank) + self.suit(suit) + self.card_group(self.groups)

        bb = g[:, 7:8].clamp_min(1)
        relative = torch.log1p(g[:, [8, 9, 10, 11, 16, 20, 24, 17, 21, 25]] / bb)
        globals_token = self.global_token(torch.cat((torch.log1p(nominal) / 5, legal, relative), dim=1))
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
        return self.encoder(tokens, src_key_padding_mask=mask), mask

    def forward(self, cards, g, events, padding, legal):
        encoded, _ = self.encode(cards, g, events, padding, legal, g)
        return self.head(encoded[:, 0])


STRUCTURED = "advantage-structured-v1"
STRUCTURED_WIDTH = 256
STRUCTURED_BLOCKS = 6
STRUCTURED_FFN = 1536


class StructuredAdvantage(PokerNetwork):
    """Legacy backbone plus a zero-start structured correction."""

    def __init__(self, width, blocks, ffn, rules):
        super().__init__(width, blocks, ffn)
        chips = [6, 7, 8, 9, 10, 11, 15, 16, 17, 18, 20, 21, 22, 24, 25, 26, 28, 29, 30, 31]
        chip_fields = torch.zeros(32, dtype=torch.bool)
        chip_fields[chips] = True
        self.register_buffer("chip_fields", chip_fields, persistent=False)
        # Store ratios to the current BB: a rescaling of the physical chip
        # denomination must not change the next-blind features.
        levels = torch.tensor(rules["levels"], dtype=torch.float32)
        following = torch.cat((levels[1:], levels[-1:]))
        self.register_buffer("clock_ratios", following / levels[:, 1:2], persistent=False)
        self.clock_in_hands = bool(rules.get("level_hands", 0))
        self.players_token = nn.Sequential(nn.Linear(13, 128), nn.GELU(), nn.Linear(128, width))
        self.clock_token = nn.Sequential(nn.Linear(9, 128), nn.GELU(), nn.Linear(128, width))
        self.read_history = nn.MultiheadAttention(width, width // 32, batch_first=True)
        self.action_slot = nn.Embedding(6, width)
        self.action_amount = nn.Sequential(nn.Linear(7, 128), nn.GELU(), nn.Linear(128, width))
        self.read_table = nn.MultiheadAttention(width, width // 32, batch_first=True)
        self.correction = nn.Sequential(nn.Linear(width, 128), nn.GELU(), nn.Linear(128, 1))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def forward(self, cards, g, events, padding, legal):
        total = g[:, 15:16].clamp_min(1)
        bb = g[:, 7:8].clamp_min(1)
        canonical = torch.where(self.chip_fields, g * (1500 / total), g)
        encoded, mask = self.encode(cards, g, events, padding, legal, canonical)
        cls = encoded[:, 0, :]
        base = self.head(cls)

        # Relative seats are the same indices as the history actor embedding.
        seat = torch.arange(3, device=g.device)
        public_players = g[:, 16:28].reshape(-1, 3, 4)
        amounts, status = public_players[:, :, :3], public_players[:, :, 3].long()
        roles = g[:, None, 12:15].eq(seat[None, :, None])
        players = self.players_token(torch.cat((
            torch.log1p(amounts / bb[:, :, None]),
            amounts / total[:, :, None],
            roles,
            torch.nn.functional.one_hot(status, 4),
        ), dim=2)) + self.actor(seat)
        players = players + self.read_history(players, encoded, encoded, key_padding_mask=mask, need_weights=False)[0]

        level = g[:, 3].long()
        last = level >= self.clock_ratios.shape[0]-1
        # Canonical BB in legacy units, plus relative next-blind sizes.
        following = self.clock_ratios[level.clamp(0, self.clock_ratios.shape[0]-1)]
        remaining = g[:, 4] if self.clock_in_hands else g[:, 4]-g[:, 5]
        remaining = remaining.masked_fill(last, 0)
        clock = self.clock_token(torch.cat((
            torch.log1p(g[:, 2:4]) / 5,
            torch.log1p(torch.cat((canonical[:, 6:8], following * canonical[:, 7:8]), 1)) / 5,
            (remaining.sign() * torch.log1p(remaining.abs()) / 5)[:, None],
            last[:, None],
            torch.full_like(g[:, 4:5], float(self.clock_in_hands)),
        ), dim=1))
        table = torch.cat((players, clock[:, None, :]), dim=1)
        table_mask = torch.cat((status.eq(0), torch.zeros_like(last[:, None])), dim=1)

        # The four raise-to amounts were calculated by the simulator. A
        # wager's incremental cost is not its raise-to amount.
        zero, call = torch.zeros_like(bb), g[:, 9:10]
        raise_to = g[:, 28:32]
        street_paid, stack = g[:, 18:19], g[:, 16:17]
        added = torch.cat((zero, call, (raise_to-street_paid).clamp_min(0)), 1)
        added = added.masked_fill(~legal, 0)
        to = torch.cat((zero, zero, raise_to), 1).masked_fill(~legal, 0)
        pot = g[:, 8:9]
        action_features = torch.stack((
            torch.log1p(added / bb), torch.log1p(to / bb),
            added / (pot + added).clamp_min(1), torch.log1p(added / pot.clamp_min(1)),
            torch.log1p((stack-added).clamp_min(0) / bb), added.gt(0) & added.eq(stack),
            legal,
        ), 2)
        query = cls[:, None, :] + self.action_slot(torch.arange(6, device=g.device)) + self.action_amount(action_features)
        context = self.read_table(query, table, table, key_padding_mask=table_mask, need_weights=False)[0]
        delta = self.correction(query + context).squeeze(2).masked_fill(~legal, 0)
        return base + delta


def enlarge_advantage(teacher, rules):
    """Copy the old function into the wider/deeper backbone, not its optimizer."""
    if teacher.width != STRUCTURED_WIDTH or len(teacher.encoder.layers) != STRUCTURED_BLOCKS-1:
        raise ValueError("structured transfer requires the five-block width-256 teacher")
    student = StructuredAdvantage(STRUCTURED_WIDTH, STRUCTURED_BLOCKS, STRUCTURED_FFN, rules)
    old = teacher.state_dict()
    with torch.no_grad():
        for name, dest in student.state_dict().items():
            if name not in old:
                continue
            src = old[name]
            if dest.shape == src.shape:
                dest.copy_(src)
            elif name.endswith(("linear1.weight", "linear1.bias")) and dest.shape[1:] == src.shape[1:]:
                dest[:src.shape[0]].copy_(src)
            elif name.endswith("linear2.weight") and dest.shape[0] == src.shape[0]:
                dest.zero_()
                dest[:, :src.shape[1]].copy_(src)
            else:
                raise ValueError(f"unsupported shape transfer: {name}")
        tail = student.encoder.layers[-1]
        for linear in (tail.self_attn.out_proj, tail.linear2):
            linear.weight.zero_()
            linear.bias.zero_()
    return student
