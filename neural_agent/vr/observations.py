import numpy as np
import torch

from ..proto.lab_pb2 import Observation


def collate(observations, device, *, relative_actors=None, history_capacity=None):
    """Collate exact-clock decision bytes. Only Q may supply relative actors."""
    cards, globals_, histories, masks = [], [], [], []
    for data in observations:
        row = Observation.FromString(data)
        actions = len(row.globals) - 26
        if (not row.exact_blind_clock or len(row.cards) != 7 or actions not in (6, 10)
                or (globals_ and len(globals_[0]) != len(row.globals))
                or not 0 < row.legal < 1 << actions or len(row.history) % 6):
            raise ValueError("invalid VR observation schema")
        if (min(row.cards[:2]) <= 0 or max(row.cards) > 52 or min(row.globals) < 0
                or not 0 <= row.globals[0] < 4 or row.globals[1] not in (2, 3)
                or row.globals[7] <= 0 or row.globals[15] <= 0):
            raise ValueError("invalid VR public or private fields")
        cards.append(list(row.cards))
        globals_.append(list(row.globals))
        masks.append(row.legal)
        histories.append(np.asarray(row.history, dtype=np.int64).reshape(-1, 6))
    n = len(cards)
    if not n:
        raise ValueError("empty VR observation batch")
    length = max(map(len, histories))
    if history_capacity is not None:
        if history_capacity < length:
            raise ValueError("VR observation exceeds the inference history bucket")
        length = history_capacity
    events = np.zeros((n, length, 6), dtype=np.int64)
    padding = np.ones((n, length), dtype=bool)
    for i, history in enumerate(histories):
        if len(history) and (history.min() < 0 or (history[:, :3] >= [3, 3, 4]).any()):
            raise ValueError("invalid VR action history")
        events[i, :len(history)] = history
        padding[i, :len(history)] = False
    legal = np.asarray(masks, dtype=np.uint16)[:, None] & (1 << np.arange(actions, dtype=np.uint16))
    arrays = [np.asarray(cards, dtype=np.int64), np.asarray(globals_, dtype=np.float32), events, padding, legal != 0]
    if relative_actors is not None:
        actors = np.asarray(relative_actors, dtype=np.int64)
        if actors.shape != (n,) or not ((actors >= 0) & (actors < 3)).all():
            raise ValueError("invalid VR critic actor")
        arrays.append(actors)
    return tuple(torch.from_numpy(a).to(device) for a in arrays)
