"""Pilot-only actor: a fixed HU vs random equity lookup, projected onto the table token."""
import numpy as np
import torch
from torch import nn

from .open_shove_eval import classes, equity


def random_hand_table(seed):
    eq, prior = equity(seed)
    _, _, lut, freq = classes()
    values = (eq*prior).sum(1)
    if not ((values>0).all() and (values<1).all() and abs(freq@values-.5)<1e-8):
        raise ValueError("invalid random-hand equity table")
    # Card IDs in a decision are 1..52; reserve row/column 0 for padding.
    tab = np.zeros((53,53),dtype=np.float32)
    tab[1:,1:] = values[lut]
    np.fill_diagonal(tab,0)
    return torch.from_numpy(tab)


class EquityActor(nn.Module):
    def __init__(self, base, table):
        super().__init__()
        self.base = base
        self.register_buffer("equities",table)
        self.projection = nn.Linear(1,base.encoder.width,bias=False)
        nn.init.zeros_(self.projection.weight)

    def forward(self,cards:torch.Tensor,g:torch.Tensor,events:torch.Tensor,
                padding:torch.Tensor,legal:torch.Tensor)->torch.Tensor:
        eq = self.equities[cards[:,0],cards[:,1]].unsqueeze(1)*(g[:,:1]==0)
        ctx = self.base.feature_projection(self.base.features(cards).float()) + self.projection(eq)
        actor = torch.zeros(g.size(0),dtype=torch.long,device=g.device)
        x = self.base.encoder(cards,g,events,padding,legal,actor,ctx)
        return self.base.head(x).squeeze(-1).float().masked_fill(~legal,0)
