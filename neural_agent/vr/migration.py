"""Deterministic CPU migration, before collection; never rewrites the parent."""
from types import SimpleNamespace
import torch

from .fit import _read_head, save_head, validate_adamw


def migrate_actor(source, output, role, iteration, old, new, steps, lr, adam):
    if role not in ("R", "r") or old.hand_features or not new.hand_features or steps < 1:
        raise ValueError("invalid actor migration boundary")
    state = _read_head(source, role, iteration, old)
    before, _ = old.build(role, "cpu")
    before.load_state_dict(state["model"])
    after, count = new.build(role, "cpu")
    weights = after.state_dict()
    extra = {"feature_projection.weight"}
    if set(weights) != set(state["model"]) | extra or torch.count_nonzero(weights["feature_projection.weight"]):
        raise ValueError("invalid migration tensor inventory")
    for k, v in state["model"].items():
        if weights[k].shape != v.shape or weights[k].dtype != v.dtype:
            raise ValueError("incompatible source tensor")
        weights[k] = v
    after.load_state_dict(weights)
    spec = SimpleNamespace(architecture=new, role=role, iteration=iteration, learning_rate=lr, adamw=adam)
    def optimizer(model):
        return torch.optim.AdamW(model.parameters(), lr=lr, **adam.args(), foreach=False, fused=False)
    src, dst = optimizer(before), optimizer(after)
    src.load_state_dict(state["adamw"])
    validate_adamw(src, spec, steps)
    named = dict(before.named_parameters())
    for name, p in after.named_parameters():
        if name in named:
            dst.state[p] = src.state[named[name]]
        elif name in extra:
            dst.state[p] = dict(step=next(iter(src.state.values()))["step"].clone(),
                                exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p))
        else:
            raise ValueError("unexpected optimizer parameter")
    validate_adamw(dst, spec, steps)
    save_head(output, after, spec, dst)
    return count


def _dup_rows(t):
    return torch.cat((t,t),dim=0)


def _dup_cols_half(t):
    return torch.cat((t*.5,t*.5),dim=1)


def _dup_vec(t):
    return torch.cat((t,t),dim=0)


def _expand_width(name, t, old_width, new_width, heads):
    """Net2Wider map: duplicate channels/heads; split incoming weights by 1/2."""
    if "self_attn.in_proj_bias" in name:
        parts=[]
        for i in range(3):
            seg=t[i*old_width:(i+1)*old_width].reshape(heads,32)
            parts.append(torch.stack((seg,seg),dim=1).reshape(-1))
        return torch.cat(parts,dim=0)
    if "self_attn.in_proj_weight" in name:
        parts=[]
        for i in range(3):
            seg=t[i*old_width:(i+1)*old_width].reshape(heads,32,old_width)
            seg=torch.stack((seg,seg),dim=1).reshape(2*heads*32,old_width)
            parts.append(_dup_cols_half(seg))
        return torch.cat(parts,dim=0)
    if "self_attn.out_proj.weight" in name:
        # Attention heads are duplicated adjacently; columns must follow that order.
        rows=_dup_rows(t)
        cols=rows.reshape(rows.shape[0],heads,32)
        cols=torch.stack((cols,cols),dim=2).reshape(rows.shape[0],2*heads*32)
        return cols*.5
    if "self_attn.out_proj.bias" in name:
        return _dup_vec(t)
    if name.endswith("linear1.weight"):
        return _dup_cols_half(t)
    if name.endswith("linear1.bias"):
        return t.clone()
    if name.endswith("linear2.weight"):
        return _dup_rows(t)
    if name.endswith("linear2.bias"):
        return _dup_vec(t)
    if name.endswith("encoder.norm.weight") or name.endswith("encoder.norm.bias"):
        return _dup_vec(t)
    if name.endswith("norm1.weight") or name.endswith("norm1.bias"):
        return _dup_vec(t)
    if name.endswith("norm2.weight") or name.endswith("norm2.bias"):
        return _dup_vec(t)
    if name.endswith("head.0.weight"):
        return _dup_cols_half(_dup_rows(t))
    if name.endswith("head.0.bias"):
        return _dup_vec(t)
    if name.endswith("head.2.weight"):
        return _dup_cols_half(t)
    if name.endswith("head.2.bias"):
        return t.clone()
    if name.endswith("feature_projection.weight"):
        return _dup_rows(t)
    if name.endswith("roster_projection.weight"):
        blocks=[]
        for i in range(3):
            w=t[:,i*old_width:(i+1)*old_width]
            blocks.append(_dup_cols_half(w))
        return _dup_rows(torch.cat(blocks,dim=1))
    if name.endswith("roster_projection.bias"):
        return _dup_vec(t)
    if name.endswith("identities.weight"):
        return torch.cat((t,t),dim=1)
    if name.endswith("event_amount.0.weight") or name.endswith("table.0.weight") or name.endswith("action.0.weight"):
        return _dup_rows(t)
    if name.endswith("event_amount.0.bias") or name.endswith("table.0.bias") or name.endswith("action.0.bias"):
        return _dup_vec(t)
    if name.endswith("event_amount.2.weight") or name.endswith("table.2.weight") or name.endswith("action.2.weight"):
        return _dup_cols_half(_dup_rows(t))
    if name.endswith("event_amount.2.bias") or name.endswith("table.2.bias") or name.endswith("action.2.bias"):
        return _dup_vec(t)
    if t.ndim==2 and t.shape[1]==old_width:
        return torch.cat((t,t),dim=1)
    raise ValueError(f"unsupported width migration tensor {name}")


def migrate_width(source, output, role, iteration, old, new, steps, lr, adam):
    """Exact 2x Net2Wider migration for R, r and Q, including AdamW moments."""
    if (role not in ("R","r","Q") or new.width != 2*old.width or old.width < 32
            or old.blocks != new.blocks or old.ffn != new.ffn or old.lineup != new.lineup
            or old.hand_features != new.hand_features or steps < 1):
        raise ValueError("invalid width migration boundary")
    state = _read_head(source, role, iteration, old)
    before, _ = old.build(role, "cpu")
    before.load_state_dict(state["model"])
    after, count = new.build(role, "cpu")
    weights = after.state_dict()
    if set(weights) != set(state["model"]):
        raise ValueError("invalid width migration tensor inventory")
    heads=old.width//32
    expanded={name:_expand_width(name,t,old.width,new.width,heads) for name,t in state["model"].items()}
    after.load_state_dict(expanded)
    after.encoder.frequencies.copy_(torch.cat((before.encoder.frequencies,before.encoder.frequencies)))
    spec=SimpleNamespace(architecture=new,role=role,iteration=iteration,learning_rate=lr,adamw=adam)
    def optimizer(model):
        return torch.optim.AdamW(model.parameters(),lr=lr,**adam.args(),foreach=False,fused=False)
    src,dst=optimizer(before),optimizer(after)
    src.load_state_dict(state["adamw"])
    validate_adamw(src,spec,steps)
    named=dict(before.named_parameters())
    for name,p in after.named_parameters():
        prior=src.state[named[name]]
        dst.state[p]=dict(step=prior["step"].clone(),
                          exp_avg=_expand_width(name,prior["exp_avg"],old.width,new.width,heads),
                          exp_avg_sq=_expand_width(name,prior["exp_avg_sq"],old.width,new.width,heads))
    validate_adamw(dst,spec,steps)
    # Algebra check on a real-shaped batch; production data is checked by the worker.
    torch.manual_seed(7)
    cards=torch.randint(1,53,(4,7)); g=torch.zeros(4,32); g[:,7]=20; g[:,15]=1500
    events=torch.zeros(4,1,6,dtype=torch.long); padding=torch.zeros(4,1,dtype=torch.bool)
    legal=torch.tensor([[1,1,1,0,0,1]]*4,dtype=torch.bool)
    with torch.no_grad():
        if role=="Q":
            a=torch.zeros(4,dtype=torch.long); lineup=torch.zeros(4,dtype=torch.long)
            y0,y1=before(cards,g,events,padding,legal,a,lineup),after(cards,g,events,padding,legal,a,lineup)
        else:
            y0,y1=before(cards,g,events,padding,legal),after(cards,g,events,padding,legal)
    torch.testing.assert_close(y1,y0,rtol=1e-5,atol=1e-5)
    save_head(output,after,spec,dst)
    return count
