"""Low-overhead, durable, *measured* training telemetry for the ONE Brain3 F.

Never a trainable model, never a second cognitive subsystem. Gradients are
observed BEFORE the optimizer update and (optionally) clipped in-place.
All groups, indices and timestamps are provenance, not estimates.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time

import torch

try:
    import psutil
except ImportError:
    psutil=None


class TrainingTelemetry:
    def __init__(self,path,*,run,checkpoint,corpus_id,train_path,val_path,
                 initial_step,model_dim,seed):
        self.path=Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.fp=self.path.open("a",encoding="utf-8",buffering=1)
        self.run=run
        self.pid=os.getpid()
        self.proc=psutil.Process(self.pid) if psutil else None
        self.log("start",checkpoint=str(Path(checkpoint).resolve()),
                 corpus_id=corpus_id,train_data=str(Path(train_path).resolve()),
                 val_data=str(Path(val_path).resolve()) if val_path else None,
                 initial_step=int(initial_step),dim=int(model_dim),seed=int(seed),
                 pid=self.pid)

    def log(self,event,**values):
        data={"schema":"brain3-training-telemetry/v1",
              "run":self.run,"event":event,"unix":time.time(),**values}
        payload=json.dumps(data,ensure_ascii=False,allow_nan=False,
                           separators=(",",":"))
        self.fp.write(payload+"\n")
        self.fp.flush()
        return data

    def rss_mib(self):
        return (round(self.proc.memory_info().rss/(2**20),1)
                if self.proc else None)

    def close(self):
        if not self.fp.closed:
            self.fp.flush()
            os.fsync(self.fp.fileno())
            self.fp.close()


def bounded_squared_sum(tensor, *, chunk_elements=16 * 1024 * 1024):
    """Reduce every coordinate without a full vocabulary-matrix duplicate."""
    if chunk_elements < 1:
        raise ValueError("invalid squared-sum chunk size")
    if tensor.numel() <= chunk_elements:
        return tensor.square().sum()
    if not tensor.is_contiguous():
        raise ValueError("large squared-sum input must be contiguous")
    flat = tensor.view(-1)
    total = None
    for start in range(0, flat.numel(), chunk_elements):
        value = flat[start:start + chunk_elements].square().sum()
        total = value if total is None else total + value
    return total


@torch.no_grad()
def optimizer_state_measurement(model,optimizer,*,base_dim):
    """Scalars only at checkpoint cadence, covers weight + historical Adam state."""
    pnames=dict(model.named_parameters())
    section={}
    total_m1=None
    total_m2=None
    for n,p in pnames.items():
        if n.startswith("encoder."):kind="encoder"
        elif n.startswith(("pre1.","pre2.")):kind="pre"
        elif n.startswith("context_memory."):kind="memory"
        elif n.startswith("liquid."):kind="liquid"
        elif n.startswith("query."):kind="query"
        elif n.startswith("lm_head."):kind="lm_head"
        elif n.startswith("cognitive_expansion."):kind="cognitive_expansion"
        else:kind="misc"
        sq=bounded_squared_sum(p.detach())
        section[kind]=sq if kind not in section else section[kind]+sq
        saved=optimizer.state.get(p)
        if saved:
            if "exp_avg" in saved:
                v=bounded_squared_sum(saved["exp_avg"].detach())
                total_m1=v if total_m1 is None else total_m1+v.to(total_m1.device)
            if "exp_avg_sq" in saved:
                v=bounded_squared_sum(saved["exp_avg_sq"].detach())
                total_m2=v if total_m2 is None else total_m2+v.to(total_m2.device)
    core=model
    m=pnames["lm_head.weight"].detach()
    e=pnames["encoder.embedding.weight"].detach()
    head_new=(float(m[:,base_dim:].square().sum().sqrt().cpu())
              if 0<base_dim<m.shape[1] else None)
    emb_new=(float(e[:,base_dim:].square().sum().sqrt().cpu())
             if 0<base_dim<e.shape[1] else None)
    return {
        "parameter_norm_groups":{
            n:float(torch.sqrt(v).cpu()) for n,v in section.items()},
        "new_lm_head_weights_l2":head_new,
        "new_embedding_weights_l2":emb_new,
        "adam_first_moment_norm":(float(torch.sqrt(total_m1).cpu())
                                  if total_m1 is not None else None),
        "adam_second_moment_norm":(float(torch.sqrt(total_m2).cpu())
                                   if total_m2 is not None else None),
        "optimizer_betas":list(optimizer.param_groups[0]["betas"]),
        "optimizer_eps":float(optimizer.param_groups[0]["eps"]),
        "optimizer_weight_decay":float(optimizer.param_groups[0]["weight_decay"]),
    }


def gradient_measurement(
    model, *, clip_rms=0.0, emergency_clip_norm=0.0, measured_loss=None,
):
    """Record all extant gradients and apply width-invariant RMS clipping.

    Never make a large duplicate of the 76M-parameter gradient matrix. Group
    diagnostics are an exact reduction over all gradient elements. Individual
    >76M coordinate histories are deliberately NOT written each step; that
    would exceed the training workload and flood the filesystem.

    A fixed raw L2 threshold silently becomes stricter as structural growth
    adds parameters.  RMS = ||g||_2 / sqrt(N) removes that parameter-count
    dependence. ``emergency_clip_norm`` remains only a catastrophic backstop.
    """
    if clip_rms<0 or not math.isfinite(clip_rms):
        raise ValueError("clip_rms must be nonnegative and finite")
    if emergency_clip_norm<0 or not math.isfinite(emergency_clip_norm):
        raise ValueError("emergency_clip_norm must be nonnegative and finite")
    groups={}
    all_squared=None
    grad_count=0
    tensors=0
    for name,p in model.named_parameters():
        if p.grad is None:
            continue
        g=p.grad.detach()
        sq=bounded_squared_sum(g)
        all_squared=sq if all_squared is None else all_squared+sq
        if name.startswith("encoder."):
            kind="encoder"
        elif name.startswith(("pre1.","pre2.")):
            kind="pre"
        elif name.startswith("context_memory."):
            kind="memory"
        elif name.startswith("liquid."):
            kind="liquid"
        elif name.startswith("query."):
            kind="query"
        elif name.startswith("lm_head."):
            kind="lm_head"
        elif name.startswith("cognitive_expansion."):
            kind="cognitive_expansion"
        else:
            kind="misc"
        groups[kind]=sq if kind not in groups else groups[kind]+sq
        grad_count+=g.numel()
        tensors+=1
    if all_squared is None:
        raise RuntimeError("no parameter gradient in measured optimizer update")
    group_names=tuple(groups)
    packed=[torch.sqrt(all_squared).detach()]
    if measured_loss is not None:
        if not torch.is_tensor(measured_loss) or measured_loss.numel()!=1:
            raise ValueError("measured_loss must be one scalar tensor")
        packed.append(measured_loss.detach().reshape(()).to(dtype=packed[0].dtype))
    # DirectML device->CPU reads are synchronization barriers. Only values
    # required for a pre-Adam safety decision cross to CPU here. Group norms are
    # telemetry only and remain on-device until the caller's post-Adam barrier.
    values=torch.stack(packed).cpu().tolist()
    raw=float(values[0])
    if not math.isfinite(raw):
        raise FloatingPointError("non-finite full-gradient norm before Adam update")
    loss_value=None
    if measured_loss is not None:
        loss_value=float(values[-1])
        if not math.isfinite(loss_value):
            raise FloatingPointError("nonfinite pretraining loss")
    rms=raw/math.sqrt(grad_count)
    threshold=float("inf")
    if clip_rms>0:
        threshold=min(threshold,clip_rms*math.sqrt(grad_count))
    if emergency_clip_norm>0:
        threshold=min(threshold,emergency_clip_norm)
    if raw>threshold:
        factor=threshold/(raw+1e-12)
        with torch.no_grad():
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.mul_(factor)
    else:
        factor=1.0
    result={
        "gradient_norm":raw,
        "gradient_rms":rms,
        "gradient_clipped_norm":min(raw,threshold),
        "gradient_clip_factor":factor,
        "gradient_clip_threshold":threshold,
        "gradient_clip_rms_limit":clip_rms,
        "gradient_emergency_cap":emergency_clip_norm,
        "_device_gradient_groups":{
            name:torch.sqrt(groups[name]).detach() for name in group_names
        },
        "gradient_tensors":tensors,
        "gradient_elements":grad_count,
    }
    if loss_value is not None:
        result["measured_loss"]=loss_value
    return result
