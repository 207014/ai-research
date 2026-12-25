"""Pixel and audio perception into the ONE official Brain3 cognitive F.

This is a trainable sensory front-end, never a second recurrent brain.
The only recurrent transition and only next-token decoder remain
Brain3BlockLM.cognitive_step and Brain3BlockLM.lm_head. The learned visual /
audio codes modify actual ThoughtState content and local retrieval K/V.
"""
from __future__ import annotations
import math
from dataclasses import fields, replace
import torch
from torch import nn
import torch.nn.functional as F

from .learning_stages import LearningStage

class FactorizedPixelEncoder(nn.Module):
    """Trainable raw-pixel perception with nuisance-reduced RGB / shape factors.

    This is a sensory front end, not a second reasoning network.
    """
    def __init__(self,dim:int):
        super().__init__()
        if dim%2:raise ValueError("pixel perception needs an even latent width")
        self.half=dim//2
        self.color_head=nn.Sequential(nn.Linear(3,24),nn.ReLU(),nn.Linear(24,self.half))
        self.shape_conv=nn.Sequential(
            nn.Conv2d(1,8,3,padding=1),nn.ReLU(),nn.AvgPool2d(2),
            nn.Conv2d(8,16,3,padding=1),nn.ReLU(),
            nn.AdaptiveAvgPool2d((3,3)),nn.Flatten(),
            nn.Linear(16*3*3,self.half))
    def forward_parts(self,x):
        color=F.normalize(x.mean(dim=(-2,-1)),dim=-1,eps=1e-6)
        col=F.normalize(self.color_head(color),dim=-1,eps=1e-6)
        lum=x.mean(dim=1,keepdim=True)
        lum=lum/lum.amax(dim=(-2,-1),keepdim=True).clamp_min(1e-6)
        shp=F.normalize(self.shape_conv(lum),dim=-1,eps=1e-6)
        return col*math.sqrt(self.half),shp*math.sqrt(self.half)
    def forward(self,x):
        return torch.cat(self.forward_parts(x),dim=-1)

class Brain3SensoryEncoder(nn.Module):
    def __init__(self,dim:int):
        super().__init__()
        self.dim=int(dim)
        self.image_net=FactorizedPixelEncoder(dim)
        self.audio_net=nn.Sequential(
            nn.Conv1d(1,16,9,stride=4,padding=4),nn.ReLU(),
            nn.Conv1d(16,32,7,stride=4,padding=3),nn.ReLU(),
            nn.Conv1d(32,48,5,stride=4,padding=2),nn.ReLU(),
            nn.AdaptiveAvgPool1d(12),nn.Flatten(),
            nn.Linear(48*12,128),nn.ReLU(),nn.Linear(128,dim),
        )
        self.text_visual=nn.Linear(dim,dim,bias=False)
        # Goal-conditioned visual feature selection. The TEXT question
        # determines which visual subspace matters, not a handwritten task id.
        # Goal is inferred from the question text and trained as a 2-way
        # feature-attention target. No role/answer oracle at inference.
        self.visual_goal_router=nn.Linear(dim,2)
        self.visual_color_to_state=nn.Linear(dim//2,dim)
        self.visual_shape_to_state=nn.Linear(dim//2,dim)
        self.goal_visual=nn.Sequential(nn.Linear(dim,dim),nn.Tanh())
        self.goal_audio=nn.Sequential(nn.Linear(dim,dim),nn.Tanh())
        self.audio_correlation=nn.Linear(8,dim)
        self.text_audio=nn.Linear(dim,dim,bias=False)
        self.visual_scale=nn.Parameter(torch.tensor(0.0))
        self.audio_scale=nn.Parameter(torch.tensor(0.0))
        nn.init.eye_(self.text_visual.weight)
        nn.init.eye_(self.text_audio.weight)

    @staticmethod
    def _verify(x:torch.Tensor,*,channels:int,min_len:int):
        if not isinstance(x,torch.Tensor):
            raise TypeError("sensory observation must be a torch.Tensor")
        if channels==3:
            if x.ndim!=4 or x.shape[1]!=3 or min(x.shape[-2:])<min_len:
                raise ValueError("image must have shape [B,3,H>=16,W>=16]")
        else:
            if x.ndim!=3 or x.shape[1]!=1 or x.shape[-1]<min_len:
                raise ValueError("audio must have shape [B,1,N>=256]")
        if x.shape[0]!=1:
            raise ValueError("single continuous subject requires batch=1")
        if not torch.isfinite(x).all().item():
            raise ValueError("nonfinite sensory pixels/samples")
        if channels==3 and (x.detach().amin().item()<0 or x.detach().amax().item()>1):
            raise ValueError("image tensor must be normalized to [0,1]")
        if channels==1 and x.detach().abs().amax().item()>1:
            raise ValueError("audio PCM must be normalized to [-1,1]")
        return x

    def encode(self,x:torch.Tensor,modality:str)->torch.Tensor:
        if modality=="image":
            x=self._verify(x,channels=3,min_len=16)
            z=self.image_net(x)
            z=self.text_visual(z)*torch.sigmoid(self.visual_scale)
        elif modality=="audio":
            x=self._verify(x,channels=1,min_len=256)
            z=self.audio_net(x)
            mono=x[:,0,:]
            pitch=torch.stack([(mono[:,:-lag]*mono[:,lag:]).mean(dim=-1)
                               for lag in (2,4,6,8,10,12,16,20)],dim=-1)
            z=z+self.audio_correlation(pitch)
            z=self.text_audio(z)*torch.sigmoid(self.audio_scale)
        else:
            raise ValueError("modality must be image or audio")
        return torch.tanh(z)*math.sqrt(self.dim)

    def inject(self,core,thought,signal:torch.Tensor,modality:str):
        """Inject actual observed sensory embedding BEFORE the SAME F.

        Only the observation content and local key/value bank change here.
        State, history, query, and progress belong to the next shared F
        transition, including on the first observation of a new stream.
        No future episode, id or label enters.
        """
        # Function-preserving cognitive WIDTH growth must not randomly reset
        # the already-trained perception front-end.  A grown F may be wider
        # than its inherited sensory width; inherited perceptual features
        # keep their original scale/learned coordinates.  NEW cognitive slots
        # start at zero and can be trained by the existing F after the gate
        # gradually opens.  There is still ONE shared cognition F.
        cognition_dim=thought.content.shape[-1]
        if cognition_dim<self.dim or cognition_dim!=core.config.dim:
            raise ValueError("sensory width cannot exceed current F width")
        local_content=thought.content[:,:self.dim]
        if modality=="image":
            self._verify(signal,channels=3,min_len=16)
            colors,shapes=self.image_net.forward_parts(signal)
            routes=F.softmax(self.visual_goal_router(local_content)*8.0,dim=-1)
            z=(routes[:,0:1]*self.visual_color_to_state(colors) +
               routes[:,1:2]*self.visual_shape_to_state(shapes))
            z=torch.tanh(z)*math.sqrt(self.dim)*torch.sigmoid(self.visual_scale)
        else:
            z=self.encode(signal,modality)
        if z.device!=thought.content.device:
            raise ValueError("sensory encoder and original core must use same device")
        goal=self.goal_visual(local_content) if modality=="image" else self.goal_audio(local_content)
        z=z*(1.0+goal)
        if cognition_dim>self.dim:
            z=F.pad(z,(0,cognition_dim-self.dim))
        z=core._apply_growth_gate(z)
        thought.content=core._apply_growth_gate(thought.content+z)
        sk=core._address(z).unsqueeze(1)
        sv=core.context_memory.value(z).unsqueeze(1)
        thought.keys=torch.cat((thought.keys,sk),dim=1)
        thought.values=torch.cat((thought.values,sv),dim=1)
        return thought

    def observe(self,core,thought,signal:torch.Tensor,modality:str,*,
                stage:LearningStage|str|None=None):
        """Commit one sensory observation through the same cognitive F."""
        candidate=replace(thought)
        self.inject(core,candidate,signal,modality)
        core.cognitive_step(
            candidate,include_recalled_memory=candidate.recalled_keys is not None,
            learning_stage=stage)
        for field in fields(thought):
            setattr(thought,field.name,getattr(candidate,field.name))
        return thought

    def visual_goal_logits(self,core,question_tokens:torch.Tensor):
        """Optional TRAINING ONLY loss; answer still uses original 32k LM head."""
        txt=core.observe_tokens(question_tokens)
        return self.visual_goal_router(txt.content[:,:self.dim])

    def forward_logits(self,core,signal:torch.Tensor,question_tokens:torch.Tensor,
                       *,modality:str="image",ticks:int=1,
                       collect_depths:bool=False,
                       stage:LearningStage|str|None=None):
        """Observe text and sensory input, then run extra shared-F ticks.

        Depth zero is already the committed sensory observation.  The requested
        ticks are additional thinking after it, exactly as a live runtime calls
        observe_sensory() followed by think_one().
        """
        if type(ticks) is not int or not 0<=ticks<=16:
            raise ValueError("ticks must be an integer in 0..16")
        thought=core.observe_tokens(question_tokens)
        self.observe(core,thought,signal,modality,stage=stage)
        depth_logits=[core.thought_logits(thought)] if collect_depths else None
        for _ in range(ticks):
            core.cognitive_step(
                thought,include_recalled_memory=thought.recalled_keys is not None,
                learning_stage=stage)
            if depth_logits is not None:
                depth_logits.append(core.thought_logits(thought))
        # Optional depth audit/teacher supervision for future RGB/PCM
        # labeled examples. Existing .forward_logits callers unchanged.
        return depth_logits if depth_logits is not None else core.thought_logits(thought)

__all__=["Brain3SensoryEncoder"]
