"""No-oracle per-step halting evidence for THE SAME shared Brain3 F.

This is not a trained correctness predictor. It observes only current model
logits at each step and may therefore stop incorrectly. It answers exactly one
question -- *have I converged on my own answer?* -- through three thresholds
that are now calibrated against frozen per-depth held-out data rather than
guessed; the measurement is on the constructor. It does NOT answer *would one
more tick help?*, and no choice of constants can make it: whether a tick helps
is only knowable once the true next token exists, which is precisely what a
no-oracle test is not allowed to look at. Exposes a minimum of ONE cognitive step
and optional extension for hard requests, while keeping full access to the later
thought state.

⚠️ **CONVERGENCE IS NOT BENEFIT.**  A readout can be confident, stable and wrong,
and on this project it demonstrably is.  On the frozen clean-Chinese held-out set
(4 novels that have never entered training; checkpoint step 1001625, measured
2026-10-18 with `tools/calibrate_depth_control.py`) the per-anchor cross entropy
of the 1-tick readout is **6.5374** and of the 16-tick readout **6.8260** -- going
sixteen ticks deep is **0.2887 nat WORSE** than taking one tick, and the curve
rises monotonically past its 2-tick peak at 6.5369.  So this class can settle
early, confidently, on a worse answer than a few more ticks would have produced.
That is inherent to judging convergence from logits alone, not a defect to be
repaired here, and no threshold setting removes it: every signal available at
inference is a statement about how peaked and how still the answer is, and a
flat, wrong, still answer passes all of them.

The calibrated thresholds therefore buy COMPUTE, never accuracy, and the
calibration objective was deliberately not "be right" -- there is no online
notion of right to maximise.  It was: *among policies that stop early, land as
close as possible to the best cross entropy any depth reached on that same text,
and stop as early as possible*.  A policy that stops early onto a much worse CE
is a bad policy even though it "stopped correctly", so the trade-off is reported
as a curve rather than collapsed into one number.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch


@dataclass
class DepthDecision:
    stop:bool
    reason:str
    ticks:int
    predicted_token:int
    probability:float
    top2_logit_margin:float
    stable_predictions:int


class DepthController:
    """Bounded-burst convergence evidence: a measurement seam, not a decision maker.

    Defaults calibrated **2026-10-18** on checkpoint step 1001625, forward only on
    CPU, over the frozen clean-Chinese held-out set: 32 blocks x 4096 tokens of
    four novels that have never been trained on, 1024 anchor trajectories, each
    read out at depths 0..16.  Re-measure with
    `python -B tools/calibrate_depth_control.py --device cpu`; the full trade-off
    curve and the raw per-tick readouts are in
    `eval/depth_control/calibration_step1001625.json`.  The same sweep repeated
    26,096 updates earlier, at step 997529, reproduced every conclusion below, so
    these are properties of this checkpoint's readout behaviour rather than of
    one lucky sample -- but they are checkpoint-specific all the same, and a
    future re-measurement that moves them invalidates this file's numbers.

    What the three signals actually look like on that text, so the constants are
    legible rather than magic: the top-1 probability has median 0.093 and 95th
    percentile 0.548; the top1-top2 logit margin has median 0.698 and 95th
    percentile 2.493; the argmax repeats the previous tick's on 88.1% of ticks.

    certainty=0.02
        Passes on 90.8% of ticks.  The previous 0.92 passed on 1.6%, so the old
        gate was not merely badly placed, it was unreachable: the controller
        degenerated into always running to `max_ticks`, with 97.4% of samples
        exhausting the budget and essentially nothing saved.  Measured cost of
        this choice: +0.0328 nat of CE at the stopping depth versus always
        stopping at one tick, 95% CI [-0.0023, +0.0705] -- indistinguishable.

    logit_margin=0.5
        Passes on 60.8% of ticks; the previous 3.0 passed on 3.1%.  It is kept at
        the measured median rather than lowered, because at 0.0 this parameter is
        inert and the controller stops on a flat, ambiguous, still readout --
        which the per-depth curve in this module's docstring says is the wrong
        side of the peak to stop on.  Measured cost of keeping it: 0.0292 nat
        against the sweep's optimum of 0.01 / 0.0 / 1, 95% CI [-0.0653,
        +0.0037] -- also indistinguishable.

    stable_steps=2
        Unchanged, and confirmed rather than merely retained.  At this triple it
        is the measured optimum on both sweeps (regret 0.4907 at step 997529 and
        0.5146 at step 1001625, against 0.52-0.59 for 1, 3, 4 and 5), and
        across the other certainty/margin pairs swept it is either best or within
        0.01 nat of the best.  The one hand-set number that was already right
        stayed.

    Together these stop on 73.8% of samples at a mean depth of 3.98 of the default
    8 -- 50.2% fewer ticks -- landing at CE 6.5702 against 6.6539 for the old
    0.92 / 3.0 / 2 (95% CI on that difference [-0.1246, -0.0456]) and 6.6666 for
    never stopping at all ([-0.1428, -0.0543]).

    What the owner is choosing between is stated rather than buried: on this
    checkpoint the frontier is a single point, because no policy that stops later
    also lands closer to the best depth.  The sweep optimum (0.01 / 0.0 / 1)
    stops at depth 1.08, i.e. essentially "always stop after one tick", and beats
    this default by a statistically indistinguishable margin.  These defaults sit
    on the early side of the peak and keep all three signals binding on real
    fractions of the measured distribution, which the degenerate optimum does
    not; the price is 0.0292 nat that the data cannot resolve.  Both are on the
    table in the calibration JSON, and neither claims accuracy.

    Every threshold stays a keyword argument: a caller that wants the old
    behaviour, or a different operating point, passes it.  Nothing here is wired
    into training -- `DepthController` and `adaptive_think` remain uncalled by the
    trainer and by every tick allocation, and this file changes only the
    constants and the prose around them.
    """
    def __init__(self,*,min_ticks:int=1,max_ticks:int=8,
                 certainty:float=.02,logit_margin:float=0.5,
                 stable_steps:int=2):
        if not 1<=min_ticks<=max_ticks<=128:
            raise ValueError("invalid 1..128 thinking budget")
        if not 0.0<certainty<=1.0 or not math.isfinite(logit_margin) or logit_margin<0:
            raise ValueError("invalid stopping thresholds")
        if stable_steps<1:raise ValueError("stable_steps must be positive")
        self.min_ticks=int(min_ticks)
        self.max_ticks=int(max_ticks)
        self.certainty=float(certainty)
        self.logit_margin=float(logit_margin)
        self.stable_steps=int(stable_steps)
        self.last_token=None
        self.stable=0

    @torch.no_grad()
    def observe(self,logits:torch.Tensor,tick:int)->DepthDecision:
        """Evaluate ONE sample's latest answer distribution, no hidden labels."""
        if logits.ndim==2:
            if logits.shape[0]!=1:raise ValueError("single-subject readout required")
            logits=logits[0]
        if logits.ndim!=1 or logits.numel()<2:
            raise ValueError("expected one vocabulary-logit vector")
        if not self.min_ticks<=tick<=self.max_ticks:
            raise ValueError("tick outside bounded burst")
        row=logits.float()
        if not torch.isfinite(row).all():
            raise ValueError("nonfinite readout")
        best=torch.topk(row,k=2)
        token=int(best.indices[0].item())
        margin=float((best.values[0]-best.values[1]).item())
        prob=float(torch.exp(best.values[0]-torch.logsumexp(row,dim=-1)).item())
        self.stable=self.stable+1 if self.last_token==token else 1
        self.last_token=token
        high=prob>=self.certainty and margin>=self.logit_margin
        if tick>=self.max_ticks:
            reason="budget"
            stop=True
        elif tick>=self.min_ticks and high and self.stable>=self.stable_steps:
            reason="confident_stable_readout"
            stop=True
        else:
            reason="continue_uncertain_or_unstable"
            stop=False
        return DepthDecision(stop,reason,tick,token,prob,margin,self.stable)
