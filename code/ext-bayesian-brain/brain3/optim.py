from __future__ import annotations

import math
import weakref
from collections.abc import Iterable

import torch
from torch.optim import Optimizer


class DMLFriendlyAdamW(Optimizer):
    """One AdamW state/age contract with backend-appropriate execution.

    Resident FP32 CUDA tensors use PyTorch's fused AdamW kernel. CPU, DirectML
    and CPU-offloaded moments retain bounded basic operations. Both paths
    share moments, integer ages and newborn-coordinate bias correction.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        state_offload_min_numel: int = 0,
        offload_chunk_numel: int = 1024 * 1024,
    ) -> None:
        if lr < 0.0:
            raise ValueError("lr must be non-negative")
        if eps < 0.0:
            raise ValueError("eps must be non-negative")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError("betas must be in [0, 1)")
        if weight_decay < 0.0:
            raise ValueError("weight_decay must be non-negative")
        if type(state_offload_min_numel) is not int or state_offload_min_numel < 0:
            raise ValueError("invalid optimizer offload threshold")
        if type(offload_chunk_numel) is not int or offload_chunk_numel < 1:
            raise ValueError("invalid optimizer offload chunk size")
        # Residency is an execution policy, not an Adam hyperparameter. A saved
        # checkpoint can resume on CUDA or local DirectML without changing its
        # moments, ages, learning rate or decay contract.
        self.state_offload_min_numel = state_offload_min_numel
        self.offload_chunk_numel = offload_chunk_numel
        super().__init__(
            params,
            dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay),
        )
        self._cuda_steps = {}
        self.last_cuda_fused_parameters = 0

    def load_state_dict(self, state_dict):
        # torch 2.4 recursively casts iterable state values, including strings.
        # Normalize the unpublished first growth receipt before that cast;
        # canonical saved optimizer metadata uses integers and boxes only.
        saved_ids = [index for group in state_dict['param_groups'] for index in group['params']]
        current_params = [param for group in self.param_groups for param in group['params']]
        if len(saved_ids) != len(current_params):
            raise ValueError('optimizer parameter count changed')
        offloaded_ids = {index for index, param in zip(saved_ids, current_params)
                         if self.offloads(param)}
        cpu_tensors = {}
        normalized=dict(state_dict)
        normalized['state']={}
        for key,original in state_dict['state'].items():
            state=dict(original)
            if 'growth_age' in state:
                raise ValueError('unpublished optimizer age metadata requires explicit migration')
            if key in offloaded_ids:
                cpu_tensors[key] = {name: value for name, value in state.items()
                                    if torch.is_tensor(value) and value.ndim > 0}
                for name in cpu_tensors[key]:
                    del state[name]
            normalized['state'][key]=state
        # Avoid the base loader briefly placing all large moments on the GPU.
        result = super().load_state_dict(normalized)
        self._cuda_steps.clear()
        for index, param in zip(saved_ids, current_params):
            for name, value in cpu_tensors.get(index, {}).items():
                self.state[param][name] = value.detach().to(device='cpu', dtype=param.dtype).clone()
            self._validate_coordinate_ages(param, self.state.get(param, {}))
        return result

    @staticmethod
    def _validate_coordinate_ages(param, state):
        boxes = state.get('coordinate_ages', [])
        for index, region in enumerate(boxes):
            box = region.get('box')
            if (not isinstance(box, list) or len(box) != param.ndim
                    or type(region.get('step')) is not int or region['step'] < 0
                    or any(len(pair) != 2 or any(type(x) is not int for x in pair)
                           or not 0 <= pair[0] < pair[1] <= size
                           for pair, size in zip(box, param.shape))):
                raise ValueError('invalid coordinate Adam age')
            for previous in boxes[:index]:
                if all(max(a[0], b[0]) < min(a[1], b[1])
                       for a, b in zip(box, previous['box'])):
                    raise ValueError('overlapping coordinate Adam ages')

    @torch.no_grad()
    def fresh_coordinates(self, param, box, *, active=True):
        """Give genuinely newborn coordinates fresh moments and bias correction.

        Mature coordinates keep their exact history. Boxes use primitive ints
        so checkpoint load preserves them on CPU and DirectML as well as CUDA.
        """
        state = self.state[param]
        if not state:
            state.update(step=0, exp_avg=torch.zeros_like(param, device=self.state_device(param)),
                         exp_avg_sq=torch.zeros_like(param, device=self.state_device(param)))
        region = {'box': [list(pair) for pair in box], 'step': 0, 'active': bool(active)}
        regions = state.setdefault('coordinate_ages', [])
        regions.append(region)
        try:
            self._validate_coordinate_ages(param, state)
        except Exception:
            regions.pop()
            raise
        slices = tuple(slice(*pair) for pair in box)
        state['exp_avg'][slices].zero_()
        state['exp_avg_sq'][slices].zero_()

    def activate_fresh_coordinates(self, param, exposed):
        for region in self.state.get(param, {}).get('coordinate_ages', []):
            # A hidden newborn must not age while other rows of the same
            # matrix train. Once born, normal momentum/age semantics continue.
            if exposed or region['step'] == 0:
                region['active'] = bool(exposed)

    def _correct_coordinate_updates(self, param, state, group, mature_step):
        # The common update has already run. Undo it only in newborn boxes,
        # then apply the same updated moments with that box's own Adam age.
        # Slice tiles keep CPU-offload staging bounded for non-contiguous boxes.
        beta1, beta2 = group['betas']
        for region in state.get('coordinate_ages', []):
            if not region.get('active', True):
                continue
            region['step'] += 1
            age = region['step']
            c1, c2 = 1-beta1**age, 1-beta2**age
            old1, old2 = 1-beta1**mature_step, 1-beta2**mature_step
            box = region['box']
            width = math.prod(pair[1]-pair[0] for pair in box[1:])
            stride = max(1, self.offload_chunk_numel // max(1, width))
            for start in range(box[0][0], box[0][1], stride):
                slices = (slice(start, min(start+stride, box[0][1])),) + tuple(
                    slice(*pair) for pair in box[1:])
                target = param[slices]
                weights = target.detach().cpu().clone() if self.offloads(param) else target
                m = state['exp_avg'][slices]
                v = state['exp_avg_sq'][slices]
                old = v.sqrt().div_(math.sqrt(old2)).add_(group['eps'])
                weights.addcdiv_(m, old, value=group['lr']/old1)
                new = v.sqrt().div_(math.sqrt(c2)).add_(group['eps'])
                weights.addcdiv_(m, new, value=-group['lr']/c1)
                if self.offloads(param):
                    target.copy_(weights)

    def offloads(self, param) -> bool:
        return bool(self.state_offload_min_numel and param.numel() >= self.state_offload_min_numel)

    def state_device(self, param):
        return torch.device('cpu') if self.offloads(param) else param.device

    def _offloaded_update(self, param, grad, state, group, step):
        if not param.is_contiguous() or not grad.is_contiguous():
            raise RuntimeError('offloaded Adam requires contiguous parameter and gradient')
        if state['exp_avg'].device.type != 'cpu' or state['exp_avg_sq'].device.type != 'cpu':
            raise RuntimeError('offloaded Adam moments must reside on CPU')
        beta1, beta2 = group['betas']
        correction1, correction2 = 1.0 - beta1**step, 1.0 - beta2**step
        flat, gradient = param.view(-1), grad.view(-1)
        first, second = state['exp_avg'].view(-1), state['exp_avg_sq'].view(-1)
        for start in range(0, flat.numel(), self.offload_chunk_numel):
            end = min(start + self.offload_chunk_numel, flat.numel())
            weights = flat[start:end].detach().to('cpu')
            values = gradient[start:end].detach().to('cpu')
            m, v = first[start:end], second[start:end]
            if group['weight_decay']:
                weights.mul_(1.0 - group['lr'] * group['weight_decay'])
            m.mul_(beta1).add_(values, alpha=1.0 - beta1)
            v.mul_(beta2).addcmul_(values, values, value=1.0 - beta2)
            denominator = v.sqrt().div_(math.sqrt(correction2)).add_(group['eps'])
            weights.addcdiv_(m, denominator, value=-(group['lr'] / correction1))
            flat[start:end].copy_(weights)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self.last_cuda_fused_parameters = 0
        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            weight_decay = float(group["weight_decay"])
            fused = []
            for param in group["params"]:
                if param.grad is None:
                    continue
                grad = param.grad
                if grad.is_sparse:
                    raise RuntimeError("DMLFriendlyAdamW does not support sparse gradients")
                state = self.state[param]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(param, device=self.state_device(param))
                    state["exp_avg_sq"] = torch.zeros_like(param, device=self.state_device(param))
                state["step"] += 1
                step = int(state["step"])
                if self.offloads(param):
                    self._offloaded_update(param, grad, state, group, step)
                    self._correct_coordinate_updates(param, state, group, step)
                    continue
                if param.device.type == 'cuda' and param.dtype == torch.float32 and step < 2**24:
                    cached = self._cuda_steps.get(id(param))
                    if cached is None or cached[0]() is not param or cached[2] != step-1:
                        cached = (weakref.ref(param), torch.tensor(float(step-1), device=param.device,
                                                                  dtype=torch.float32), step-1)
                    self._cuda_steps[id(param)] = (cached[0], cached[1], step)
                    fused.append((param, grad, state['exp_avg'], state['exp_avg_sq'], cached[1]))
                    continue
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]

                if weight_decay != 0.0:
                    param.mul_(1.0 - lr * weight_decay)
                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                bias_correction1 = 1.0 - beta1**step
                bias_correction2 = 1.0 - beta2**step
                step_size = lr / bias_correction1
                denom = exp_avg_sq.sqrt().div_(math.sqrt(bias_correction2)).add_(eps)
                param.addcdiv_(exp_avg, denom, value=-step_size)
                self._correct_coordinate_updates(param, state, group, step)
            if fused:
                from torch.optim._functional import adamw
                params, grads, first, second, steps = map(list, zip(*fused))
                adamw(params, grads, first, second, [], steps, fused=True,
                      foreach=False, capturable=False, differentiable=False,
                      amsgrad=False, beta1=beta1, beta2=beta2, lr=lr,
                      weight_decay=weight_decay, eps=eps, maximize=False)
                self.last_cuda_fused_parameters += len(params)
                for param in params:
                    state = self.state[param]
                    self._correct_coordinate_updates(param, state, group, int(state['step']))
        return loss
