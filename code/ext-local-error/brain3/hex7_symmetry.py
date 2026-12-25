"""Read-only D6 symmetry operators for the frozen HEX7 proof fixture.

The operators act on the existing Linear/MixedResponseInspector coordinate
spaces.  They introduce no dynamics and are used only to prove the exact
sector decomposition in THEORY.md §37.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from brain3.mixed_response import MixedResponseInspector

Tensor = torch.Tensor


def rotation_matrix_60(*, dtype: torch.dtype, device) -> Tensor:
    root3 = math.sqrt(3.0)
    return torch.tensor(
        [[0.5, -0.5 * root3], [0.5 * root3, 0.5]],
        dtype=dtype,
        device=device,
    )


def reflection_matrix_x(*, dtype: torch.dtype, device) -> Tensor:
    return torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=dtype, device=device)


def _linear_operator(dim: int, action, *, dtype: torch.dtype, device) -> Tensor:
    """Build the matrix of a linear action by acting on canonical columns."""
    eye = torch.eye(dim, dtype=dtype, device=device)
    return torch.stack([action(eye[:, j]) for j in range(dim)], dim=1)


def _cycle_boundary_scalar(v: Tensor, shift: int) -> Tensor:
    out = torch.empty_like(v)
    out[0] = v[0]
    for k in range(6):
        out[1 + ((k + shift) % 6)] = v[1 + k]
    return out


def _reflect_boundary_scalar(v: Tensor) -> Tensor:
    out = torch.empty_like(v)
    out[0] = v[0]
    for k in range(6):
        out[1 + ((-k) % 6)] = v[1 + k]
    return out


def state_rotation_action(ins: MixedResponseInspector, state: Tensor) -> Tensor:
    """Physical +60 degree rotation written back into fixed HEX7 array slots."""
    x, C, e, source = ins.unpack_state(state)
    R = rotation_matrix_60(dtype=state.dtype, device=state.device)
    xr = torch.empty_like(x)
    xr[0] = R @ x[0]
    for k in range(6):
        xr[1 + ((k + 1) % 6)] = R @ x[1 + k]
    Cr = torch.empty_like(C)
    for k in range(6):
        Cr[(k + 1) % 6] = C[k]
    er = _cycle_boundary_scalar(e, 1)
    return ins.pack_state(xr, Cr, er, source)


def state_reflection_action(ins: MixedResponseInspector, state: Tensor) -> Tensor:
    """Reflection across the x-axis, including the edge-midpoint env permutation."""
    x, C, e, source = ins.unpack_state(state)
    M = reflection_matrix_x(dtype=state.dtype, device=state.device)
    xm = torch.empty_like(x)
    xm[0] = M @ x[0]
    for k in range(6):
        xm[1 + ((-k) % 6)] = M @ x[1 + k]
    Cm = torch.empty_like(C)
    # env k is midpoint of ring edge (k,k+1); reflection maps it to edge -k-1.
    for k in range(6):
        Cm[(-k - 1) % 6] = C[k]
    em = _reflect_boundary_scalar(e)
    return ins.pack_state(xm, Cm, em, source)


def tensor_rotation_action(ins: MixedResponseInspector, coordinates: Tensor) -> Tensor:
    tensors = ins.structure_tensor(coordinates)
    R = rotation_matrix_60(dtype=coordinates.dtype, device=coordinates.device)
    out = torch.empty_like(tensors)
    out[0] = R @ tensors[0] @ R.T
    for k in range(6):
        out[1 + ((k + 1) % 6)] = R @ tensors[1 + k] @ R.T
    return ins.probe_coordinates(out)


def tensor_reflection_action(ins: MixedResponseInspector, coordinates: Tensor) -> Tensor:
    tensors = ins.structure_tensor(coordinates)
    M = reflection_matrix_x(dtype=coordinates.dtype, device=coordinates.device)
    out = torch.empty_like(tensors)
    out[0] = M @ tensors[0] @ M.T
    for k in range(6):
        out[1 + ((-k) % 6)] = M @ tensors[1 + k] @ M.T
    return ins.probe_coordinates(out)


def output_rotation_action(output: Tensor) -> Tensor:
    if output.shape != (7,):
        raise ValueError("HEX7 local output must have shape [7]")
    return _cycle_boundary_scalar(output, 1)


def output_reflection_action(output: Tensor) -> Tensor:
    if output.shape != (7,):
        raise ValueError("HEX7 local output must have shape [7]")
    return _reflect_boundary_scalar(output)


@dataclass(frozen=True)
class Hex7SymmetryOperators:
    T_z: Tensor
    T_S: Tensor
    T_h: Tensor
    K_z: Tensor
    K_S: Tensor
    K_h: Tensor


def build_hex7_symmetry_operators(ins: MixedResponseInspector) -> Hex7SymmetryOperators:
    if ins.n_material != 7 or ins.n_env != 6 or ins.d != 2 or ins.n_probe != 21:
        raise ValueError("HEX7 symmetry operators require the frozen 7-material/6-env 2D fixture")
    dtype, device = ins.dtype, ins.device
    T_z = _linear_operator(
        ins.n_state,
        lambda v: state_rotation_action(ins, v),
        dtype=dtype,
        device=device,
    )
    T_S = _linear_operator(
        ins.n_probe,
        lambda v: tensor_rotation_action(ins, v),
        dtype=dtype,
        device=device,
    )
    T_h = _linear_operator(
        7,
        output_rotation_action,
        dtype=dtype,
        device=device,
    )
    K_z = _linear_operator(
        ins.n_state,
        lambda v: state_reflection_action(ins, v),
        dtype=dtype,
        device=device,
    )
    K_S = _linear_operator(
        ins.n_probe,
        lambda v: tensor_reflection_action(ins, v),
        dtype=dtype,
        device=device,
    )
    K_h = _linear_operator(
        7,
        output_reflection_action,
        dtype=dtype,
        device=device,
    )
    return Hex7SymmetryOperators(T_z=T_z, T_S=T_S, T_h=T_h, K_z=K_z, K_S=K_S, K_h=K_h)


def fourier_projector(T: Tensor, m: int) -> Tensor:
    """Complex spectral projector of the order-6 rotation representation."""
    if T.ndim != 2 or T.shape[0] != T.shape[1]:
        raise ValueError("rotation operator must be square")
    m = int(m) % 6
    cdtype = torch.complex128 if T.dtype == torch.float64 else torch.complex64
    Tc = T.to(dtype=cdtype)
    out = torch.zeros_like(Tc)
    power = torch.eye(T.shape[0], dtype=cdtype, device=T.device)
    for k in range(6):
        phase = torch.exp(
            torch.tensor(-2j * math.pi * m * k / 6.0, dtype=cdtype, device=T.device)
        )
        out = out + phase * power
        power = power @ Tc
    return out / 6.0
