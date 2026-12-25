# Ψ-lang 编译器：能力规格(spec) → 通用写律+组合代数 → 自动生成权重
# 手写=写高级能力规格，编译器生成权重（量靠编译器，不手动刻）。零训练。
import numpy as np


def canonicalize_swiglu(gate, up, down):
    """只消除隐藏通道的尺度自由度，保持完整 SwiGLU 函数。"""
    import torch

    if any(weight.device.type == "cpu" for weight in (gate, up, down)):
        raise ValueError("Weight compilation requires GPU tensors")
    if gate.shape != up.shape or down.shape[:-2] != up.shape[:-2]:
        raise ValueError("Gate, up and down must belong to the same expert batch")
    if down.shape[-1] != up.shape[-2]:
        raise ValueError("Hidden channel dimensions disagree")
    with torch.no_grad():
        up_norm = up.square().sum(-1).sqrt()
        down_norm = down.square().sum(-2).sqrt()
        active = (up_norm > 0) & (down_norm > 0)
        safe_up = torch.where(active, up_norm, torch.ones_like(up_norm))
        safe_down = torch.where(active, down_norm, torch.ones_like(down_norm))
        exponent = ((safe_up.log2() - safe_down.log2()) * 0.5).round()
        scale = torch.pow(2.0, exponent)
        normalized_up = up / scale.unsqueeze(-1)
        normalized_down = down * scale.unsqueeze(-2)
        if not bool(torch.isfinite(normalized_up).all().item()) or not bool(torch.isfinite(normalized_down).all().item()):
            raise ValueError("Nonfinite weights after exact channel rescaling")
    return {"gate": gate, "up": normalized_up, "down": normalized_down}


def solve_tied_output_gain(input_rows, output_rows):
    """Solve only E*diag(gamma)=U in fixed terminal coordinates, not a full-model adapter."""
    import torch

    if (input_rows.device.type == "cpu" or output_rows.device != input_rows.device
            or output_rows.dtype != input_rows.dtype or input_rows.ndim != 2
            or output_rows.shape != input_rows.shape or input_rows.numel() == 0):
        raise ValueError("Expected paired nonempty input/output rows on one GPU")
    with torch.inference_mode():
        if not bool(torch.isfinite(input_rows).all().item()) or not bool(torch.isfinite(output_rows).all().item()):
            raise ValueError("Input/output rows must be finite")
        energy = input_rows.square().sum(0)
        live = energy > 0
        denominator = torch.where(live, energy, torch.ones_like(energy))
        gain = (input_rows * output_rows).sum(0) / denominator
        gain = torch.where(live, gain, torch.zeros_like(gain))
        residual = input_rows * gain - output_rows
        target_energy = float(output_rows.square().sum().item())
        if target_energy == 0:
            relative_l2 = 0.0
        else:
            relative_l2 = float(residual.square().sum().sqrt().item()) / target_energy ** 0.5
    return {"gain": gain, "relative_l2": relative_l2,
            "max_abs": float(residual.abs().max().item()),
            "unreadable_columns": int((~live).sum().item())}


def compile_partitioned_tied_io(input_rows, output_rows, readout, *, width, hidden,
                                state_energy_bound, relative_radial_error, norm_eps):
    """Compile only paired-row boundaries; the intervening content/state program is not supplied."""
    import math
    import torch
    import torch.nn.functional as F

    tensors = (input_rows, output_rows, readout)
    if (input_rows.device.type == "cpu" or any(t.device != input_rows.device or t.dtype != input_rows.dtype
                                              or t.ndim != 2 for t in tensors)):
        raise ValueError("Boundary tensors must be matrices on one GPU with one dtype")
    r, s = input_rows.shape[1], output_rows.shape[1]
    if (min(input_rows.shape[0], r, s) < 1 or output_rows.shape[0] != input_rows.shape[0]
            or r + s + 2 != width or readout.shape != (s, r) or hidden < s + 1):
        raise ValueError("Incompatible content/output partition or FFN capacity")
    if (not math.isfinite(state_energy_bound) or state_energy_bound <= 0
            or not 0 < relative_radial_error < 1 or not math.isfinite(norm_eps) or norm_eps <= 0):
        raise ValueError("Expected a positive energy bound, epsilon and radial error in (0,1)")
    if not all(bool(torch.isfinite(t).all().item()) for t in tensors):
        raise ValueError("Boundary weights must be finite")
    with torch.no_grad():
        q_limit = math.expm1(-0.5 * math.log1p(-relative_radial_error))
        reference_squared = state_energy_bound / q_limit
        reference = math.sqrt(reference_squared)
        energy = input_rows.square().sum(1) + output_rows.square().sum(1)
        maximum = float(energy.max().item())
        filler = (maximum - energy).clamp_min(0).sqrt()
        embedding = torch.cat((input_rows, output_rows, input_rows.new_full((len(input_rows), 1), reference),
                               filler[:, None]), dim=1)
        rho_in = math.sqrt((reference_squared + maximum) / width + norm_eps)
        rho_out = math.sqrt(reference_squared / width + norm_eps)
        unit_gate = 1.0 / (1.0 + math.exp(-1.0))
        axes = torch.arange(width, device=input_rows.device)
        ref_row = (axes == r + s).to(input_rows.dtype) / reference
        erased = torch.cat((torch.arange(r, r + s, device=input_rows.device),
                            torch.tensor([width - 1], device=input_rows.device)))
        selector = (erased[:, None] == axes).to(input_rows.dtype)
        output_selector = (torch.arange(r, r + s, device=input_rows.device)[:, None] == axes).to(input_rows.dtype)
        first = {
            "w1.weight": F.pad(ref_row[None].expand(s + 1, -1), (0, 0, 0, hidden - s - 1)),
            "w2.weight": F.pad(selector, (0, 0, 0, hidden - s - 1)),
            "w3.weight": F.pad(-selector.T / unit_gate, (0, hidden - s - 1)),
        }
        last = {
            "w1.weight": F.pad(ref_row[None].expand(s, -1), (0, 0, 0, hidden - s)),
            "w2.weight": F.pad(readout, (0, width - r, 0, hidden - s)),
            "w3.weight": F.pad(output_selector.T / unit_gate, (0, hidden - s)),
        }
        final_gain = input_rows.new_full((s,), rho_out)
        if not all(bool(torch.isfinite(t).all().item()) for t in (embedding, final_gain, *first.values(), *last.values())):
            raise ValueError("Boundary construction exceeded the tensor dtype range")
    return {
        "embedding_rows": embedding, "entry_ffn": first, "exit_ffn": last,
        "entry_norm_gain": input_rows.new_full((width,), rho_in),
        "exit_norm_gain": input_rows.new_full((width,), rho_out),
        "final_norm_gain": F.pad(final_gain, (r, width - r - s)),
        "contract": {
            "input_width": r, "output_width": s, "reference_slot": r + s,
            "filler_slot": width - 1, "reference": reference, "norm_eps": norm_eps,
            "state_energy_bound": state_energy_bound, "relative_radial_error": relative_radial_error,
            "radial_lower_bound": (1 + state_energy_bound / (reference_squared + width * norm_eps)) ** -2,
            "entry_mixer_output_must_be_zero": True,
            "intervening_writes_must_preserve_reference_and_zero_output_filler": True,
            "complete_vocabulary": False, "content_state_program_compiled": False,
            "runnable_model": False,
        },
    }


def iter_canonical_experts(program, layer, batch_size=8):
    """完整专家函数逐批改写；不改变路由编号或层间坐标。"""
    import torch
    import torch_directml

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    device = torch_directml.device()
    block = program.load_layer(layer)
    weights = block["weights"]
    for start in range(0, program.n_experts, batch_size):
        stop = min(start + batch_size, program.n_experts)
        source = {
            name: torch.tensor(
                np.array(weights[f"ffn_{name}_exps_weight"][start:stop], copy=True),
                dtype=torch.float32, device=device,
            )
            for name in ("gate", "up", "down")
        }
        yield start, stop, canonicalize_swiglu(**source)

def compile_hc_control_modes(control, gain):
    """Write HC control rows against the mean and three contrasts of unit-RMS streams."""
    if control.device.type == "cpu" or gain.device != control.device:
        raise ValueError("HC weights must share a GPU")
    if control.ndim != 2 or gain.ndim != 1 or control.shape[1] != gain.numel() or gain.numel() % 4:
        raise ValueError("Expected HC control [rows, 4*d] and gains [4*d]")
    width = gain.numel() // 4
    a, b, c, d = (control * gain * 0.25).split(width, dim=1)
    import torch

    return torch.cat((a + b + c + d, a + b - c - d,
                      a - b + c - d, a - b - c + d), dim=1)


def compile_pkm_affine_coefficients(matrices, offsets, input_slots, output_slots,
                                    reference_in, reference_out, norm_weight):
    """写入空结果槽的齐次仿射运算；地址路由与旧槽清除由调用方配套。"""
    import torch

    if matrices.device.type == "cpu" or offsets.device != matrices.device or norm_weight.device != matrices.device:
        raise ValueError("Compilation tensors must share a GPU")
    if matrices.ndim != 3 or norm_weight.ndim != 1:
        raise ValueError("Expected matrix batch [N,R,C] and normalization vector [D]")
    count, rows, cols = matrices.shape
    width = norm_weight.numel()
    if offsets.shape != (count, rows) or len(input_slots) != cols or len(output_slots) != rows:
        raise ValueError("Matrix dimensions and register slots disagree")
    source_slots = list(input_slots) + [reference_in]
    destination_slots = list(output_slots) + [reference_out]
    slots = source_slots + destination_slots
    if len(set(slots)) != len(slots) or any(slot < 0 or slot >= width for slot in slots):
        raise ValueError("Source, destination and reference slots must be disjoint")
    channels = 2 * (rows + 1) * (cols + 1)
    if channels > width:
        raise ValueError("Affine tile exceeds the existing PKM channel width")
    if any(norm_weight[slot].item() == 0 for slot in source_slots):
        raise ValueError("Source normalization gains must be nonzero")
    with torch.no_grad():
        augmented = matrices.new_zeros(count, rows + 1, cols + 1)
        augmented[:, :rows, :cols] = matrices
        augmented[:, :rows, cols] = offsets
        augmented[:, rows, cols] = 1
        coefficients = augmented.reshape(count, -1)
        values = matrices.new_zeros(count, width)
        values[:, :channels:2] = coefficients
        values[:, 1:channels:2] = coefficients
        w1 = matrices.new_zeros(width, width)
        w2 = matrices.new_zeros(width, width)
        for row, target in enumerate(destination_slots):
            for col, source in enumerate(source_slots):
                channel = 2 * (row * (cols + 1) + col)
                w1[channel, source] = 1 / norm_weight[source]
                w1[channel + 1, source] = -1 / norm_weight[source]
                w2[target, channel] = 1
                w2[target, channel + 1] = -1
    return {"values": values, "w1.weight": w1, "w2.weight": w2}


def compile_pkm_hc_scatter(cfg, selector, control, completion, read, write, *, query_energy, bank_start=0):
    """Write four sigmoid terms when each half-query has squared norm query_energy and sum(abs(control@z)) < 16*(selector@z)."""
    import math
    import torch

    width, side, half = cfg.d, cfg.pkm_sub, cfg.pkm_dq // 2
    if cfg.pkm_k != 32 or half < 4 or bank_start < 0 or bank_start + 8 > side:
        raise ValueError("HC scatter requires a 32-cell Cartesian bank")
    if read.device.type == "cpu" or any(t.device != read.device or t.dtype != read.dtype
                                       for t in (selector, control, completion, write)):
        raise ValueError("HC scatter tensors must share a GPU and dtype")
    if read.ndim != 2 or read.shape[1] != width or not 0 < 8 * read.shape[0] <= width:
        raise ValueError("Expected read [r,d] with 1 <= r <= d/8")
    rank = read.shape[0]
    if (selector.shape != (width,) or control.shape != (4, width)
            or completion.shape != (2, width) or write.shape != (4, width, rank)):
        raise ValueError("HC scatter dimensions disagree")

    query = read.new_zeros(2, half, width)
    query[:, 0] = selector
    query[:, 1:3] = control.reshape(2, 2, width) / 16
    query[:, 3] = completion
    query_eps = torch.finfo(read.dtype).eps
    qn_gain = 8 * math.sqrt(cfg.pkm_dq * (query_energy / half + query_eps) * (3 / half + 1e-6))

    # All positive-bank pairs must outrank the other cells. Two copies of
    # each left key fill the native top-32 without changing bit marginals.
    bits = read.new_tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
    left_bits = bits.repeat(2, 1)
    left, right = slice(bank_start, bank_start + 8), slice(bank_start, bank_start + 4)
    k1 = read.new_zeros(cfg.pkm_heads, side, half)
    k1[:, :, :3] = -1
    k2 = k1.clone()
    k1[:, left, 0], k1[:, left, 1:3] = 1, 2 * left_bits - 1
    k2[:, right, 0], k2[:, right, 1:3] = 1, 2 * bits - 1
    cells = read.new_zeros(8, 4, width)
    w1 = read.new_zeros(width, width)
    w2 = read.new_zeros(width, width)
    for stream in range(4):
        pos = slice(2 * stream * rank, (2 * stream + 1) * rank)
        neg = slice(pos.stop, pos.stop + rank)
        bit = left_bits[:, stream, None, None] if stream < 2 else bits[None, :, stream - 2, None]
        cells[:, :, pos], cells[:, :, neg] = 2 * bit, 2 * bit
        w1[pos], w1[neg] = read, -read
        w2[:, pos], w2[:, neg] = write[stream], -write[stream]
    return {
        "parameters": {"wq.weight": query.reshape(cfg.pkm_dq, width).repeat(cfg.pkm_heads, 1),
                       "qn.weight": read.new_full((half,), qn_gain), "k1": k1, "k2": k2,
                       "wg.weight": read.new_zeros(cfg.pkm_heads, width), "wg.bias": read.new_zeros(cfg.pkm_heads),
                       "w1.weight": w1, "w2.weight": w2},
        "values": (left, right, cells),
    }


def compile_pkm_hc_read(cfg, basis, stream_slots, gate_slots, reference_slot, *, reference_value,
                        control_scale, temperature=0.125, bank_start=0):
    """Write HC controls using the four native half-query normalizations."""
    import math

    width, side, half = cfg.d, cfg.pkm_sub, cfg.pkm_dq // 2
    if cfg.pkm_heads != 2 or cfg.pkm_k != 32 or half < 5 or not 0 <= bank_start <= side - 10:
        raise ValueError("HC read requires two heads with separate 5x5 banks and top-32")
    slots = [slot for group in stream_slots for slot in group] + list(gate_slots) + [reference_slot]
    if (basis.device.type == "cpu" or basis.shape != (width, width)
            or len(stream_slots) != 4 or any(len(group) != 5 for group in stream_slots)
            or len(gate_slots) != 4 or len(set(slots)) != 25 or min(slots) < 0 or max(slots) >= width
            or min(reference_value, control_scale, temperature) <= 0 or temperature > 0.25):
        raise ValueError("Expected disjoint stream, gate and reference coordinates on GPU")

    simplex = basis.new_tensor([
        [((1 if row <= col else -(col + 1) if row == col + 1 else 0)
          / math.sqrt((col + 1) * (col + 2))) for col in range(4)] for row in range(5)
    ])
    selector = 14.0
    key_norm = math.sqrt(selector ** 2 + temperature ** 2 * 4 / 5)
    import torch
    import torch.nn.functional as F

    axes = torch.arange(width, device=basis.device)
    query_slots = torch.tensor(stream_slots, device=basis.device)
    query = F.pad((query_slots[..., None] == axes).to(basis.dtype), (0, 0, 0, half - 5))
    live_keys = F.pad(torch.cat((temperature * simplex, basis.new_full((5, 1), selector)), dim=1),
                      (0, half - 5))
    idle_keys = F.pad(basis.new_full((side, 1), -key_norm), (4, half - 5))
    sums = simplex[:, None, :] + simplex[None, :, :]
    cells = F.pad(torch.cat((sums, sums), dim=2), (0, width - 8))
    keys, values = [], []
    for head in range(2):
        bank = slice(bank_start + 5 * head, bank_start + 5 * (head + 1))
        keys.append(torch.cat((idle_keys[:bank.start], live_keys, idle_keys[bank.stop:]), dim=0))
        values.append((bank, bank, cells))
    keys = torch.stack(keys)

    reference = (axes == reference_slot).to(basis.dtype).expand(4, -1) / reference_value
    w1 = F.pad(torch.cat((reference, -reference), dim=0), (0, 0, 0, width - 8))
    write = (axes[:, None] == torch.tensor(gate_slots, device=basis.device)).to(basis.dtype)
    write = write * (10 * control_scale / temperature)
    w2 = F.pad(torch.cat((write, -write), dim=1), (0, width - 8))
    qn_gain = math.sqrt(cfg.pkm_dq * (key_norm ** 2 / half + 1e-6) / half)
    return {
        "parameters": {"wq.weight": query.reshape(2 * cfg.pkm_dq, width),
                       "qn.weight": basis.new_full((half,), qn_gain), "k1": keys, "k2": keys.clone(),
                       "wg.weight": basis.new_zeros(2, width), "wg.bias": basis.new_zeros(2),
                       "w1.weight": w1, "w2.weight": w2},
        "values": values,
    }


def compile_hc_router_basis(write_control, read_control, gain, router, start_basis, *, iterations=3):
    """Build a shared content basis from the read and write weights alone."""
    import torch

    streams, width = gain.shape
    if start_basis.device.type == "cpu":
        raise ValueError("HC basis compilation requires a GPU")
    rows = (
        write_control.reshape(-1, width),
        (read_control.reshape(-1, streams, width) * gain).reshape(-1, width),
        (router[:, None, :] * gain).reshape(-1, width),
    )
    operator = torch.cat([group / group.square().sum().sqrt() for group in rows])
    axes = torch.arange(start_basis.shape[1], device=start_basis.device)
    identity = (axes[:, None] == axes[None, :]).to(start_basis.dtype)
    basis = start_basis
    for _ in range(iterations):
        image = operator.T @ (operator @ basis)
        image = image / (image.square().sum() / basis.shape[1]).sqrt()
        gram = image.T @ image
        scale = gram.square().sum().sqrt()
        gram = gram / scale
        inverse = identity
        for _ in range(22):
            update = (3 * identity - gram @ inverse) * 0.5
            gram = update @ gram
            inverse = inverse @ update
        basis = (image @ inverse) / scale.sqrt()
    return basis


def compile_hc_expert_coordinates(router, shared_router, expert_rows, expert_rank):
    """Keep all relative router scores and add directions used by SwiGLU."""
    import torch

    if router.device.type == "cpu":
        raise ValueError("Expert coordinate compilation requires a GPU")

    def orthogonalize(columns):
        axes = torch.arange(columns.shape[1], device=columns.device)
        identity = (axes[:, None] == axes[None, :]).to(columns.dtype)
        gram = columns.T @ columns
        scale = gram.square().sum().sqrt()
        gram, inverse = gram / scale, identity
        for _ in range(22):
            correction = (3 * identity - gram @ inverse) * 0.5
            gram, inverse = correction @ gram, inverse @ correction
        return (columns @ inverse) / scale.sqrt()

    relative_router = router[:-1] - router[-1:]
    routed = orthogonalize(torch.cat((relative_router, shared_router), dim=0).T)
    routed = orthogonalize(routed)
    route_error = ((routed @ (routed.T @ relative_router.T)).T - relative_router).abs().max()
    if not route_error.item() < 1e-4:
        raise ValueError(f"Relative router row space was lost: {route_error.item()}")
    residual_rows = expert_rows - (expert_rows @ routed) @ routed.T
    count = residual_rows.shape[0]
    row_ids = torch.arange(count, device=router.device)
    column_ids = torch.arange(expert_rank, device=router.device)
    sketch = ((row_ids[:, None] % expert_rank) == column_ids[None, :]).to(router.dtype)
    seed = residual_rows.T @ sketch
    for _ in range(4):
        seed = orthogonalize(seed)
        seed = residual_rows.T @ (residual_rows @ seed)
        seed = seed - routed @ (routed.T @ seed)
    basis = torch.cat((routed, orthogonalize(orthogonalize(seed))), dim=1)
    return basis, relative_router @ basis, shared_router @ basis


def compile_expert_boundary(gate, up, down, input_basis, output_read):
    """Compose adjacent linear maps around the nonlinear expert channels."""
    return gate @ input_basis, up @ input_basis, output_read @ down


def compile_expert_channel_tiles(gate, up, down, output_read, *, tile_channels=64):
    """Factor a batch of SwiGLU experts at the nonlinear channel boundary."""
    import torch

    if gate.device.type == "cpu" or any(t.device != gate.device or t.dtype != gate.dtype
                                       for t in (up, down, output_read)):
        raise ValueError("Expert weights must share a GPU and dtype")
    experts, hidden, width = gate.shape
    if (up.shape != gate.shape or down.shape[0] != experts or down.shape[2] != hidden
            or output_read.ndim != 2 or output_read.shape[1] != down.shape[1]
            or not 0 < tile_channels <= 256 or hidden % tile_channels):
        raise ValueError("Incompatible expert weights, consumer projection or tile size")
    tiles = hidden // tile_channels
    paired_read = torch.cat((gate.reshape(experts, tiles, tile_channels, width),
                             up.reshape(experts, tiles, tile_channels, width)), dim=2)
    emission = down.transpose(1, 2).contiguous().view(experts * hidden, -1) @ output_read.T
    emission = emission.reshape(experts, tiles, tile_channels, -1).transpose(2, 3).contiguous()
    return paired_read, emission


def compile_expert_input_basis(gate, up, *, rank=512, importance=None):
    """Per-expert input basis from the combined [gate;up] row space (weight-derived, input-independent).

    GPU batched Gram matrix + small numpy eigh; returns Pin [E, rank, width] whose rows are the
    top right singular vectors of [gate;up]. Optional per-channel importance [E, hidden] scales
    the gate/up rows before decomposition (downstream-weighted basis). Basis extraction is a
    one-time compilation step; expert forward checks stay on GPU.
    """
    import torch
    import numpy as np

    if gate.device.type == "cpu" or up.device != gate.device or up.dtype != gate.dtype:
        raise ValueError("gate/up must share a GPU and dtype")
    experts, hidden, width = gate.shape
    if up.shape != gate.shape or not 0 < rank <= min(2 * hidden, width):
        raise ValueError("Incompatible shapes or rank")
    gu = torch.cat((gate, up), dim=1)
    if importance is not None:
        w = importance.to(gu.dtype).clamp_min(0).sqrt()
        gu = gu * torch.cat((w, w), dim=1)[:, :, None]
    gram = (gu @ gu.transpose(1, 2)).detach().cpu().numpy().astype(np.float64)
    gu_np = gu.detach().cpu().numpy().astype(np.float64)
    ev, U = np.linalg.eigh(gram)                      # batched over experts, ascending
    ev_top = np.clip(ev[:, -rank:], 1e-12, None)      # [E, rank]
    U_top = U[:, :, -rank:]                           # [E, 2h, rank]
    pins = np.einsum("ehk,ehw->ekw", U_top, gu_np) / np.sqrt(ev_top)[:, :, None]
    return torch.tensor(pins.astype(np.float32), dtype=gate.dtype, device=gate.device)


# ===== 通用写律（指令集）=====
def rank1_write(W, k, v):
    """权重=方向关联。写律 W@k=v。"""
    return W + np.outer(v - W@k, k)/(k@k)

# ===== 原语生成器（每个=生成权重的规则）=====
def gen_association(d, pairs):
    """关联原语：写一组 键方向→值方向。
    单条=秩一写律；多条=联合伪逆求解 W=V·K⁺（最优叠加，避免顺序干涉）。"""
    K=np.stack([np.asarray(k,float) for k,v in pairs])  # (n,d)
    V=np.stack([np.asarray(v,float) for k,v in pairs])  # (n,d)
    if len(pairs)==1:
        W=np.zeros((d,d)); return rank1_write(W,K[0],V[0])
    # 联合求解 W@K.T=V.T → W=V.T@pinv(K.T)
    W=V.T@np.linalg.pinv(K.T)
    return W
def gen_embedding(d, concepts):
    """嵌入原语：写词向量几何。concepts={词:方向}，同概念共享方向+扰动。"""
    E={}
    for concept,words in concepts.items():
        base=np.random.randn(d); base/=np.linalg.norm(base)
        for w in words:
            v=base+np.random.randn(d)*0.05; E[w]=v/np.linalg.norm(v)
    return E
def gen_knowledge_ffn(d,h,facts,emb,E_out):
    """知识FFN原语：写gate/up/down编码事实。facts=[(输入词,输出词)...]"""
    gate=np.zeros((h,d)); up=np.zeros((h,d)); down=np.zeros((d,h))
    for i,(kin,kout) in enumerate(facts):
        k=emb[kin]; v=E_out[kout]
        gate[i]=k; up[i]=k; down[:,i]=v
    return {"gate":gate,"up":up,"down":down}

# ===== 组合代数（语法）=====
def compose_parallel(Ws): return sum(Ws)              # 并联融合
def compose_serial(Ws):                                # 串联
    def f(x):
        for W in Ws: x=W@x
        return x
    return f
def compose_route(Ws, keys):                           # 路由
    def f(x):
        s=np.array([float(x@k)/(np.linalg.norm(x)*np.linalg.norm(k)+1e-9) for k in keys])
        s=np.exp(s*5); w=s/s.sum()
        return sum(w[i]*(Ws[i]@x) for i in range(len(Ws)))
    return f

# ===== 编译器：spec → 权重 =====
def compile_spec(spec, d=2048, h=512):
    """spec={concepts:{概念:[同义词]}, knowledge:[(输入,输出)], compose:str}"""
    np.random.seed(spec.get("seed",0))
    emb=gen_embedding(d, spec["concepts"])
    # 输出概念方向（用嵌入基方向）
    E_out={c:emb[words[0]] for c,words in spec["concepts"].items()}
    facts=spec["knowledge"]
    weights={}
    if spec.get("compose")=="parallel":
        # 全部事实联合求解（最优叠加，非单条相加干涉）
        weights["fused"]=gen_association(d,[(emb[kin],E_out[kout]) for kin,kout in facts])
    elif spec.get("compose")=="serial":
        weights["chain"]=compose_serial([gen_association(d,[(emb[kin],E_out[kout])]) for kin,kout in facts])
    elif spec.get("compose")=="route":
        Ws=[gen_association(d,[(emb[kin],E_out[kout])]) for kin,kout in facts]
        keys=[emb[kin] for kin,kout in facts]
        weights["route"]=compose_route(Ws,keys)
    weights["emb"]=emb
    if len(facts)<=h:
        weights["ffn"]=gen_knowledge_ffn(d,h,facts,emb,E_out)
    return weights

if __name__=="__main__":
    # === 能力规格（手写高级程序，非手动权重）===
    spec={
        "concepts":{"中国":["中国","China","中华"],"法国":["法国","France","法兰西"],
                    "日本":["日本","Japan","东瀛"],"北京":["北京"],"巴黎":["巴黎"],"东京":["东京"]},
        "knowledge":[("中国","北京"),("法国","巴黎"),("日本","东京")],
        "compose":"parallel", "seed":42,
    }
    print("=== Ψ-lang 编译：能力规格→权重（零训练）===")
    w=compile_spec(spec)
    emb=w["emb"]; W=w["fused"]
    def near(v,t): return float(v@t)/(np.linalg.norm(v)*np.linalg.norm(t)+1e-9)
    print("并联融合能力验证（含未见同义词泛化）:")
    for q,target in [("中国","北京"),("China","北京"),("法兰西","巴黎"),("东瀛","东京")]:
        out=W@emb[q]; print(f"  {q}→{target} 相似度{near(out,emb[target]):.3f} {'✓' if near(out,emb[target])>0.9 else '✗'}")
    # 规模化：编译器自动生成N个事实（量靠编译器）
    print("\n=== 规模化：自动生成1000事实（手动不可能，编译器秒生成）===")
    import time
    big_concepts={f"c{i}":[f"c{i}"] for i in range(1000)}
    big_spec={"concepts":big_concepts,"knowledge":[(f"c{i}",f"c{(i+1)%1000}") for i in range(1000)],"compose":"parallel","seed":1}
    t0=time.time(); bw=compile_spec(big_spec,d=1024,h=512)
    print(f"  1000事实关联编译耗时{time.time()-t0:.2f}s, 权重矩阵{bw['fused'].shape}")
    # 验证随机几条
    be=bw["emb"]; BW=bw["fused"]; ok=0
    for i in range(0,1000,100):
        out=BW@be[f"c{i}"]; tgt=be[f"c{(i+1)%1000}"]
        if near(out,tgt)>0.9: ok+=1
    print(f"  抽查10条正确{ok}/10 (d=1024足够容量)")
    print("  容量规律：干净叠加需 事实数≲维度；超容量需稀疏路由(MoE选8)——35B正是海量维度+稀疏路由解决")
    np.savez(r"C:\权重研究\primitives_complete\psi_compiled_weights.npz", fused=W, **{f"ffn_{k}":v for k,v in w["ffn"].items()})
    print("\n编译权重已存 psi_compiled_weights.npz（可装成熟架构）")
    print("=> 手写能力规格→编译器自动生成权重→零训练有能力。量靠编译器解决。")