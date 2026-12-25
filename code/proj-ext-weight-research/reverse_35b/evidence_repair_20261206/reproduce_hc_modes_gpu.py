import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch_directml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tmp_psi")]
from analyze_activations import Snapshot
from psi_lang_compiler import compile_hc_control_modes
from psi_lang_program import PsiProgram

warnings.filterwarnings("error", message=".*fall back.*")
DEVICE = torch_directml.device()
if DEVICE.type == "cpu":
    raise RuntimeError("GPU required")


def gpu(data):
    return torch.tensor(np.array(data, copy=True), dtype=torch.float32, device=DEVICE)


def read_one(snapshot, name):
    matches = snapshot.matches(name)
    if len(matches) != 1:
        raise ValueError(f"{snapshot.directory.name}: {len(matches)} tensors named {name}")
    return gpu(snapshot.read(matches[0]))


def rms_streams(states):
    return states * (states.square().mean(dim=-1, keepdim=True) + 1e-6).rsqrt()


def modes(x):
    a, b, c, d = (x[:, i, :] for i in range(4))
    ab, cd = a + b, c + d
    a_b, c_d = a - b, c - d
    return torch.cat((ab + cd, ab - cd, a_b + c_d, a_b - c_d), dim=1) * 0.25


def mix(unit, gates, gain):
    return ((unit * gain).reshape_as(gates).mul(gates.sigmoid())).reshape(unit.shape).mean(dim=1)


def maximum(x, y):
    return float((x - y).abs().max().item())


def route_sets(x, gate):
    ids = (x @ gate.T).topk(8, dim=1).indices.cpu().tolist()
    return [set(row) for row in ids]


def run_layers(program, snapshot, width):
    sys.path.insert(0, r"C:\aimodels\llama.cpp\gguf-py")
    from gguf import GGUFReader
    gguf = GGUFReader(r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
    weight_types = {tensor.name: tensor.tensor_type.name for tensor in gguf.tensors if "hc_ffn" in tensor.name}

    def q8_activation(value):
        tiles = value.reshape(-1, 32)
        scale = tiles.abs().amax(1, keepdim=True) / 127
        safe = torch.where(scale > 0, scale, torch.ones_like(scale))
        return ((tiles / safe).round() * scale.to(torch.float16).to(torch.float32)).reshape_as(value)

    result = []
    for block in program.iter_layers():
        layer, weights = block["layer"], block["weights"]
        mixed_row, topk_row, _ = snapshot.ffn_input(layer)
        comp_rows = [row for row in snapshot.matches(f"hc_combine-{layer}") if row["idx"] < mixed_row["idx"]]
        if len(comp_rows) != 1:
            raise ValueError(f"Layer {layer}: cannot identify the FFN residual input")
        pre = gpu(snapshot.read(comp_rows[0])).reshape(-1, 4, width)
        post = read_one(snapshot, f"l_last-{layer}").reshape_as(pre)
        delta = read_one(snapshot, f"ffn_out-{layer}").reshape(-1, width)
        original_mixed = gpu(snapshot.read(mixed_row)).reshape(-1, width)
        routed = snapshot.read(topk_row).reshape(-1, 8)
        expected_sets = [set(map(int, row)) for row in routed.tolist()]
        gain = gpu(weights["hc_ffn_norm_weight"]).reshape(4, width)
        control = gpu(weights["hc_ffn_down_inject_weight"])
        up = gpu(weights["hc_ffn_up_weight"])
        router = gpu(weights["ffn_gate_inp_weight"])
        ux = rms_streams(pre)
        mean = pre.mean(1, keepdim=True).expand_as(pre)
        raw = (ux * gain).reshape(-1, 4 * width) @ control.T * 0.25
        rewritten = modes(ux) @ compile_hc_control_modes(control, gain.flatten()).T
        gate = F.silu(rewritten[:, :-4]) @ up.T
        decoded = mix(ux, gate, gain)
        uniform = rms_streams(mean)
        uniform_gate = F.silu(((uniform * gain).reshape(-1, 4 * width) @ control.T * 0.25)[:, :-4]) @ up.T
        routed_mix = route_sets(decoded, router)
        routed_mean = route_sets(mix(uniform, uniform_gate, gain), router)
        raw_alpha = 2 * rewritten[:, -4:].sigmoid()
        output = pre + raw_alpha.unsqueeze(-1) * delta.unsqueeze(1)
        captured_norm = [row for row in snapshot.matches(f"hc_norm-{layer}") if comp_rows[0]["idx"] < row["idx"] < mixed_row["idx"]]
        captured_gate = [row for row in snapshot.matches(f"hc_gate-{layer}") if comp_rows[0]["idx"] < row["idx"] < mixed_row["idx"]]
        norm_ref = gpu(snapshot.read(captured_norm[0])).reshape(-1, 4, width)
        gate_ref = gpu(snapshot.read(captured_gate[0])).reshape(-1, 4 * width)
        mix_ref = (norm_ref * gate_ref.reshape_as(norm_ref).sigmoid()).mean(1)
        after = modes(post)
        before = modes(pre)
        alpha_modes = modes(raw_alpha.unsqueeze(-1)).unsqueeze(-1)
        expected_after = before + (alpha_modes * delta.unsqueeze(1)).reshape(-1, 4 * width)
        captured_xn = norm_ref.reshape(-1, 4 * width)
        q8_control = q8_activation(captured_xn) @ control.T * 0.25
        q8_gate_down = F.silu(q8_control[:, :-4]) @ up.T
        q8_gate_both = q8_activation(F.silu(q8_control[:, :-4])) @ up.T
        q8_gate_up = q8_activation(F.silu(raw[:, :-4])) @ up.T
        q8_errors = {"none": maximum(gate, gate_ref), "down": maximum(q8_gate_down, gate_ref),
                     "up": maximum(q8_gate_up, gate_ref), "both": maximum(q8_gate_both, gate_ref)}
        best_path = min(q8_errors, key=q8_errors.get)
        q8_best_gate = {"none": gate, "down": q8_gate_down, "up": q8_gate_up, "both": q8_gate_both}[best_path]
        result.append({
            "source_types": {name: dtype for name, dtype in weight_types.items() if name.startswith(f"blk.{layer}.")},
            "candidate_activation_q8_errors": q8_errors,
            "best_candidate": best_path,
            "best_candidate_router_exact": sum(a == b for a, b in zip(route_sets(mix(ux, q8_best_gate, gain), router), expected_sets)),
            "norm_input_max_error": maximum(ux * gain, norm_ref),
            "gate_max_error": maximum(gate, gate_ref),
            "captured_norm_gate_mix_max_error": maximum(mix_ref, original_mixed),
            "captured_norm_gate_router_exact": sum(a == b for a, b in zip(route_sets(mix_ref, router), expected_sets)),
            "layer": layer,
            "tokens": len(pre),
            "control_error": maximum(raw, rewritten),
            "mixed_error_to_dump": maximum(decoded, original_mixed),
            "scatter_error_to_dump": maximum(output, post),
            "mode_update_error_to_dump": maximum(expected_after, after),
            "compiled_router_exact": sum(a == b for a, b in zip(routed_mix, expected_sets)),
            "uniform_router_exact": sum(a == b for a, b in zip(routed_mean, expected_sets)),
            "uniform_shared_experts": sum(len(a & b) for a, b in zip(routed_mean, expected_sets)),
        })
    return result


def run_head(program, snapshots, width):
    io = program.load_io()
    gain = gpu(io["output_hc_norm_weight"]).reshape(4, width)
    down = gpu(io["output_hc_down_weight"])
    up = gpu(io["output_hc_up_weight"])
    raw = torch.cat([read_one(s, "l_last-39").reshape(1, 4, width) for s in snapshots], dim=0)
    original_gate = torch.cat([read_one(s, "hc_gate").reshape(1, 4 * width) for s in snapshots], dim=0)
    original_logits = torch.cat([read_one(s, "result_output").reshape(1, -1) for s in snapshots], dim=0)
    ux = rms_streams(raw)
    uniform = rms_streams(raw.mean(1, keepdim=True).expand_as(raw))
    control = compile_hc_control_modes(down, gain.flatten())
    full_gate = F.silu(modes(ux) @ control.T) @ up.T
    uniform_gate = F.silu(modes(uniform) @ control.T) @ up.T
    features = torch.cat((mix(ux, full_gate, gain), mix(uniform, uniform_gate, gain),
                          mix(ux, uniform_gate, gain), mix(uniform, full_gate, gain)), dim=0)
    weight = io["output_weight"]
    if weight.shape != (original_logits.shape[1], width):
        raise ValueError(f"Unexpected output tensor shape: {weight.shape}")
    tiles = []
    for start in range(0, len(weight), 8192):
        tiles.append(features @ gpu(weight[start:start + 8192]).T)
    predicted, all_uniform, uniform_control, uniform_payload = torch.cat(tiles, dim=1).chunk(4, dim=0)
    ref_cpu, pred_cpu = original_logits.cpu(), predicted.cpu()
    report = []
    for idx, snapshot in enumerate(snapshots):
        baseline = int(ref_cpu[idx].argmax())
        logits_cpu = [values[idx].cpu() for values in (all_uniform, uniform_control, uniform_payload)]
        report.append({
            "capture": str(snapshot.directory.relative_to(ROOT)),
            "manifest_sha256": snapshot.report()["manifest_sha256"],
            "head_gate_max_error": maximum(full_gate[idx], original_gate[idx]),
            "head_mixed_max_error": maximum(features[idx], read_one(snapshot, "result_norm").reshape(width))
                                    if snapshot.matches("result_norm") else None,
            "logit_max_error": maximum(predicted[idx], original_logits[idx]),
            "logit_rms_error": float((predicted[idx] - original_logits[idx]).square().mean().sqrt().item()),
            "reference_top1": baseline,
            "compiled_top1": int(pred_cpu[idx].argmax()),
            "uniform_both_top1": int(logits_cpu[0].argmax()),
            "uniform_controller_top1": int(logits_cpu[1].argmax()),
            "uniform_payload_top1": int(logits_cpu[2].argmax()),
            "uniform_both_logit_rms_delta": float((all_uniform[idx] - predicted[idx]).square().mean().sqrt().item()),
        })
    return report


def run_native_scatter(program, snapshot):
    sys.path.insert(0, r"D:\研究\life")
    from life.model.config import S1
    from life.model.memory import PKMemory
    from psi_lang_compiler import compile_pkm_hc_scatter

    width, rank = S1.d, S1.d // 8
    slots = torch.arange(width, device=DEVICE)
    basis = (slots[:, None] == slots[None, :]).float()
    mode_signs = gpu([[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]]) / 4
    write = torch.cat([signs[:, None, None] * basis[:rank, :rank] for signs in mode_signs], dim=1)
    write = torch.cat((write, write.new_zeros(4, width - 4 * rank, rank)), dim=1)
    start = 4 * rank
    selector_bias = 32
    query_energy = selector_bias ** 2 + 4
    compiled = compile_pkm_hc_scatter(S1, basis[start], basis[start+1:start+5],
                                      basis[start+5:start+7], basis[start+7:start+7+rank], write,
                                      query_energy=query_energy)
    left, right, cell_values = compiled["values"]
    values = basis.new_zeros(S1.pkm_sub, S1.pkm_sub, width)
    values[left, right] = cell_values
    table = torch.nn.Embedding(S1.pkm_sub ** 2, width, _weight=values.view(-1, width))
    with torch.device(DEVICE):
        pkm = PKMemory(S1, table).eval()
    pkm.load_state_dict(compiled["parameters"], strict=True)

    def project(x):
        return x.reshape(*x.shape[:-1], rank, -1).sum(-1) / (program.source_width / rank) ** 0.5

    controls, payloads, before, after = [], [], [], []
    for block in program.iter_layers():
        layer, weights = block["layer"], block["weights"]
        ffn_input, _, _ = snapshot.ffn_input(layer)
        hc_norm, = [row for row in snapshot.matches(f"hc_norm-{layer}")
                    if row["idx"] < ffn_input["idx"]][-1:]
        control = gpu(weights["hc_ffn_down_inject_weight"][-4:])
        xn = gpu(snapshot.read(hc_norm)).reshape(-1, 4 * program.source_width)
        controls.append((xn @ control.T) * 0.25)
        payloads.append(project(read_one(snapshot, f"ffn_out-{layer}").reshape(-1, program.source_width)))
        pre = read_one(snapshot, f"hc_combine-{layer}").reshape(-1, 4, program.source_width)
        post = read_one(snapshot, f"l_last-{layer}").reshape_as(pre)
        before.append(modes(project(pre)))
        after.append(modes(project(post)))
    gates, values, base, actual = map(torch.cat, (controls, payloads, before, after))
    z = basis.new_zeros(len(gates), width)
    z[:, :start] = base
    z[:, start] = selector_bias
    z[:, start+1:start+5] = gates
    residual_energy = query_energy - selector_bias ** 2 - (gates.reshape(-1, 2, 2) / 16).square().sum(-1)
    gate_l1_max = gates.abs().sum(-1).max().item()
    if residual_energy.min().item() <= 0 or gate_l1_max >= 16 * selector_bias:
        raise ValueError(f"Injection outside chart: gate L1 {gate_l1_max}, remaining energy {residual_energy.min().item()}")
    z[:, start+5:start+7] = residual_energy.sqrt()
    z[:, start+7:start+7+rank] = values
    expected = ((2 * gates.sigmoid() @ mode_signs.T).unsqueeze(-1) * values.unsqueeze(1)).reshape(-1, start)
    delta = pkm(z.unsqueeze(0)).squeeze(0)[:, :start]
    next_state = z[:, :start] + delta
    addresses, probabilities, _ = pkm.lookup(z)
    left_ids, right_ids = addresses // S1.pkm_sub, addresses % S1.pkm_sub
    active = (left_ids >= left.start) & (left_ids < left.stop) & (right_ids >= right.start) & (right_ids < right.stop)
    bits_l, bits_r = (left_ids - left.start) % 4, right_ids - right.start
    bits = torch.stack((bits_l // 2, bits_l % 2, bits_r // 2, bits_r % 2), dim=-1)
    marginals = (bits * probabilities.unsqueeze(-1)).sum(2).mean(1)
    q = pkm.qn(pkm.wq(z[:1]).view(1, pkm.H, 2, pkm.dq // 2))
    s1 = torch.einsum("bhd,hnd->bhn", q[:, :, 0], pkm._kn(pkm.k1)) * pkm.dq ** -0.5
    s2 = torch.einsum("bhd,hnd->bhn", q[:, :, 1], pkm._kn(pkm.k2)) * pkm.dq ** -0.5
    v1, i1 = s1.topk(pkm.k, dim=2)
    v2, i2 = s2.topk(pkm.k, dim=2)
    _, indices = (v1[..., :, None] + v2[..., None, :]).flatten(2).topk(pkm.k, dim=2)
    rows, cols = indices // pkm.k, indices % pkm.k
    positive_axes = i1.gather(2, rows) * pkm.n + i2.gather(2, cols)
    gathered_logits = v1.gather(2, rows) + v2.gather(2, cols)
    target_logits = (bits[0:1] * gates[0:1, None, None, :]).sum(-1)
    centered = lambda a: a - a[..., :1]
    direct_probabilities = gathered_logits.softmax(dim=2)
    report = {"device": str(DEVICE),
            "first_gate_logits": gates[0].cpu().tolist(),
            "first_score_error": maximum(centered(gathered_logits), centered(target_logits)),
            "first_prob_error": maximum(probabilities[:1], direct_probabilities),
            "first_marginal": marginals[0].cpu().tolist(),
            "first_marginal_positive_axis": (bits[0:1] * direct_probabilities.unsqueeze(-1)).sum(2).mean(1)[0].cpu().tolist(),
            "first_left_keys": i1[0, 0].cpu().tolist(), "first_right_keys": i2[0, 0].cpu().tolist(),
            "first_product_topk": indices[0, 0].cpu().tolist(),
            "first_native_addresses": addresses[0, 0].cpu().tolist(),
            "first_positive_axis_addresses": positive_axes[0, 0].cpu().tolist(),
            "valid_cell_fraction": active.float().mean().item(),
            "marginal_max_error": maximum(marginals, gates.sigmoid()),
            "native_delta_abs_max": delta.abs().max().item(),
            "reference_delta_abs_max": expected.abs().max().item(), "source_manifest_sha256": snapshot.report()["manifest_sha256"],
            "tokens": len(gates), "payload_rank": rank,
            "native_delta_max_error": maximum(delta, expected),
            "native_update_max_error": maximum(next_state, base + expected),
            "source_projected_update_max_error": maximum(next_state, actual),
            "source_reference_update_max_error": maximum(base + expected, actual),
            "assembled_chart_inputs": True,
            "native_full_model_verified": False}
    return report


def run_coupled_read_scatter(program, snapshot):
    sys.path.insert(0, r"D:\研究\life")
    from life.model.config import S1
    from life.model.memory import PKMemory
    from psi_lang_compiler import compile_pkm_hc_read, compile_pkm_hc_scatter

    rank = S1.d // 8
    state_end = 4 * rank
    reference_slot = state_end
    gate_slots = list(range(state_end + 1, state_end + 5))
    stream_slots = [list(range(state_end + 5 + 5 * stream, state_end + 10 + 5 * stream)) for stream in range(4)]
    payload_slots = slice(state_end + 25, state_end + 25 + rank)
    axes = torch.arange(S1.d, device=DEVICE)
    basis = (axes[:, None] == axes[None, :]).float()
    signs = gpu([[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]]) / 4
    write = (signs.T[:, :, None, None] * basis[:rank, :rank]).reshape(4, state_end, rank)
    write = F.pad(write, (0, 0, 0, S1.d - state_end))
    source_width = program.source_width
    reference_value = 16384.0
    selector, completion, temperature = 8.0, 128.0, 0.0625

    def project(value):
        return value.reshape(*value.shape[:-1], rank, -1).sum(-1) / (source_width / rank) ** 0.5

    source_states, packed_controls, payloads, targets, captured_controls = [], [], [], [], []
    for block in program.iter_layers():
        layer, weights = block["layer"], block["weights"]
        ffn_input, _, _ = snapshot.ffn_input(layer)
        hc_norm, = [row for row in snapshot.matches(f"hc_norm-{layer}") if row["idx"] < ffn_input["idx"]][-1:]
        state = read_one(snapshot, f"hc_combine-{layer}").reshape(-1, 4, source_width)
        control = gpu(weights["hc_ffn_down_inject_weight"][-4:]) * 0.25
        gain = gpu(weights["hc_ffn_norm_weight"]).reshape(1, 4, source_width)
        source_states.append(state)
        packed_controls.append((control.reshape(4, 4, source_width) * gain).transpose(0, 1))
        payloads.append(project(read_one(snapshot, f"ffn_out-{layer}").reshape(-1, source_width)))
        targets.append(modes(project(read_one(snapshot, f"l_last-{layer}").reshape_as(state))))
        captured_controls.append(gpu(snapshot.read(hc_norm)).reshape(-1, 4 * source_width) @ control.T)

    control_maps = torch.stack(packed_controls)
    eta = 2 * control_maps.square().sum(dim=(2, 3)).sqrt().max().item()
    packed_states, expected_gates = [], []
    for state, control in zip(source_states, packed_controls):
        packed = ((state.unsqueeze(2) * control).sum(3)) / eta
        energy = state.square().sum(2, keepdim=True) + 1e-6 * source_width
        remaining = (energy - packed.square().sum(2, keepdim=True)).sqrt()
        packed_states.append(torch.cat((packed, remaining), dim=2))
        expected_gates.append((packed * (eta * source_width ** 0.5) * energy.rsqrt()).sum(1))
    packed = torch.cat(packed_states)
    gates, payload, actual, captured = map(torch.cat, (expected_gates, payloads, targets, captured_controls))
    base = modes(project(torch.cat(source_states)))
    state = basis.new_zeros(len(gates), S1.d)
    state[:, :state_end] = base
    state[:, reference_slot] = reference_value
    state[:, stream_slots[0][0]:payload_slots.start] = packed.flatten(1)
    state[:, payload_slots] = payload

    read = compile_pkm_hc_read(S1, basis, stream_slots, gate_slots, reference_slot,
                               reference_value=reference_value, control_scale=eta * source_width ** 0.5,
                               temperature=temperature, bank_start=16)
    scatter = compile_pkm_hc_scatter(S1, basis[reference_slot] * (selector / reference_value),
                                     basis[gate_slots[0]:gate_slots[-1] + 1],
                                     basis[reference_slot].expand(2, -1) * (completion / reference_value),
                                     basis[payload_slots], write,
                                     query_energy=selector ** 2 + completion ** 2)
    value_grid = basis.new_zeros(S1.pkm_sub, S1.pkm_sub, S1.d)
    for left, right, value in read["values"] + [scatter["values"]]:
        value_grid[left, right] = value
    values = torch.nn.Embedding(S1.pkm_sub ** 2, S1.d, _weight=value_grid.flatten(0, 1))
    with torch.device(DEVICE):
        first, second = [PKMemory(S1, values).eval() for _ in range(2)]
        norm = torch.nn.RMSNorm(S1.d)
    first.load_state_dict(read["parameters"], strict=True)
    second.load_state_dict(scatter["parameters"], strict=True)
    norm.weight.fill_((reference_value ** 2 / S1.d + torch.finfo(state.dtype).eps) ** 0.5)

    middle, after = [], []
    for batch in state.split(32):
        read_state = batch + first(norm(batch).unsqueeze(0)).squeeze(0)
        written_state = read_state + second(norm(read_state).unsqueeze(0)).squeeze(0)
        middle.append(read_state)
        after.append(written_state)
    middle, after = torch.cat(middle), torch.cat(after)
    native_gates = middle[:, gate_slots[0]:gate_slots[-1] + 1]
    native_delta = after[:, :state_end] - base
    expected_delta = ((2 * gates.sigmoid() @ signs.T).unsqueeze(-1) * payload.unsqueeze(1)).flatten(1)
    expected_from_native_gates = ((2 * native_gates.sigmoid() @ signs.T).unsqueeze(-1) * payload.unsqueeze(1)).flatten(1)
    scores, _, _ = first.lookup(norm(state))
    left, right = scores // S1.pkm_sub, scores % S1.pkm_sub
    good_per_head = []
    for head, (left_bank, right_bank, _) in enumerate(read["values"]):
        valid = ((left[:, head] >= left_bank.start) & (left[:, head] < left_bank.stop)
                 & (right[:, head] >= right_bank.start) & (right[:, head] < right_bank.stop))
        good_per_head.append(valid.sum(1))
    valid_counts = torch.stack(good_per_head)
    return {
        "device": str(DEVICE), "positions": len(gates), "layers": program.n_layers, "payload_rank": rank,
        "source_manifest_sha256": snapshot.report()["manifest_sha256"], "control_scale": eta,
        "query_temperature": temperature, "reference_value": reference_value,
        "packed_energy_ratio_max": (state[:, :state_end].square().sum(1).add(packed.square().sum((1, 2)))
                                    .add(payload.square().sum(1)) / reference_value ** 2).max().item(),
        "all_25_valid_read_cells_fraction": (valid_counts == 25).float().mean().item(),
        "valid_counts_by_head": valid_counts[:, :8].cpu().tolist(),
        "first_packed_streams": packed[0].cpu().tolist(),
        "first_residual_streams": state[0].cpu()[stream_slots[0][0]:payload_slots.start].view(4, 5).tolist(),
        "first_raw_query": first.wq(norm(state[:1])).view(4, -1)[:, :5].cpu().tolist(),
        "query_rows_nonzero": first.wq.weight.view(4, S1.pkm_dq // 2, S1.d)[:, :5].abs().sum(2).cpu().tolist(),
        "first_reference_gate": gates[0].cpu().tolist(), "first_native_gate": native_gates[0].cpu().tolist(),
        "gate_reference_abs_max": gates.abs().max().item(),
        "native_gate_max_error_vs_fp32_recompute": maximum(native_gates, gates),
        "native_gate_rms_error_vs_fp32_recompute": (native_gates - gates).square().mean().sqrt().item(),
        "gate_reference_max_error_vs_dump_norm": maximum(gates, captured),
        "native_scatter_max_error_given_native_gates": maximum(native_delta, expected_from_native_gates),
        "composed_delta_max_error_vs_fp32_recompute": maximum(native_delta, expected_delta),
        "composed_state_max_error_vs_projected_source": maximum(after[:, :state_end], actual),
        "fp32_recompute_state_max_error_vs_projected_source": maximum(base + expected_delta, actual),
        "source_state_projection_and_payload_supplied": True,
        "native_gate_slots_initialized_to_zero": True,
        "native_full_model_verified": False,
    }


def run_router_handoff(program, snapshot):
    from psi_lang_compiler import compile_hc_router_basis

    width, rank = program.source_width, 64
    source_axes = torch.arange(width, device=DEVICE)
    group_axes = torch.arange(rank, device=DEVICE)
    seed = ((source_axes[:, None] // (width // rank)) == group_axes).float() / (width // rank) ** 0.5
    summary = []
    for block in program.iter_layers():
        layer, weights = block["layer"], block["weights"]
        if layer == 0:
            continue
        prior = read_one(snapshot, f"l_last-{layer - 1}").reshape(-1, 4, width)
        if snapshot.matches(f"ple_gated_value-{layer}"):
            gated = read_one(snapshot, f"ple_gated_value-{layer}").reshape_as(prior)
            conv = read_one(snapshot, f"ple_conv_out-{layer}").reshape_as(prior)
            prior = prior + (gated + conv)
        mix_name = "attn_output" if block["sequence_kind"] == "attention" else "linear_attn_out"
        payload = read_one(snapshot, f"{mix_name}-{layer}").reshape(-1, width)
        target = read_one(snapshot, f"hc_combine-{layer}").reshape(-1, 4, width)
        if layer == program.n_layers - 1 and len(target) == 1:
            prior, payload = prior[-1:], payload[-1:]
        if len(prior) != len(payload) or len(prior) != len(target):
            raise ValueError(f"Layer {layer}: sequence output token axes disagree")

        write_gain = gpu(weights["hc_attn_norm_weight"]).reshape(4, width)
        write_control = gpu(weights["hc_attn_down_inject_weight"][-4:]) * 0.25
        write_control = write_control.reshape(4, 4, width) * write_gain
        read_gain = gpu(weights["hc_ffn_norm_weight"]).reshape(4, width)
        read_control = gpu(weights["hc_ffn_down_inject_weight"][:-4]) * 0.25
        read_up = gpu(weights["hc_ffn_up_weight"])
        router = gpu(weights["ffn_gate_inp_weight"])
        basis = compile_hc_router_basis(write_control, read_control, read_gain, router, seed)
        identity = (group_axes[:, None] == group_axes[None, :]).to(basis.dtype)
        ortho_error = maximum(basis.T @ basis, identity)
        if not 0 <= ortho_error <= 1e-3:
            raise ValueError(f"Layer {layer}: basis orthogonality error {ortho_error}")

        def write_gates(value, inv_denominator, control):
            return (value * inv_denominator).flatten(1) @ control.T

        def read_gate(normalized):
            lo = F.silu(normalized.flatten(1) @ read_control.T)
            return (lo @ read_up.T).reshape_as(normalized).sigmoid()

        def router_scores(normalized, gate):
            return (normalized * gate).mean(1) @ router.T

        pre_inv_rms = (prior.square().mean(2, keepdim=True) + 1e-6).rsqrt()
        original_gates = write_gates(prior, pre_inv_rms, write_control.reshape(4, -1))
        full = prior + 2 * original_gates.sigmoid().unsqueeze(-1) * payload.unsqueeze(1)
        full_inv_rms = (full.square().mean(2, keepdim=True) + 1e-6).rsqrt()
        projected_prior = prior @ basis
        projected_payload = payload @ basis
        missing_energy = prior.square().sum(2, keepdim=True) - projected_prior.square().sum(2, keepdim=True)
        projected_control = write_control @ basis
        projected_gates = write_gates(projected_prior, pre_inv_rms, projected_control.reshape(4, -1))
        step = projected_prior + 2 * projected_gates.sigmoid().unsqueeze(-1) * projected_payload.unsqueeze(1)
        step_energy = (step.square().sum(2, keepdim=True) + missing_energy) / width
        step_inv_rms = (step_energy + 1e-6).rsqrt()
        lifted = step @ basis.T
        true_normalized = full * full_inv_rms * read_gain
        projected_normalized = ((full @ basis) @ basis.T) * full_inv_rms * read_gain
        projection_only_gate = read_gate(projected_normalized)
        full_gate = read_gate(true_normalized)
        true_writes_with_projected_gate = (prior + 2 * projected_gates.sigmoid().unsqueeze(-1) * payload.unsqueeze(1))
        write_gate_only_normalized = rms_streams(true_writes_with_projected_gate) * read_gain
        oracle_energy_normalized = lifted * full_inv_rms * read_gain
        carried_energy_normalized = lifted * step_inv_rms * read_gain
        native_sets = snapshot.read(snapshot.ffn_input(layer)[1]).reshape(-1, 8)
        expected = [set(map(int, row)) for row in native_sets.tolist()]
        dump_normalized = rms_streams(target) * read_gain
        full_scores = router_scores(true_normalized, full_gate)
        variants = {
            "dump_state_fp32": router_scores(dump_normalized, read_gate(dump_normalized)),
            "full_handoff_fp32": full_scores,
            "projected_gate_only": router_scores(true_normalized, projection_only_gate),
            "projected_content_only": router_scores(projected_normalized, full_gate),
            "projected_gate_and_content": router_scores(projected_normalized, projection_only_gate),
            "projected_write_gate_only": router_scores(write_gate_only_normalized, read_gate(write_gate_only_normalized)),
            "compressed_oracle_rms": router_scores(oracle_energy_normalized, read_gate(oracle_energy_normalized)),
            "compressed_carried_energy": router_scores(carried_energy_normalized, read_gate(carried_energy_normalized)),
        }
        reference = [set(row) for row in full_scores.topk(8, dim=1).indices.cpu().tolist()]
        metrics = {}
        for name, scores in variants.items():
            chosen = [set(row) for row in scores.topk(8, dim=1).indices.cpu().tolist()]
            metrics[name] = {
                "exact_vs_dump": sum(a == b for a, b in zip(chosen, expected)),
                "shared_vs_dump": sum(len(a & b) for a, b in zip(chosen, expected)),
                "exact_vs_full_fp32": sum(a == b for a, b in zip(chosen, reference)),
                "shared_vs_full_fp32": sum(len(a & b) for a, b in zip(chosen, reference)),
                "score_max_error_vs_full_fp32": maximum(scores, full_scores),
            }
        summary.append({"layer": layer, "sequence_kind": block["sequence_kind"], "positions": len(target),
                        "ortho_error": ortho_error, "full_handoff_max_error": maximum(full, target),
                        "write_gate_max_error": maximum(projected_gates, original_gates),
                        "carried_inv_rms_relative_max_error": (step_inv_rms / full_inv_rms - 1).abs().max().item(),
                        "router": metrics})
    names = summary[0]["router"]
    totals = {name: {key: (max if key.endswith("max_error_vs_full_fp32") else sum)(
        layer["router"][name][key] for layer in summary) for key in names[name]} for name in names}
    return {"device": str(DEVICE), "handoffs": len(summary), "positions": sum(row["positions"] for row in summary),
            "rank_per_stream": rank, "router_totals": totals,
            "source_manifest_sha256": snapshot.report()["manifest_sha256"],
            "basis_from_weights_only": True, "source_mixer_output_supplied": True,
            "compressed_route_evaluated_offline": True, "layers": summary}


def run_expert_handoff(program, snapshot):
    from psi_lang_compiler import compile_expert_boundary, compile_hc_expert_coordinates

    width = program.source_width
    projection_rank = 64
    axes = torch.arange(width, device=DEVICE)
    groups = torch.arange(projection_rank, device=DEVICE)
    content_read = ((axes[None, :] // (width // projection_rank)) == groups[:, None]).float()
    content_read /= (width // projection_rank) ** 0.5
    results = []

    def project_error(prediction, reference):
        diff = prediction - reference
        return {"relative_l2": (diff.square().sum() / reference.square().sum().clamp_min(1e-20)).sqrt().item(),
                "max_abs": diff.abs().max().item()}

    previous = None
    for block in program.iter_layers():
        if previous is None:
            previous = block
            continue
        layer, weights = previous["layer"], previous["weights"]
        next_weights = block["weights"]
        previous = block
        mixed_row, route_row, _ = snapshot.ffn_input(layer)
        state = read_one(snapshot, f"hc_combine-{layer}").reshape(-1, 4, width)
        normalized = rms_streams(state) * gpu(weights["hc_ffn_norm_weight"]).reshape(4, width)
        control = normalized.flatten(1) @ gpu(weights["hc_ffn_down_inject_weight"]).T * 0.25
        mix_gate = (F.silu(control[:, :-4]) @ gpu(weights["hc_ffn_up_weight"]).T).reshape_as(normalized).sigmoid()
        recomputed_mixed = (normalized * mix_gate).mean(1)
        mixed = gpu(snapshot.read(mixed_row)).reshape_as(recomputed_mixed)
        dumped_ids = snapshot.read(route_row).reshape(-1, 8).astype(np.int64).tolist()
        router = gpu(weights["ffn_gate_inp_weight"])
        shared_router = gpu(weights["ffn_gate_inp_shexp_weight"]).reshape(1, width)
        next_control = gpu(next_weights["hc_attn_down_inject_weight"][-4:]).reshape(4, 4, width) * 0.25
        next_gain = gpu(next_weights["hc_attn_norm_weight"]).reshape(4, width)
        next_control = (next_control * next_gain).transpose(0, 1)
        output_read = torch.cat((content_read, next_control.reshape(16, width)))
        banks = {"unweighted": [], "downstream_weighted": []}
        stride = 64
        for keys, suffix in (("exps", "exps_weight"), ("shared", "shexp_weight")):
            if keys == "exps":
                gate, up = [gpu(weights[f"ffn_{name}_{suffix}"][:, ::stride, :]).flatten(0, 1)
                            for name in ("gate", "up")]
                output = gpu(weights[f"ffn_down_{suffix}"][:, :, ::stride])
                downstream = (output_read @ output).square().sum(1).sqrt().flatten()
                bank_scale = 1.0
            else:
                gate, up = [gpu(weights[f"ffn_{name}_{suffix}"][::stride]) for name in ("gate", "up")]
                output = gpu(weights[f"ffn_down_{suffix}"][:, ::stride])
                downstream = (output_read @ output).square().sum(0).sqrt()
                bank_scale = program.n_experts ** -0.5
            gate_norm = gate.square().sum(1).sqrt()
            up_norm = up.square().sum(1).sqrt()
            importance = (downstream * gate_norm * up_norm).sqrt().unsqueeze(1)
            for rows, norms in ((gate, gate_norm), (up, up_norm)):
                weighted = rows * (importance / norms.unsqueeze(1).clamp_min(1e-20))
                banks["unweighted"].append(rows * bank_scale / rows.square().sum().sqrt())
                banks["downstream_weighted"].append(weighted * bank_scale / weighted.square().sum().sqrt())
        full_scores = mixed @ router.T
        relative = full_scores - full_scores[:, -1:]
        full_top = full_scores.topk(8, dim=1)
        full_probs = full_top.values.softmax(1)
        full_ids = full_top.indices.cpu().tolist()
        routes = {}
        for name, rows in banks.items():
            basis, route_map, shared_map = compile_hc_expert_coordinates(router, shared_router, torch.cat(rows),
                                                                         expert_rank=256)
            compact = mixed @ basis
            scores = F.pad(compact @ route_map.T, (0, 1))
            top = scores.topk(8, dim=1)
            routes[name] = (basis, compact, shared_map, scores, top, top.values.softmax(1))
        def evaluate_selected(inputs, top, programs):
            tokens, slots = top.indices.shape
            addresses = top.indices.cpu().numpy().reshape(-1)
            rows = inputs[:, None, :].expand(-1, slots, -1).contiguous().flatten(0, 1)
            updates = {name: [] for name in programs}
            for start in range(0, len(addresses), 8):
                end = min(start + 8, len(addresses))
                gate, up, down = [gpu(weights[f"ffn_{name}_exps_weight"][addresses[start:end]])
                                  for name in ("gate", "up", "down")]
                n, _, hidden_width = down.shape
                projected_down = (down.transpose(1, 2).contiguous().view(-1, width) @ output_read.T)
                projected_down = projected_down.view(n, hidden_width, -1).transpose(1, 2).contiguous()
                for name, (basis, compact) in programs.items():
                    if basis is None:
                        gate_map, up_map = gate, up
                        current = rows[start:end]
                    else:
                        gate_map = (gate.flatten(0, 1) @ basis).view(n, hidden_width, -1)
                        up_map = (up.flatten(0, 1) @ basis).view_as(gate_map)
                        current = compact[start:end]
                    current = current.unsqueeze(2).contiguous()
                    hidden = F.silu(torch.bmm(gate_map, current)) * torch.bmm(up_map, current)
                    updates[name].append(torch.bmm(projected_down, hidden).squeeze(2))
            return {name: torch.cat(parts).view(tokens, slots, -1) for name, parts in updates.items()}

        programs = {"full": (None, None)}
        shared_routes, other_routes = {}, {}
        for name, (basis, compact, _, scores, top, _) in routes.items():
            if all(set(a) == set(b) for a, b in zip(full_ids, top.indices.cpu().tolist())):
                programs[name] = (basis, compact[:, None, :].expand(-1, 8, -1).contiguous().flatten(0, 1))
                shared_routes[name] = scores.gather(1, full_top.indices).softmax(1)
            else:
                other_routes[name] = (basis, compact, top)
        evaluated = evaluate_selected(mixed, full_top, programs)
        out_full = (evaluated.pop("full") * full_probs.unsqueeze(2)).sum(1)
        outputs = {name: (evaluated[name] * probs.unsqueeze(2)).sum(1) for name, probs in shared_routes.items()}
        for name, (basis, compact, top) in other_routes.items():
            expanded = compact[:, None, :].expand(-1, 8, -1).contiguous().flatten(0, 1)
            parts = evaluate_selected(mixed, top, {name: (basis, expanded)})[name]
            outputs[name] = (parts * top.values.softmax(1).unsqueeze(2)).sum(1)
        gate, up, down = [gpu(weights[f"ffn_{name}_shexp_weight"]) for name in ("gate", "up", "down")]
        projected_down = output_read @ down
        out_full = out_full + ((F.silu(mixed @ gate.T) * (mixed @ up.T)) @ projected_down.T) * (mixed @ shared_router.T).sigmoid()
        for name, (basis, compact, shared_map, _, _, _) in routes.items():
            compact_gate, compact_up, _ = compile_expert_boundary(gate, up, down, basis, output_read)
            hidden = F.silu(compact @ compact_gate.T) * (compact @ compact_up.T)
            outputs[name] = outputs[name] + (hidden @ projected_down.T) * (compact @ shared_map.T).sigmoid()
        source_output = read_one(snapshot, f"ffn_out-{layer}").reshape_as(mixed) @ output_read.T
        dumped_next = read_one(snapshot, f"l_last-{layer}").reshape_as(state)
        alpha = 2 * control[:, -4:].sigmoid().unsqueeze(-1)
        next_reads = next_control.transpose(1, 2)
        next_base = (state.transpose(0, 1) @ next_reads).transpose(0, 1)
        next_full = next_base + alpha * out_full[:, projection_rank:].reshape(-1, 4, 4)
        next_dump = (dumped_next.transpose(0, 1) @ next_reads).transpose(0, 1)
        margin = full_scores.topk(9, dim=1).values
        variants = {}
        for name, (basis, _, _, scores, top, _) in routes.items():
            compact_out = outputs[name]
            next_compact = next_base + alpha * compact_out[:, projection_rank:].reshape(-1, 4, 4)
            max_row_error = (scores - relative).abs().amax(1)
            variants[name] = {
                "basis_orthogonality_max_error": maximum(basis.T @ basis, (axes[:512, None] == axes[None, :512]).float()),
                "relative_route_score_max_error": max_row_error.max().item(),
                "route_margin_certified": (2 * max_row_error < margin[:, 7] - margin[:, 8]).sum().item(),
                "route_exact_vs_fp32": sum(set(a) == set(b) for a, b in zip(full_ids, top.indices.cpu().tolist())),
                "compact_output_vs_full": project_error(compact_out, out_full),
                "compact_content_vs_full": project_error(compact_out[:, :projection_rank], out_full[:, :projection_rank]),
                "compact_next_control_increment_vs_full": project_error(compact_out[:, projection_rank:], out_full[:, projection_rank:]),
                "compact_next_control_state_vs_full": project_error(next_compact, next_full),
            }
        results.append({"layer": layer, "positions": len(mixed),
                        "source_hc_mix_max_error_vs_dump": maximum(recomputed_mixed, mixed),
                        "full_route_exact_vs_dump": sum(set(a) == set(b) for a, b in zip(full_ids, dumped_ids)),
                        "full_output_vs_dump": project_error(out_full, source_output),
                        "full_next_control_state_vs_dump": project_error(next_full, next_dump), "variants": variants})
    variant_summary = {}
    for name in results[0]["variants"]:
        rows = [result["variants"][name] for result in results]
        variant_summary[name] = {
            "route_exact_vs_fp32": sum(row["route_exact_vs_fp32"] for row in rows),
            "route_margin_certified": sum(row["route_margin_certified"] for row in rows),
            "relative_route_score_max_error": max(row["relative_route_score_max_error"] for row in rows),
            "median_layer_relative_l2": {key: float(np.median([row[key]["relative_l2"] for row in rows]))
                                         for key, value in rows[0].items() if isinstance(value, dict)},
        }
    return {"device": str(DEVICE), "source_manifest_sha256": snapshot.report()["manifest_sha256"],
            "positions": sum(row["positions"] for row in results), "layers_evaluated": len(results),
            "coordinates": 512, "full_route_exact_vs_dump": sum(row["full_route_exact_vs_dump"] for row in results),
            "full_output_vs_dump_median_layer_relative_l2": float(np.median([row["full_output_vs_dump"]["relative_l2"] for row in results])),
            "variants": variant_summary, "source_hc_mixed_input_supplied": True, "source_pre_ffn_four_streams_supplied": True,
            "native_life_forward_verified": False, "layers": results}


def run_expert_calibration(program, snapshot):
    from psi_lang_compiler import compile_expert_channel_tiles

    def relative(pred, ref):
        return ((pred - ref).square().sum() / ref.square().sum().clamp_min(1e-20)).sqrt().item()

    width, tile = program.source_width, 64
    axes = torch.arange(width, device=DEVICE)
    content_read = ((axes[None, :] // (width // 64)) == axes[:64, None]).float() / (width // 64) ** 0.5

    def tiled_projection(gate, up, output, current, output_read):
        read, emit = compile_expert_channel_tiles(gate, up, output, output_read, tile_channels=tile)
        count, tiles = read.shape[:2]
        packed_inputs = current[:, None, :, None].expand(-1, tiles, -1, -1).contiguous().flatten(0, 1)
        paired = torch.bmm(read.flatten(0, 1), packed_inputs)
        gated, linear = paired.split(tile, dim=1)
        return torch.bmm(emit.flatten(0, 1), F.silu(gated) * linear).view(count, tiles, -1).sum(1)

    reports = []
    for block in program.iter_layers():
        layer, weights = block["layer"], block["weights"]
        if layer + 1 < program.n_layers:
            prefix = f"blk_{layer + 1}_hc_attn_"
            down_next = gpu(program.tensor(prefix + "down_inject_weight")[-4:]).reshape(4, 4, width)
            gain_next = gpu(program.tensor(prefix + "norm_weight")).reshape(4, width)
            consumer = (down_next * gain_next).reshape(16, width) * 0.25
        else:
            down_head = gpu(program.tensor("output_hc_down_weight")[:4]).reshape(4, 4, width)
            gain_head = gpu(program.tensor("output_hc_norm_weight")).reshape(4, width)
            consumer = (down_head * gain_head).reshape(16, width) * 0.25
        output_read = torch.cat((content_read, consumer))
        mixed_row, ids_row, probs_row = snapshot.ffn_input(layer)
        mixed = gpu(snapshot.read(mixed_row)).reshape(-1, program.source_width)
        count, slots = len(mixed), ids_row["ne"][0]
        indices = snapshot.read(ids_row).reshape(count, slots).astype(np.int64)
        probs = gpu(snapshot.read(probs_row)).reshape(count, slots, 1)
        hidden_ref = read_one(snapshot, f"ffn_moe_swiglu-{layer}").reshape(count, slots, -1)
        down_ref = read_one(snapshot, f"ffn_moe_down-{layer}").reshape(count, slots, -1)
        moe_ref = read_one(snapshot, f"ffn_moe_out-{layer}").reshape_as(mixed)
        total_ref = read_one(snapshot, f"ffn_out-{layer}").reshape_as(mixed)
        shared_ref = read_one(snapshot, f"ffn_shexp_gated-{layer}").reshape_as(mixed)
        hidden, from_ref_hidden, down, tiled = [], [], [], []
        addresses = indices.flatten()
        input_rows = mixed[:, None, :].expand(-1, slots, -1).reshape(count * slots, -1)
        for start in range(0, len(addresses), 8):
            end = min(start + 8, len(addresses))
            gate, up, output = [gpu(weights[f"ffn_{name}_exps_weight"][addresses[start:end]])
                                for name in ("gate", "up", "down")]
            current = input_rows[start:end].unsqueeze(2)
            activation = F.silu(gate @ current) * (up @ current)
            hidden.append(activation.squeeze(2))
            down.append((output @ activation).squeeze(2))
            tiled.append(tiled_projection(gate, up, output, input_rows[start:end], output_read))
            captured = hidden_ref.flatten(0, 1)[start:end].unsqueeze(2)
            from_ref_hidden.append((output @ captured).squeeze(2))
        hidden = torch.cat(hidden).reshape_as(hidden_ref)
        down = torch.cat(down).reshape_as(down_ref)
        tiled = torch.cat(tiled).reshape(count, slots, -1)
        from_ref_hidden = torch.cat(from_ref_hidden).reshape_as(down_ref)
        gate, up, output = [gpu(weights[f"ffn_{name}_shexp_weight"]) for name in ("gate", "up", "down")]
        shared_gate = gpu(weights["ffn_gate_inp_shexp_weight"]).reshape(1, -1)
        shared = ((F.silu(mixed @ gate.T) * (mixed @ up.T)) @ output.T) * (mixed @ shared_gate.T).sigmoid()
        moe = (down * probs).sum(1)
        reports.append({"layer": layer, "positions": count,
                        "captured_down_to_moe": relative((down_ref * probs).sum(1), moe_ref),
                        "captured_moe_and_shared_to_total": relative(moe_ref + shared_ref, total_ref),
                        "gpu_swiglu_from_captured_mixed": relative(hidden, hidden_ref),
                        "gpu_down_from_captured_swiglu": relative(from_ref_hidden, down_ref),
                        "gpu_tiled_downstream_vs_exact": relative(tiled, down @ output_read.T),
                        "gpu_tiled_downstream_vs_dump": relative(tiled, down_ref @ output_read.T),
                        "gpu_moe_from_captured_mixed": relative(moe, moe_ref),
                        "gpu_shared_from_captured_mixed": relative(shared, shared_ref),
                        "gpu_total_from_captured_mixed": relative(moe + shared, total_ref)})
    statistics = {key: {"median": float(np.median([row[key] for row in reports])),
                        "max": max(row[key] for row in reports)}
                  for key in reports[0] if key not in ("layer", "positions")}
    return {"device": str(DEVICE), "positions": sum(row["positions"] for row in reports),
            "source_manifest_sha256": snapshot.report()["manifest_sha256"],
            "relative_l2_by_stage": statistics, "layers": reports}


def run_expert_local_basis(program, snapshot):
    """Life-shaped expert primitive: per-expert 512-dim input basis + exact downstream emission.

    output side folds the consumer read exactly (rank<=80), so the only loss is the input
    projection. Compare plain combined [gate;up] basis vs downstream-importance-weighted basis.
    Bases use the batched compiler primitive (GPU Gram + small eigh); forward checks stay on GPU.
    """
    from psi_lang_compiler import compile_expert_input_basis

    width, rank = program.source_width, 512
    axes = torch.arange(width, device=DEVICE)
    content_read = ((axes[None, :] // (width // 64)) == axes[:64, None]).float() / (width // 64) ** 0.5

    def relative(pred, ref):
        return ((pred - ref).square().sum() / ref.square().sum().clamp_min(1e-20)).sqrt().item()

    reports = []
    for block in program.iter_layers():
        layer, weights = block["layer"], block["weights"]
        if layer + 1 < program.n_layers:
            prefix = f"blk_{layer + 1}_hc_attn_"
            down_next = gpu(program.tensor(prefix + "down_inject_weight")[-4:]).reshape(4, 4, width)
            gain_next = gpu(program.tensor(prefix + "norm_weight")).reshape(4, width)
            consumer = (down_next * gain_next).reshape(16, width) * 0.25
        else:
            down_head = gpu(program.tensor("output_hc_down_weight")[:4]).reshape(4, 4, width)
            gain_head = gpu(program.tensor("output_hc_norm_weight")).reshape(4, width)
            consumer = (down_head * gain_head).reshape(16, width) * 0.25
        output_read = torch.cat((content_read, consumer))
        mixed_row, ids_row, _ = snapshot.ffn_input(layer)
        mixed = gpu(snapshot.read(mixed_row)).reshape(-1, width)
        count, slots = len(mixed), ids_row["ne"][0]
        indices = snapshot.read(ids_row).reshape(count, slots).astype(np.int64)
        addresses = indices.flatten()
        input_rows = mixed[:, None, :].expand(-1, slots, -1).reshape(count * slots, -1)
        down_ref = read_one(snapshot, f"ffn_moe_down-{layer}").reshape(count, slots, -1)
        dump_downstream = (down_ref @ output_read.T).flatten(0, 1)
        uniq, inv = np.unique(addresses, return_inverse=True)
        inv_t = torch.tensor(inv.astype(np.int64), dtype=torch.long, device=DEVICE)
        gate_u = gpu(weights["ffn_gate_exps_weight"][uniq])
        up_u = gpu(weights["ffn_up_exps_weight"][uniq])
        down_u = gpu(weights["ffn_down_exps_weight"][uniq])
        U, hidden, _ = gate_u.shape
        emit_u = torch.bmm(output_read[None].expand(U, -1, -1), down_u)
        cur = input_rows.unsqueeze(2)
        hid_full = F.silu(gate_u[inv_t] @ cur) * (up_u[inv_t] @ cur)
        full_out = (emit_u[inv_t] @ hid_full).squeeze(2)
        importance = emit_u.square().sum(dim=1).clamp_min(1e-24).sqrt()
        bases = {"plain": compile_expert_input_basis(gate_u, up_u, rank=rank),
                 "weighted": compile_expert_input_basis(gate_u, up_u, rank=rank, importance=importance)}
        row = {"layer": layer, "positions": count, "unique_experts": U}
        for name, Pin in bases.items():
            gl = torch.bmm(gate_u, Pin.transpose(1, 2))
            ul = torch.bmm(up_u, Pin.transpose(1, 2))
            xl = torch.bmm(Pin[inv_t], cur)
            hid_loc = F.silu(torch.bmm(gl[inv_t], xl)) * torch.bmm(ul[inv_t], xl)
            loc_out = (emit_u[inv_t] @ hid_loc).squeeze(2)
            row[name] = {
                "vs_full_gpu": relative(loc_out, full_out),
                "vs_dump": relative(loc_out, dump_downstream),
                "content_vs_full": relative(loc_out[:, :64], full_out[:, :64]),
                "control_vs_full": relative(loc_out[:, 64:], full_out[:, 64:]),
            }
        reports.append(row)
    stats = {}
    for name in ("plain", "weighted"):
        stats[name] = {key: {"median": float(np.median([r[name][key] for r in reports])),
                             "max": max(r[name][key] for r in reports)}
                       for key in reports[0][name]}
    return {"device": str(DEVICE), "positions": sum(r["positions"] for r in reports),
            "input_rank": rank, "emission_rank": 80,
            "source_manifest_sha256": snapshot.report()["manifest_sha256"],
            "relative_l2_by_basis": stats, "layers": reports}


@torch.no_grad()
def make_gdn_reference(weights, sizes):
    sys.path.insert(0, r"D:\研究\life")
    from life.model.gdn import gdn_recurrent

    wqkvz, wba, kernel, a, dt, norm, out = (gpu(weights[k]) for k in (
        "attn_qkv_gate_weight", "ssm_beta_alpha_weight", "ssm_conv1d_weight", "ssm_a",
        "ssm_dt_bias", "ssm_norm_weight", "ssm_out_weight",
    ))
    a, dt, norm = a.flatten(), dt.flatten(), norm.flatten()
    heads, dim, taps = a.numel(), norm.numel(), kernel.shape[1]
    value_width = heads * dim
    key_width = (kernel.shape[0] - value_width) // 2
    key_heads = key_width // dim
    expected = (2 * key_width + 2 * value_width, wqkvz.shape[1])
    if wqkvz.shape != expected or key_heads == 0 or heads % key_heads or wba.shape[0] != 2 * heads:
        raise ValueError(f"Unexpected GDN weights: {wqkvz.shape}, {wba.shape}, {kernel.shape}")
    steps = max(sizes)

    def forward(x, trace=None):
        if len(x) != sum(sizes):
            raise ValueError("GDN sequence lengths do not match the token rows")
        def pad_sequences(rows):
            return torch.stack([
                torch.cat((seq, rows.new_zeros((steps - len(seq), rows.shape[1])))) if len(seq) < steps else seq
                for seq in rows.split(sizes)
            ])

        qkvz = pad_sequences(x.contiguous() @ wqkvz.T)
        qkv, z = qkvz.split((kernel.shape[0], value_width), dim=2)
        beta, alpha = pad_sequences(x.contiguous() @ wba.T).chunk(2, dim=2)
        history = torch.cat((qkv.new_zeros((len(sizes), taps - 1, kernel.shape[0])), qkv), dim=1)
        raw_conv = sum(history[:, i:i + steps] * kernel[:, i] for i in range(taps))
        q, k, v = F.silu(raw_conv).split((key_width, key_width, value_width), dim=2)
        def qk_heads(y):
            y = y.reshape(len(sizes), steps, key_heads, dim)
            y = y * (y.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
            return y.repeat(1, 1, heads // key_heads, 1).transpose(1, 2).contiguous()

        valid = torch.arange(steps, device=DEVICE)[None, :] < torch.tensor(sizes, device=DEVICE)[:, None]
        valid = valid.unsqueeze(1)
        q, k = qk_heads(q) * dim ** -0.5, qk_heads(k)
        v = v.reshape(len(sizes), steps, heads, dim).transpose(1, 2).contiguous()
        softplus = F.softplus(alpha + dt)
        decay = (softplus * a).transpose(1, 2).masked_fill(~valid, 0.0)
        beta = beta.sigmoid().transpose(1, 2).masked_fill(~valid, 0.0)
        state = torch.zeros((len(sizes), heads, dim, dim), device=DEVICE)
        activation, state = gdn_recurrent(q, k, v, decay, beta, state)
        raw = activation.transpose(1, 2)
        activation = rms_streams(raw) * norm * z.reshape(len(sizes), steps, heads, dim).sigmoid()
        result = (activation.reshape(-1, value_width) @ out.T).reshape(len(sizes), steps, -1)
        if trace is not None:
            trace.update({"input": x, "qkvz": qkvz, "qkv": qkv, "raw_conv": raw_conv,
                          "q": q.transpose(1, 2) * dim ** 0.5, "k": k.transpose(1, 2),
                          "v": v.transpose(1, 2), "softplus": softplus, "beta": beta.transpose(1, 2),
                          "raw": raw, "activation": activation, "result": result})
        return torch.cat([row[:size] for row, size in zip(result, sizes)]), state
    return forward


@torch.no_grad()
def run_rollout(program, snapshots, recompute_gdn=False):
    width = program.source_width
    layers = (37, 38)
    sizes = [read_one(s, "l_last-36").numel() // (4 * width) for s in snapshots]

    def cat(name, shape):
        return torch.cat([read_one(s, name).reshape(-1, *shape) for s in snapshots])

    def error(y, ref):
        return ((y - ref).square().sum() / ref.square().sum().clamp_min(1e-20)).sqrt().item()

    def control(state, gain, down):
        normed = rms_streams(state) * gain
        return normed, (normed.flatten(1) @ down.T) * 0.25

    def scatter(state, scores, update):
        return state + (2 * scores.sigmoid()).unsqueeze(2) * update.unsqueeze(1)

    def selected_experts(x, top, weights):
        slots = top.indices.shape[1]
        ids = top.indices.cpu().numpy().reshape(-1)
        unique, counts = np.unique(ids, return_counts=True)
        groups = np.split(np.argsort(ids, kind="stable"), np.cumsum(counts)[:-1])
        values = torch.zeros((len(ids), width), device=DEVICE)
        positions = torch.arange(len(ids), device=DEVICE)
        for start in range(0, len(unique), 8):
            batch_groups = groups[start:start + 8]
            batch_ids = unique[start:start + 8]
            n = max(map(len, batch_groups))
            idx_np = np.stack([np.pad(g, (0, n - len(g)), mode="edge") for g in batch_groups])
            x_idx = torch.tensor(idx_np // slots, dtype=torch.long, device=DEVICE)
            inp = x[x_idx.flatten()].reshape(len(batch_ids), n, width)
            g, u, d = (gpu(weights[f"ffn_{name}_exps_weight"][batch_ids]) for name in ("gate", "up", "down"))
            hidden = F.silu(torch.bmm(inp, g.transpose(1, 2))) * torch.bmm(inp, u.transpose(1, 2))
            out = torch.bmm(hidden, d.transpose(1, 2))
            keep = np.concatenate([np.arange(len(group)) + i * n for i, group in enumerate(batch_groups)])
            src = torch.tensor(keep, dtype=torch.long, device=DEVICE)
            dst = torch.tensor(np.concatenate(batch_groups), dtype=torch.long, device=DEVICE)
            values[dst] = out.reshape(-1, width)[src]
        return values.reshape(len(x), slots, width)

    dynamic = cat("l_last-36", (4, width))
    oracle = dynamic.clone()
    results = []
    for block in program.iter_layers():
        layer = block["layer"]
        if layer not in layers:
            continue
        w = block["weights"]
        if any(k.startswith("ple_") for k in w):
            raise ValueError(f"Layer {layer} requires PLE, which this rollout does not reconstruct")
        attn = cat(f"linear_attn_out-{layer}", (width,))
        attn_gain = gpu(w["hc_attn_norm_weight"]).reshape(4, width)
        attn_down = gpu(w["hc_attn_down_inject_weight"])
        ffn_gain = gpu(w["hc_ffn_norm_weight"]).reshape(4, width)
        ffn_down = gpu(w["hc_ffn_down_inject_weight"])
        ffn_up = gpu(w["hc_ffn_up_weight"])
        dynamic_normed, dynamic_attn_controls = control(dynamic, attn_gain, attn_down)
        oracle_normed, oracle_attn_controls = control(oracle, attn_gain, attn_down)
        dynamic_attn = attn
        gdn_checks = {}
        if recompute_gdn:
            upstream = gpu(w["hc_attn_up_weight"])
            if block["sequence_kind"] != "GDN":
                raise ValueError(f"Expected GDN at layer {layer}")
            sequence = make_gdn_reference(w, sizes)
            dynamic_attn_input = mix(dynamic_normed, F.silu(dynamic_attn_controls[:, :-4]) @ upstream.T, 1.0)
            replay_attn_input = mix(oracle_normed, F.silu(oracle_attn_controls[:, :-4]) @ upstream.T, 1.0)
            dynamic_attn, dynamic_s = sequence(dynamic_attn_input)
            replay_attn, replay_s = sequence(replay_attn_input)
            gdn_checks = {
                "attn_dynamic_vs_dump_relative_l2": error(dynamic_attn, attn),
                "attn_replayed_input_vs_dump_relative_l2": error(replay_attn, attn),
                "attn_delta_from_state_handoff_relative_l2": error(dynamic_attn, replay_attn),
                "gdn_final_state_delta_from_state_handoff_relative_l2": error(dynamic_s, replay_s),
            }
            reference_rows = snapshots[0].matches(f"hc_mixed-{layer}")
            if len(reference_rows) != 2:
                raise ValueError(f"Expected attention and FFN mixed inputs at layer {layer}")
            mixed_ref = gpu(snapshots[0].read(reference_rows[0])).reshape(sizes[0], width)
            trace = {}
            source_input_result, _ = make_gdn_reference(w, [sizes[0]])(mixed_ref, trace)
            tensor_pairs = {
                "qkvz": trace["qkvz"], "qkv_mixed": trace["qkv"],
                "conv_output_raw": trace["raw_conv"], "q_conv_predelta": trace["q"][:, :, :16],
                "k_conv_predelta": trace["k"][:, :, :16], "v_conv_predelta": trace["v"],
                "a_softplus": trace["softplus"], "beta_sigmoid": trace["beta"],
                "attn_output": trace["raw"], "final_output": trace["activation"],
            }
            staged = {}
            for label, predicted in tensor_pairs.items():
                name = f"linear_attn_{label}-{layer}" if label.startswith("qkv") else f"{label}-{layer}"
                expected = read_one(snapshots[0], name).reshape_as(predicted)
                staged[label] = {"relative_l2": error(predicted, expected),
                                 "norm_ratio": (predicted.norm() / expected.norm().clamp_min(1e-20)).item()}
            captured_qkvz = read_one(snapshots[0], f"linear_attn_qkvz-{layer}").reshape_as(trace["qkvz"])
            stage_out = read_one(snapshots[0], f"final_output-{layer}").reshape(sizes[0], -1)
            gdn_checks.update({
                "first_sequence_replayed_hc_input_vs_dump_relative_l2": error(replay_attn_input[:sizes[0]], mixed_ref),
                "first_sequence_gdn_from_dump_input_vs_dump_relative_l2": error(source_input_result, attn[:sizes[0]]),
                "output_projection_only_relative_l2": error(stage_out @ gpu(w["ssm_out_weight"]).T, attn[:sizes[0]]),
                "captured_initial_state_max_abs": read_one(snapshots[0], f"state_predelta-{layer}").abs().max().item(),
                "z_relative_l2": error(trace["qkvz"][..., 8192:], captured_qkvz[..., 8192:]),
                "gdn_stages_from_dump_input": staged,
            })
        dynamic = scatter(dynamic, dynamic_attn_controls[:, -4:], dynamic_attn)
        oracle = scatter(oracle, oracle_attn_controls[:, -4:], attn)
        normed, controls = control(dynamic, ffn_gain, ffn_down)
        oracle_normed, oracle_controls = control(oracle, ffn_gain, ffn_down)
        dynamic_x = mix(normed, F.silu(controls[:, :-4]) @ ffn_up.T, 1.0)
        oracle_x = mix(oracle_normed, F.silu(oracle_controls[:, :-4]) @ ffn_up.T, 1.0)
        x = torch.cat((dynamic_x, oracle_x))
        route = (x @ gpu(w["ffn_gate_inp_weight"]).T).topk(8, dim=1)
        outputs = selected_experts(x, route, w)
        routed = (outputs * route.values.softmax(1).unsqueeze(2)).sum(1)
        g, u, d, sh = (gpu(w[f"ffn_{name}_shexp_weight"]) for name in ("gate", "up", "down", "gate_inp"))
        shared = ((F.silu(x @ g.T) * (x @ u.T)) @ d.T) * (x @ sh.reshape(1, width).T).sigmoid()
        dynamic_ffn, replay_input_ffn = (routed + shared).chunk(2)
        dynamic_routed, replay_input_routed = routed.chunk(2)
        dump_ffn = cat(f"ffn_out-{layer}", (width,))
        dump_moe = cat(f"ffn_moe_out-{layer}", (width,))
        dump_state = cat(f"l_last-{layer}", (4, width))
        dump_ids = cat(f"ffn_moe_topk-{layer}", (8,)).cpu().numpy().astype(np.int64)
        by_sequence = []
        pred_ids, replay_ids = np.split(route.indices.cpu().numpy(), 2)
        dynamic_before, oracle_before = dynamic, oracle
        dynamic = scatter(dynamic, controls[:, -4:], dynamic_ffn)
        oracle = scatter(oracle, oracle_controls[:, -4:], dump_ffn)
        start = 0
        expected = np.sort(dump_ids, axis=1)
        correct = np.all(np.sort(pred_ids, axis=1) == expected, axis=1)
        replay_correct = np.all(np.sort(replay_ids, axis=1) == expected, axis=1)
        for snapshot, size in zip(snapshots, sizes):
            sl = slice(start, start + size)
            by_sequence.append({"sequence": snapshot.directory.name, "tokens": size,
                                "exact_routes": int(correct[sl].sum()),
                                "replayed_input_exact_routes": int(replay_correct[sl].sum())})
            start += size
        results.append({
            "layer": layer, "exact_routes": int(correct.sum()),
            "replayed_input_exact_routes": int(replay_correct.sum()),
            "routed_relative_l2": error(dynamic_routed, dump_moe),
            "replayed_input_routed_relative_l2": error(replay_input_routed, dump_moe),
            "ffn_relative_l2": error(dynamic_ffn, dump_ffn),
            "replayed_input_ffn_relative_l2": error(replay_input_ffn, dump_ffn),
            ("ffn_delta_vs_replayed_attention_and_state_relative_l2" if recompute_gdn
             else "ffn_delta_from_state_handoff_relative_l2"): error(dynamic_ffn, replay_input_ffn),
            "oracle_state_relative_l2": error(oracle, dump_state),
            "dynamic_state_relative_l2": error(dynamic, dump_state),
            "dynamic_increment_vs_oracle_relative_l2": error(dynamic - dynamic_before, oracle - oracle_before),
            **gdn_checks,
            "by_sequence": by_sequence,
        })
    if len(results) != len(layers):
        raise ValueError("Rollout did not evaluate every requested layer")
    return {"device": str(DEVICE), "positions_per_layer": sum(sizes),
            "dynamic_replayed_attention_layers": [] if recompute_gdn else list(layers),
            "scope": "Source-space rollout from captured L36 residual. "
                     "Oracle replays attention and FFN increments; neither branch resets the residual. "
                     "Recomputed GDN starts with zero convolution history and fast state per source prompt. "
                     "Extracted FP32 weights versus quantized GGUF references. Not a life forward.",
            "snapshots": [s.report() for s in snapshots], "layers": results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rollout", action="store_true")
    mode.add_argument("--rollout-gdn", action="store_true")
    mode.add_argument("--life-scatter", action="store_true")
    mode.add_argument("--life-coupled", action="store_true")
    mode.add_argument("--router-handoff", action="store_true")
    mode.add_argument("--expert-handoff", action="store_true")
    mode.add_argument("--expert-calibration", action="store_true")
    mode.add_argument("--expert-local-basis", action="store_true")
    args = parser.parse_args()
    program = PsiProgram()
    base = ROOT / "reverse_35b"
    snapshots = [Snapshot(base / "activations")]
    if args.rollout or args.rollout_gdn:
        snapshots += [Snapshot(base / "multitask" / n) for n in ("math", "code", "dialogue", "fact", "translate", "reason")]
        report = run_rollout(program, snapshots, recompute_gdn=args.rollout_gdn)
        if args.report is not None:
            with args.report.open("x", encoding="utf-8") as stream:
                stream.write(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"positions_per_layer": report["positions_per_layer"], "layers": report["layers"]}, indent=2))
        return
    runs = {"life_scatter": run_native_scatter, "life_coupled": run_coupled_read_scatter,
            "router_handoff": run_router_handoff, "expert_handoff": run_expert_handoff,
            "expert_calibration": run_expert_calibration, "expert_local_basis": run_expert_local_basis}
    run = next((fn for name, fn in runs.items() if getattr(args, name)), None)
    if run is not None:
        snapshots[0].require_valid()
        report = run(program, snapshots[0])
        if args.report is not None:
            with args.report.open("x", encoding="utf-8") as stream:
                stream.write(json.dumps(report, indent=2) + "\n")
        print(json.dumps({key: value for key, value in report.items() if key != "layers"}, indent=2))
        return
    invalid = []
    for name in ("math", "code", "dialogue", "fact", "translate", "reason"):
        snapshot = Snapshot(base / "multitask" / name)
        if snapshot.errors:
            invalid.append(snapshot.report())
        else:
            snapshots.append(snapshot)
    snapshots[0].require_valid()
    layers = run_layers(program, snapshots[0], program.source_width)
    head = run_head(program, snapshots, program.source_width)
    report = {"device": str(DEVICE), "scope": "source HC only", "excluded": invalid, "ffn_sites": layers, "head": head}
    if args.report is not None:
        with args.report.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
    print(json.dumps({"layers": len(layers),
                      **{k: sum(row[k] for row in layers) for k in ("tokens", "compiled_router_exact", "uniform_router_exact", "captured_norm_gate_router_exact")},
                      **{k: max(row[k] for row in layers) for k in ("norm_input_max_error", "gate_max_error", "captured_norm_gate_mix_max_error")}}, indent=2))


if __name__ == "__main__":
    main()
