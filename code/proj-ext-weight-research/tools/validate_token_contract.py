import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import torch_directml

ROOT = Path(r"C:\权重研究")
LIFE = Path(r"D:\研究\life")
sys.path.insert(0, str(ROOT / "tmp_psi"))
sys.path.insert(0, str(LIFE))

from emb_correct_transfer import build_token_mapping, file_hash, read_source_tokens
from psi_lang_compiler import solve_tied_output_gain, compile_partitioned_tied_io
from life.model.vocab import BPEVocab, BYTE0, FIRST_CHAR


def gpu_checks(device):
    with torch.inference_mode():
        eye = torch.tensor([[1.0, 0.0], [0.0, 1.0]], device=device)
        paired = torch.tensor([[2.0, 0.0], [0.0, -3.0]], device=device)
        exact = solve_tied_output_gain(eye, paired)
        assert exact["relative_l2"] < 1e-6
        torch.testing.assert_close(exact["gain"].cpu(), torch.tensor([2.0, -3.0]))
        incompatible = solve_tied_output_gain(
            eye, torch.tensor([[0.0, 1.0], [1.0, 0.0]], device=device))
        assert abs(incompatible["relative_l2"] - 1.0) < 1e-6
        blind = solve_tied_output_gain(torch.zeros((2, 2), device=device), paired)
        assert blind["unreadable_columns"] == 2 and abs(blind["relative_l2"] - 1.0) < 1e-6
    return 3


def validate_partitioned_boundary(bundle, output, report_path, device, *, recheck=False):
    import math
    import torch.nn.functional as F
    from life.model.model import FFN

    if report_path.exists() or not report_path.parent.is_dir():
        raise ValueError("Report must be a new path under an existing directory")
    if (recheck and not output.is_file()) or (not recheck and (output.exists() or not output.parent.is_dir())):
        raise ValueError("Recheck requires an existing artifact; compilation requires a new artifact path")
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    for name, digest in manifest["files_sha256"].items():
        assert file_hash(bundle / name) == digest, name
    inputs = np.load(bundle / "input_directions.npy", allow_pickle=False)
    outputs = np.load(bundle / "output_directions.npy", allow_pickle=False)
    life_ids = np.load(bundle / "life_ids.npy", allow_pickle=False)
    source_ids = np.load(bundle / "source_ids.npy", allow_pickle=False)
    width, hidden, r, s = 1536, 4608, 767, 767
    eps = torch.finfo(torch.float32).eps
    sample = np.linspace(0, len(inputs) - 1, 12, dtype=np.int64)
    with torch.no_grad():
        e = torch.tensor(inputs[:, :r].copy(), device=device)
        u = torch.tensor(outputs[:, :s].copy(), device=device)
        axes = torch.arange(r, device=device)
        readout = (axes[:, None] == axes[None, :]).float()
        sampled = torch.tensor(inputs[sample, :r].copy(), device=device)
        p = torch.cat((sampled, -sampled, sampled * 2, sampled * 0.25), dim=0)
        z = p @ readout.T
        bound = float((p.square().sum(1) + z.square().sum(1)).max().item()) * 1.001
        compiled = compile_partitioned_tied_io(e, u, readout, width=width, hidden=hidden,
                                              state_energy_bound=bound, relative_radial_error=0.01, norm_eps=eps)
    with torch.device(device):
        entry, exit_ffn = FFN(width, hidden), FFN(width, hidden)
        n_in, n_out, fnorm = (torch.nn.RMSNorm(width, eps=eps) for _ in range(3))
    entry.load_state_dict(compiled["entry_ffn"], strict=True)
    exit_ffn.load_state_dict(compiled["exit_ffn"], strict=True)
    with torch.no_grad():
        n_in.weight.copy_(compiled["entry_norm_gain"])
        n_out.weight.copy_(compiled["exit_norm_gain"])
        fnorm.weight.copy_(compiled["final_norm_gain"])
    contract = compiled["contract"]
    c = contract["reference"]
    with torch.no_grad():
        initial = compiled["embedding_rows"][torch.tensor(sample, device=device)]
        clean = initial + entry(n_in(initial))
        clean_expected = torch.cat((sampled, sampled.new_zeros(len(sample), s),
                                    sampled.new_full((len(sample), 1), c), sampled.new_zeros(len(sample), 1)), dim=1)
        entry_error = float((clean - clean_expected).abs().max().item())
        assert entry_error < 2e-5, entry_error
        state = torch.cat((p, p.new_zeros(len(p), s), p.new_full((len(p), 1), c), p.new_zeros(len(p), 1)), dim=1)
        terminal = state + exit_ffn(n_out(state))
        logits = F.linear(fnorm(terminal), compiled["embedding_rows"])
        rho0 = math.sqrt(c * c / width + eps)
        a = rho0 * torch.rsqrt((c * c + p.square().sum(1)) / width + eps)
        factor = a * F.silu(a) / (1 / (1 + math.exp(-1)))
        kappa = factor * rho0 * torch.rsqrt((c * c + p.square().sum(1) + factor.square() * z.square().sum(1)) / width + eps)
        reference = (z @ u.T) * kappa[:, None]
        logit_error = float((logits - reference).abs().max().item())
        relative = float(((logits - reference).square().sum() / reference.square().sum()).sqrt().item())
        radial_min, radial_max = float(kappa.min().item()), float(kappa.max().item())
        assert relative < 1e-4, relative
        assert radial_min >= contract["radial_lower_bound"] - 2e-6 and radial_max <= 1.000002
        altered = compiled["embedding_rows"].clone()
        changed_region = (axes < r).float()
        altered[:, :r] += 0.125 * changed_region
        isolated = F.linear(fnorm(terminal), altered)
        isolation_error = float((isolated - logits).abs().max().item())
        assert isolation_error < 1e-7, isolation_error
        score_agreement = int(((z @ u.T).argmax(1) == logits.argmax(1)).sum().item())
        contract_scope_expected = compiled["contract"]["runnable_model"] is False
        assert contract_scope_expected
    payload = {
        "schema": "psi-partitioned-tied-boundaries/v1", "artifact_kind": "boundary_weights_not_model_checkpoint",
        "runnable_model": False, "source_bundle": str(bundle),
        "source_manifest_sha256": file_hash(bundle / "manifest.json"),
        "life_ids": torch.from_numpy(life_ids.copy()), "source_ids": torch.from_numpy(source_ids.copy()),
        "width": width, "hidden": hidden, "contract": contract,
        "coordinate_choice": "first 767 existing projected coordinates per role, algebra-validation layout only; no capability or optimality claim",
        "embedding_rows": compiled["embedding_rows"].cpu(),
        "entry_ffn": {k: v.detach().cpu() for k, v in entry.state_dict().items()},
        "exit_ffn": {k: v.detach().cpu() for k, v in exit_ffn.state_dict().items()},
        "entry_norm": {k: v.detach().cpu() for k, v in n_in.state_dict().items()},
        "exit_norm": {k: v.detach().cpu() for k, v in n_out.state_dict().items()},
        "final_norm": {k: v.detach().cpu() for k, v in fnorm.state_dict().items()},
        "readout": readout.cpu(),
    }
    if not recheck:
        with output.open("xb") as stream:
            torch.save(payload, stream)
    loaded = torch.load(output, map_location="cpu", weights_only=True)
    assert loaded["source_manifest_sha256"] == file_hash(bundle / "manifest.json")
    assert loaded["contract"] == contract and loaded["width"] == width and loaded["hidden"] == hidden
    np.testing.assert_array_equal(loaded["life_ids"].numpy(), life_ids)
    np.testing.assert_array_equal(loaded["source_ids"].numpy(), source_ids)
    with torch.device(device):
        entry, exit_ffn = FFN(loaded["width"], loaded["hidden"]), FFN(loaded["width"], loaded["hidden"])
        n_in, n_out, fnorm = (torch.nn.RMSNorm(loaded["width"], eps=loaded["contract"]["norm_eps"]) for _ in range(3))
    entry.load_state_dict(loaded["entry_ffn"], strict=True)
    exit_ffn.load_state_dict(loaded["exit_ffn"], strict=True)
    n_in.load_state_dict(loaded["entry_norm"], strict=True)
    n_out.load_state_dict(loaded["exit_norm"], strict=True)
    fnorm.load_state_dict(loaded["final_norm"], strict=True)
    reloaded_rows = loaded["embedding_rows"].to(device)
    with torch.no_grad():
        loaded_initial = reloaded_rows[torch.tensor(sample, device=device)]
        reloaded_clean = loaded_initial + entry(n_in(loaded_initial))
        loaded_logits = F.linear(fnorm(state + exit_ffn(n_out(state))), reloaded_rows)
        reload_error = max(float((loaded_logits - logits).abs().max().item()),
                           float((reloaded_clean - clean).abs().max().item()))
        assert reload_error < 1e-7, reload_error
    result = {
        "schema": "psi-native-tied-boundary-check/v1", "device": str(device),
        "artifact": str(output), "artifact_sha256": file_hash(output), "contract": contract,
        "paired_rows": len(inputs), "entry_samples": len(sample), "terminal_samples": len(p),
        "entry_erasure_max_abs": entry_error, "native_logits_formula_max_abs": logit_error,
        "native_logits_formula_relative_l2": relative, "radial_min": radial_min, "radial_max": radial_max,
        "sorting_agreement_against_same_projected_output_rows": {"correct": score_agreement, "total": len(p)},
        "input_readout_isolation_max_abs": isolation_error, "strict_weights_only_reload_max_abs": reload_error,
        "reload_into_fresh_modules_with_saved_eps": True, "existing_artifact_rechecked": recheck,
        "compiler_sha256": file_hash(ROOT / "tools/psi_lang_compiler.py"),
        "validator_sha256": file_hash(Path(__file__)),
        "native_modules_executed": ["life.model.model.FFN", "torch.nn.RMSNorm", "F.linear tied embedding"],
        "full_LifeModel_forward_verified": False, "state_or_content_program_compiled": False,
        "source_model_logits_compared": False, "language_capability_tested": False, "training_started": False,
        "scope": "Boundary algebra only. Synthetic terminal states use real token rows; no answers fitted. Full vocabulary, intermediate program, persistent state and language behavior remain uncompiled.",
    }
    with report_path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--boundary-output", type=Path)
    parser.add_argument("--recheck-boundary", action="store_true")
    parser.add_argument("--gguf", type=Path, default=Path(
        r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"))
    args = parser.parse_args()
    if args.recheck_boundary and args.boundary_output is None:
        parser.error("--recheck-boundary requires --boundary-output")
    if args.boundary_output is not None:
        warnings.filterwarnings("error", message=".*fall back.*CPU.*")
        return validate_partitioned_boundary(args.bundle, args.boundary_output, args.report,
                                             torch_directml.device(), recheck=args.recheck_boundary)
    if args.report.exists() or not args.report.parent.is_dir():
        parser.error("Report must be a new file under an existing directory")
    manifest = json.loads((args.bundle / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == "psi-token-contract/v1" and not manifest["runnable_model"]
    for name, digest in manifest["files_sha256"].items():
        assert file_hash(args.bundle / name) == digest, name
    vocab_path = Path(manifest["target_vocab"])
    assert file_hash(vocab_path) == manifest["target_vocab_sha256"]
    assert file_hash(vocab_path.with_name("bpe.json")) == manifest["target_bpe_sha256"]
    vocab = BPEVocab.from_file(vocab_path)
    tokens, kinds = read_source_tokens(args.gguf)
    mapping, status, ambiguous = build_token_mapping(
        vocab.tokens, vocab.t2i, vocab.size, BYTE0, FIRST_CHAR, tokens, kinds)
    stored = json.loads((args.bundle / "mapping.json").read_text(encoding="utf-8"))
    assert stored["target_to_source"] == mapping.tolist()
    assert stored["status"] == status and stored["ambiguous"] == ambiguous
    life_ids = np.load(args.bundle / "life_ids.npy", allow_pickle=False)
    source_ids = np.load(args.bundle / "source_ids.npy", allow_pickle=False)
    np.testing.assert_array_equal(life_ids, np.flatnonzero(mapping >= 0))
    np.testing.assert_array_equal(source_ids, mapping[life_ids])
    input_rows = np.load(args.bundle / "input_directions.npy", allow_pickle=False)
    output_rows = np.load(args.bundle / "output_directions.npy", allow_pickle=False)
    basis = np.load(args.bundle / "basis.npy", allow_pickle=False)
    assert input_rows.shape == output_rows.shape == (len(life_ids), 1536)
    assert basis.shape == (1536, 2048)
    warnings.filterwarnings("error", message=".*fall back.*CPU.*")
    device = torch_directml.device()
    test_count = gpu_checks(device)
    sample = np.unique(np.linspace(0, len(life_ids) - 1, min(96, len(life_ids)), dtype=np.int64))
    projection_errors = {}
    with torch.inference_mode():
        p = torch.tensor(basis.T.copy(), device=device)
        for role, projected in (("input", input_rows), ("output", output_rows)):
            source = np.load(manifest[f"source_{role}"]["path"], mmap_mode="r", allow_pickle=False)
            original = torch.tensor(np.array(source[source_ids[sample]], dtype=np.float32), device=device)
            expected = original @ p
            actual = torch.tensor(projected[sample].copy(), device=device)
            max_abs = float((expected - actual).abs().max().item())
            assert max_abs <= 1e-4, (role, max_abs)
            projection_errors[role] = max_abs
        tied = solve_tied_output_gain(torch.tensor(input_rows, device=device),
                                      torch.tensor(output_rows, device=device))
    probes = []
    for word in ("中国", "北京", "France", "hello", "数学", "代码"):
        ids = vocab.encode(word)
        probes.append({"text": word, "life_ids": ids,
                       "source_ids": [int(mapping[i]) for i in ids],
                       "status": [status[i] for i in ids]})
    report = {
        "scope": "Token identity, immutable artifact checks, paired GPU projections and a restricted tied-head equation",
        "device": str(device), "bundle": str(args.bundle),
        "mapping_equal_to_tokenizers": True,
        "matched_content": stored["matched_content"], "content_count": stored["content_count"],
        "matched_bytes": stored["matched_bytes"], "unmapped_controls": stored["unmapped_controls"],
        "source_projection_samples": len(sample), "source_projection_max_abs": projection_errors,
        "gpu_algebra_tests_passed": test_count, "token_probes": probes,
        "direct_tied_head": {
            "equation": "E_projected * diag(gain) = U_projected",
            "condition": "Fixed identical normalized terminal coordinates; no upstream adaptation allowed in this diagnostic",
            "minimum_matrix_relative_l2": tied["relative_l2"],
            "max_abs": tied["max_abs"], "unreadable_columns": tied["unreadable_columns"],
            "gain_installed": False,
            "does_not_test": "Native generation, semantic ability, alternative representations or a full nonlinear adapter",
        },
        "native_forward_verified": False, "training_started": False,
    }
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
