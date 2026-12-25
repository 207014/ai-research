import argparse
import hashlib
import json
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(r"C:\权重研究")
LIFE = Path(r"D:\研究\life")
GGUF_PY = Path(r"C:\aimodels\llama.cpp\gguf-py")


def byte_decoder():
    values = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    chars = values.copy()
    extra = 0
    for value in range(256):
        if value not in values:
            values.append(value)
            chars.append(256 + extra)
            extra += 1
    return dict(zip(map(chr, chars), values))


def build_token_mapping(target_tokens, target_ids, target_size, byte_start, content_start,
                        source_tokens, source_types):
    if len(source_tokens) != len(source_types):
        raise ValueError("Source token/type counts disagree")
    if content_start - byte_start != 256 or target_size != content_start + len(target_tokens):
        raise ValueError("Target byte/content layout disagrees with vocabulary")
    decoder = byte_decoder()
    candidates = defaultdict(list)
    for source_id, (token, kind) in enumerate(zip(source_tokens, source_types)):
        if kind not in (1, 6):
            continue
        try:
            raw = bytes(decoder[c] for c in token)
        except KeyError:
            continue
        candidates[raw].append(source_id)
    mapping = np.full(target_size, -1, dtype=np.int64)
    status = ["unmapped_control"] * content_start + ["unmatched_content"] * len(target_tokens)
    ambiguous = []

    def assign(target_id, raw):
        matches = candidates.get(raw, [])
        if len(matches) == 1:
            mapping[target_id] = matches[0]
            status[target_id] = "matched"
        elif len(matches) > 1:
            status[target_id] = "ambiguous"
            ambiguous.append({"target_id": target_id, "source_ids": matches})

    for value in range(256):
        target_id = byte_start + value
        status[target_id] = "unmatched_byte"
        assign(target_id, bytes([value]))
    for ordinal, token in enumerate(target_tokens):
        target_id = target_ids[token]
        if target_id != content_start + ordinal:
            raise ValueError("Target tokenizer ID does not match vocabulary ordering")
        assign(target_id, token.encode("utf-8"))
    return mapping, status, ambiguous


def read_source_tokens(path):
    sys.path.insert(0, str(GGUF_PY))
    from gguf import GGUFReader

    reader = GGUFReader(str(path))
    model = reader.fields["tokenizer.ggml.model"]
    model_name = bytes(model.parts[int(model.data[0])]).decode("utf-8")
    if model_name != "gpt2":
        raise ValueError(f"Byte decoding requires GPT-2 token encoding, got {model_name!r}")
    field = reader.fields["tokenizer.ggml.tokens"]
    tokens = [bytes(field.parts[int(i)]).decode("utf-8") for i in field.data]
    field = reader.fields["tokenizer.ggml.token_type"]
    kinds = [int(np.asarray(field.parts[int(i)]).reshape(-1)[0]) for i in field.data]
    return tokens, kinds


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_basis(path):
    if path.suffix == ".npy":
        return np.load(path, allow_pickle=False).astype(np.float32)
    import torch

    # This checkpoint is a locally generated experiment, not an untrusted download.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return np.array(checkpoint["P"], dtype=np.float32, copy=True)


def project_rows(source, source_ids, basis, device, batch_size):
    import torch

    if device.type == "cpu":
        raise ValueError("Weight projection requires a GPU")
    result = np.empty((len(source_ids), basis.shape[0]), dtype=np.float32)
    source_digest = hashlib.sha256()
    with torch.inference_mode():
        projection = torch.tensor(basis.T.copy(), device=device)
        for start in range(0, len(source_ids), batch_size):
            stop = min(start + batch_size, len(source_ids))
            rows = np.array(source[source_ids[start:stop]], dtype=np.float32, copy=True)
            source_digest.update(rows.tobytes())
            tensor = torch.tensor(rows, device=device)
            output = tensor @ projection
            if not bool(torch.isfinite(output).all().item()):
                raise ValueError("Nonfinite projected rows")
            result[start:stop] = output.cpu().numpy()
    return result, source_digest.hexdigest()


def write_bundle(output_dir, arrays, mapping_report, manifest):
    output_dir.mkdir(exist_ok=False)
    hashes = {}
    for name, array in arrays.items():
        path = output_dir / f"{name}.npy"
        np.save(path, array, allow_pickle=False)
        hashes[path.name] = file_hash(path)
    mapping_path = output_dir / "mapping.json"
    mapping_path.write_text(json.dumps(mapping_report, ensure_ascii=False, indent=2), encoding="utf-8")
    hashes[mapping_path.name] = file_hash(mapping_path)
    manifest["files_sha256"] = hashes
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--basis", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, default=LIFE / "vocab/bpe_32k/vocab.json")
    parser.add_argument("--source-weights", type=Path, default=ROOT / "psi_compiler_real/qwen4_35b_tensors")
    parser.add_argument("--gguf", type=Path, default=Path(
        r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"))
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()
    if args.output_dir.exists() or not args.output_dir.parent.is_dir():
        parser.error("Use a new output directory under an existing parent; existing assets are never overwritten")
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    sys.path.insert(0, str(LIFE))
    from life.model.vocab import BPEVocab, BYTE0, FIRST_CHAR

    vocab = BPEVocab.from_file(args.vocab)
    tokens, kinds = read_source_tokens(args.gguf)
    mapping, status, ambiguous = build_token_mapping(
        vocab.tokens, vocab.t2i, vocab.size, BYTE0, FIRST_CHAR, tokens, kinds)
    life_ids = np.flatnonzero(mapping >= 0)
    source_ids = mapping[life_ids]
    if not len(source_ids):
        raise ValueError("No unambiguous token matches")
    basis = load_basis(args.basis)
    if basis.shape != (1536, 2048) or not np.isfinite(basis).all():
        raise ValueError(f"Expected the existing d1536 basis [1536,2048], got {basis.shape}")
    input_path = args.source_weights / "token_embd_weight.npy"
    output_path = args.source_weights / "output_weight.npy"
    source_input = np.load(input_path, mmap_mode="r", allow_pickle=False)
    source_output = np.load(output_path, mmap_mode="r", allow_pickle=False)
    if source_input.shape != source_output.shape or source_input.shape != (len(tokens), basis.shape[1]):
        raise ValueError("Source tokenizer, input/output rows, and basis dimensions disagree")
    import torch
    import torch_directml

    warnings.filterwarnings("error", message=".*fall back.*CPU.*")
    device = torch_directml.device()
    with torch.inference_mode():
        p = torch.tensor(basis, device=device)
        axes = torch.arange(len(basis), device=device)
        identity = (axes[:, None] == axes[None, :]).float()
        orthogonality_error = float((p @ p.T - identity).abs().max().item())
    if orthogonality_error > 1e-3:
        raise ValueError(f"Basis is not row-orthonormal: {orthogonality_error}")
    print(json.dumps({"device": str(device), "matched": len(life_ids), "vocab_size": vocab.size,
                      "content_start": FIRST_CHAR, "ambiguous": len(ambiguous)}, ensure_ascii=False), flush=True)
    input_rows, input_hash = project_rows(source_input, source_ids, basis, device, args.batch_size)
    output_rows, output_hash = project_rows(source_output, source_ids, basis, device, args.batch_size)
    report = {
        "target_to_source": mapping.tolist(), "status": status, "ambiguous": ambiguous,
        "matched_content": int((mapping[FIRST_CHAR:] >= 0).sum()),
        "content_count": len(vocab.tokens),
        "matched_bytes": int((mapping[BYTE0:FIRST_CHAR] >= 0).sum()),
        "unmapped_controls": BYTE0,
    }
    source_stat = lambda path: {"path": str(path), "size": path.stat().st_size,
                                "mtime_ns": path.stat().st_mtime_ns}
    manifest = {
        "schema": "psi-token-contract/v1",
        "artifact_kind": "paired_source_io_coordinates_not_model_checkpoint",
        "runnable_model": False, "native_tied_head_verified": False,
        "target_vocab": str(args.vocab), "target_vocab_sha256": file_hash(args.vocab),
        "target_bpe_sha256": file_hash(args.vocab.with_name("bpe.json")),
        "target_width": 1536, "source_width": 2048, "vocab_size": vocab.size,
        "basis_source": source_stat(args.basis), "basis_orthogonality_max_abs": orthogonality_error,
        "source_input": source_stat(input_path), "source_output": source_stat(output_path),
        "source_token_list_sha256": hashlib.sha256(json.dumps(tokens, ensure_ascii=False).encode("utf-8")).hexdigest(),
        "selected_input_rows_sha256": input_hash, "selected_output_rows_sha256": output_hash,
        "input_formula": "token_embd_weight[source_ids] @ P.T",
        "output_formula": "output_weight[source_ids] @ P.T",
        "normalization": "none; source row amplitudes retained before projection",
        "unmatched_policy": "not exported; no fabricated/random/averaged replacement",
        "rows_indexed_by": "life_ids.npy; row position is not a life token ID",
        "controls_policy": "explicitly unmapped; life control semantics are not source text tokens",
        "scope": "Token identity and shared projection only; source context computation and native output compatibility remain uncompiled",
        "device": str(device), "counts": {key: report[key] for key in (
            "matched_content", "content_count", "matched_bytes", "unmapped_controls")},
    }
    write_bundle(args.output_dir, {
        "life_ids": life_ids, "source_ids": source_ids, "basis": basis,
        "input_directions": input_rows, "output_directions": output_rows,
    }, report, manifest)
    print(json.dumps({"output": str(args.output_dir), "counts": manifest["counts"],
                      "runnable_model": False}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
