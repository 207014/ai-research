import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(r"C:\权重研究")
WEIGHTS = ROOT / "psi_compiler_real" / "qwen4_35b_tensors"


class InvalidSnapshot(ValueError):
    pass


class Snapshot:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.manifest = self.directory / "manifest.jsonl"
        self.rows = []
        self.errors = []
        with self.manifest.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not all(key in row for key in ("idx", "name", "ne", "file")):
                    raise InvalidSnapshot(f"Missing fields at line {line_number}")
                self.rows.append(row)
        if not self.rows:
            raise InvalidSnapshot("Empty manifest")
        names = Counter(row["file"] for row in self.rows)
        duplicates = [name for name, count in names.items() if count > 1]
        self.resets = sum(
            current["idx"] <= previous["idx"]
            for previous, current in zip(self.rows, self.rows[1:])
        )
        self.unique_files = len(names)
        if duplicates:
            self.errors.append(f"Reused binary filenames: {len(duplicates)}")
        if self.resets:
            self.errors.append(f"Process counter resets: {self.resets}")
        self.size_mismatches = 0
        for row in self.rows:
            filename = row["file"]
            if Path(filename).name != filename or "\\" in filename:
                raise InvalidSnapshot(f"Non-local binary filename: {filename}")
            ne = row["ne"]
            if len(ne) != 4 or any(not isinstance(n, int) or n < 1 for n in ne):
                raise InvalidSnapshot(f"Invalid tensor dimensions: {filename}")
            path = self.directory / filename
            if not path.is_file() or path.stat().st_size != math.prod(ne) * 4:
                self.size_mismatches += 1
        if self.size_mismatches:
            self.errors.append(f"Missing or size-mismatched records: {self.size_mismatches}")

    def require_valid(self):
        if self.errors:
            raise InvalidSnapshot("; ".join(self.errors))

    def report(self):
        return {
            "directory": str(self.directory),
            "manifest_sha256": hashlib.sha256(self.manifest.read_bytes()).hexdigest(),
            "records": len(self.rows),
            "unique_binary_files": self.unique_files,
            "counter_resets": self.resets,
            "size_mismatches": self.size_mismatches,
            "status": "invalid" if self.errors else "structurally_valid",
            "errors": self.errors,
            "note": "Structural validation does not establish model capability or prompt provenance.",
        }

    def matches(self, name):
        return [row for row in self.rows if row["name"] == name]

    def read(self, row):
        import numpy as np
        self.require_valid()
        array = np.fromfile(self.directory / row["file"], dtype=np.float32)
        return array.reshape(tuple(reversed(row["ne"])))

    def ffn_input(self, layer):
        self.require_valid()
        topks = self.matches(f"ffn_moe_topk-{layer}")
        if len(topks) != 1:
            raise InvalidSnapshot(f"Layer {layer}: expected one routing event, found {len(topks)}")
        topk = topks[0]
        candidates = [
            row for row in self.matches(f"hc_mixed-{layer}")
            if row["idx"] < topk["idx"]
        ]
        if not candidates:
            raise InvalidSnapshot(f"Layer {layer}: FFN pre-router input missing")
        mixed = candidates[-1]
        width, tokens, n2, n3 = mixed["ne"]
        if width != 2048 or n2 != 1 or n3 != 1:
            raise InvalidSnapshot(f"Layer {layer}: not a single HC-mixed token stream")
        if topk["ne"][1:] != [tokens, 1, 1]:
            raise InvalidSnapshot(f"Layer {layer}: router/input token axes disagree")
        weights = self.matches(f"ffn_moe_weights_norm-{layer}")
        if len(weights) != 1 or weights[0]["ne"] != topk["ne"]:
            raise InvalidSnapshot(f"Layer {layer}: normalized routing weights missing or mismatched")
        return mixed, topk, weights[0]


def check_router(snapshot, weight_dir, layers):
    import numpy as np
    import torch
    import torch.nn.functional as F
    import torch_directml

    snapshot.require_valid()
    device = torch_directml.device()
    if device.type == "cpu":
        raise RuntimeError("GPU required; CPU execution is not enabled")
    results = []
    with torch.no_grad():
        for layer in layers:
            mixed, routed, normalized = snapshot.ffn_input(layer)
            source = snapshot.read(mixed).reshape(-1, 2048)
            x = torch.tensor(source, dtype=torch.float32, device=device)
            router_path = Path(weight_dir) / f"blk_{layer}_ffn_gate_inp_weight.npy"
            router_data = np.load(router_path, mmap_mode="r")
            router = torch.tensor(np.array(router_data, copy=True), dtype=torch.float32, device=device)
            scores = x @ router.T
            count = routed["ne"][0]
            predicted_scores, predicted_ids = torch.topk(scores, count, dim=-1)
            raw_expected = torch.tensor(
                snapshot.read(routed).reshape(-1, count), dtype=torch.float32, device=device
            )
            if not bool(torch.all(raw_expected == raw_expected.round()).item()):
                raise InvalidSnapshot(f"Layer {layer}: noninteger expert ids in dump")
            expected_ids = raw_expected.to(torch.int64)
            expected_weights = torch.tensor(
                snapshot.read(normalized).reshape(-1, count), dtype=torch.float32, device=device
            )
            predicted_id_rows = predicted_ids.cpu().tolist()
            expected_id_rows = expected_ids.cpu().tolist()
            correct = sum(set(left) == set(right) for left, right in zip(predicted_id_rows, expected_id_rows))
            captured_scores = scores.gather(1, expected_ids)
            recalculated_weights = F.softmax(captured_scores, dim=-1)
            error = (recalculated_weights - expected_weights).abs().max().item()
            diagnostics = {
                "captured_weight_sum_min": expected_weights.sum(-1).min().item(),
                "captured_weight_sum_max": expected_weights.sum(-1).max().item(),
            }
            logged_scores = snapshot.matches(f"ffn_moe_logits-{layer}")
            if len(logged_scores) == 1:
                recorded_scores = torch.tensor(
                    snapshot.read(logged_scores[0]).reshape(scores.shape),
                    dtype=torch.float32, device=device,
                )
                diagnostics["logits_max_abs_error"] = (scores - recorded_scores).abs().max().item()
                diagnostics["logged_logit_softmax_weight_max_error"] = (
                    F.softmax(recorded_scores.gather(1, expected_ids), -1) - expected_weights
                ).abs().max().item()
            results.append({
                "layer": layer,
                "diagnostics": diagnostics,
                "input_file": mixed["file"],
                "input_sha256": hashlib.sha256((snapshot.directory / mixed["file"]).read_bytes()).hexdigest(),
                "router_sha256": hashlib.sha256(router_path.read_bytes()).hexdigest(),
                "tokens": len(source),
                "topk_exact_sets": correct,
                "normalized_weight_max_abs_error": error,
                "status": "pass" if correct == len(source) and error <= 1e-4 else "fail",
            })
            del router, router_data, x, scores, predicted_scores, predicted_ids
    return {
        "device": str(device),
        "comparison": "source FFN pre-router HC-mixed inputs vs captured source router outputs",
        "status": "pass" if all(row["status"] == "pass" for row in results) else "fail",
        "life_transfer_proven": False,
        "layers": results,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--router-check", action="store_true")
    parser.add_argument("--layers", default="0,1,2,3,7,15,23,31,39")
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    snapshot = Snapshot(args.directory)
    report = snapshot.report()
    if args.router_check and not snapshot.errors:
        report["router_check"] = check_router(
            snapshot, args.weights, [int(layer) for layer in args.layers.split(",")]
        )
    serialized = json.dumps(report, ensure_ascii=False, indent=2)
    if args.report:
        with args.report.open("x", encoding="utf-8") as stream:
            stream.write(serialized + "\n")
    summary = dict(report)
    if "router_check" in summary:
        check = dict(summary["router_check"])
        layer_results = check.pop("layers")
        check["layers_tested"] = len(layer_results)
        check["passed_layers"] = sum(row["status"] == "pass" for row in layer_results)
        check["tokens_tested"] = sum(row["tokens"] for row in layer_results)
        check["topk_exact_sets"] = sum(row["topk_exact_sets"] for row in layer_results)
        check["max_weight_error"] = max(row["normalized_weight_max_abs_error"] for row in layer_results)
        summary["router_check"] = check
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    failed = bool(snapshot.errors) or report.get("router_check", {}).get("status") == "fail"
    return 2 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
