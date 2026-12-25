import contextlib
import importlib.util
import io
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from analyze_activations import InvalidSnapshot, Snapshot
import run_diverse_dump


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="tmp_activation_evidence_")
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)

    def create(self, rows):
        for row in rows:
            count = 1
            for value in row["ne"]:
                count *= value
            (self.directory / row["file"]).write_bytes(struct.pack("<f", 0.0) * count)
        (self.directory / "manifest.jsonl").write_text(
            "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
        )
        return Snapshot(self.directory)

    def row(self, index, name, ne):
        return {"idx": index, "name": name, "ne": ne, "file": f"{index:05d}.f32"}

    def test_duplicate_process_output_is_rejected(self):
        row = self.row(0, "hc_mixed-0", [2048, 1, 1, 1])
        snapshot = self.create([row, row])
        self.assertEqual(snapshot.resets, 1)
        with self.assertRaises(InvalidSnapshot):
            snapshot.require_valid()

    def test_changed_tensor_shape_is_rejected(self):
        row = self.row(0, "hc_mixed-0", [2048, 1, 1, 1])
        self.create([row])
        (self.directory / row["file"]).write_bytes(b"\0" * 4)
        snapshot = Snapshot(self.directory)
        with self.assertRaises(InvalidSnapshot):
            snapshot.require_valid()

    def test_ffn_input_uses_second_hc_mix_not_layer_output(self):
        rows = [
            self.row(0, "hc_mixed-3", [2048, 2, 1, 1]),
            self.row(1, "hc_mixed-3", [2048, 2, 1, 1]),
            self.row(2, "ffn_moe_topk-3", [8, 2, 1, 1]),
            self.row(3, "ffn_moe_weights_norm-3", [8, 2, 1, 1]),
            self.row(4, "l_last-3", [2048, 4, 2, 1]),
        ]
        mixed, _, _ = self.create(rows).ffn_input(3)
        self.assertEqual(mixed["idx"], 1)

    def test_missing_ffn_input_fails_instead_of_substituting_residual(self):
        rows = [
            self.row(0, "l_last-39", [2048, 4, 1, 1]),
            self.row(1, "ffn_moe_topk-39", [8, 1, 1, 1]),
            self.row(2, "ffn_moe_weights_norm-39", [8, 1, 1, 1]),
        ]
        with self.assertRaises(InvalidSnapshot):
            self.create(rows).ffn_input(39)

    def test_token_axis_mismatch_is_rejected(self):
        rows = [
            self.row(0, "hc_mixed-39", [2048, 3, 1, 1]),
            self.row(1, "ffn_moe_topk-39", [8, 1, 1, 1]),
            self.row(2, "ffn_moe_weights_norm-39", [8, 1, 1, 1]),
        ]
        with self.assertRaises(InvalidSnapshot):
            self.create(rows).ffn_input(39)

    def test_dry_run_never_launches_model(self):
        output = io.StringIO()
        with patch("sys.argv", ["run_diverse_dump.py", "--limit", "8"]), \
                patch("run_diverse_dump.subprocess.run") as launch, \
                contextlib.redirect_stdout(output):
            self.assertEqual(run_diverse_dump.main(), 0)
        launch.assert_not_called()
        self.assertFalse(json.loads(output.getvalue())["existing_dumps_modified"])

    def test_existing_metadata_is_not_overwritten(self):
        path = self.directory / "request.json"
        run_diverse_dump.write_json(path, {"prompt": "original"})
        with self.assertRaises(FileExistsError):
            run_diverse_dump.write_json(path, {"prompt": "replacement"})
        self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["prompt"], "original")

    def test_independent_prompt_directories(self):
        class Completed:
            stdout = "0"
            returncode = 0

        def simulate(command, **options):
            if command[0] == "powershell.exe":
                return Completed()
            directory = Path(options["env"]["LLAMA_DUMP_DIR"])
            rows = []
            for layer in range(40):
                for name, ne in [
                    (f"hc_mixed-{layer}", [2048, 1, 1, 1]),
                    (f"ffn_moe_topk-{layer}", [8, 1, 1, 1]),
                    (f"ffn_moe_weights_norm-{layer}", [8, 1, 1, 1]),
                ]:
                    row = self.row(len(rows), name, ne)
                    rows.append(row)
                    count = 1
                    for value in ne:
                        count *= value
                    (directory / row["file"]).write_bytes(b"\0" * (count * 4))
            (directory / "manifest.jsonl").write_text(
                "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
            )
            return Completed()

        executable = self.directory / "test_exe"
        model = self.directory / "test_model"
        executable.write_bytes(b"not executable")
        model.write_bytes(b"not a model")
        with patch.object(run_diverse_dump, "EXE", executable), \
                patch.object(run_diverse_dump, "MODEL", model), \
                patch("sys.argv", ["run_diverse_dump.py", "--execute", "--limit", "2", "--output-root", str(self.directory)]), \
                patch("run_diverse_dump.subprocess.run", side_effect=simulate), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run_diverse_dump.main(), 0)
        manifests = list(self.directory.glob("*/prompt_*/manifest.jsonl"))
        self.assertEqual(len(manifests), 2)
        self.assertNotEqual(manifests[0].parent, manifests[1].parent)
        for manifest in manifests:
            Snapshot(manifest.parent).require_valid()


@unittest.skipUnless(importlib.util.find_spec("torch_directml"), "DirectML unavailable")
class GPUOperatorTests(unittest.TestCase):
    def test_silu_and_explicit_axis_gather(self):
        import torch
        import torch.nn.functional as F
        import torch_directml
        device = torch_directml.device()
        self.assertNotEqual(device.type, "cpu")
        with torch.no_grad():
            matrix = torch.tensor([[1.0, 4.0, 2.0], [5.0, 3.0, 6.0]], device=device)
            indices = torch.tensor([[1, 0], [2, 1]], device=device)
            self.assertEqual(matrix.gather(1, indices).cpu().tolist(), [[4.0, 1.0], [6.0, 3.0]])
            x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], device=device)
            self.assertLess(float((F.silu(x) - x * torch.sigmoid(x)).abs().max().item()), 1e-6)
            self.assertLess(float(F.silu(x)[0].item()), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
