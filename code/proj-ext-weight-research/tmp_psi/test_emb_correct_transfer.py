import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from emb_correct_transfer import build_token_mapping, byte_decoder, file_hash, write_bundle


def encoded(raw):
    encoder = {byte: char for char, byte in byte_decoder().items()}
    return "".join(encoder[byte] for byte in raw)


def mapping(tokens, source, kinds=None):
    return build_token_mapping(tokens, {token: 286 + i for i, token in enumerate(tokens)},
                               286 + len(tokens), 30, 286, source,
                               kinds if kinds is not None else [1] * len(source))


class TokenMappingTests(unittest.TestCase):
    def test_byte_encoding(self):
        decoder = byte_decoder()
        self.assertEqual(len(decoder), 256)
        self.assertEqual(set(decoder.values()), set(range(256)))
        self.assertEqual(decoder["Ġ"], 32)
        self.assertEqual(decoder["Ċ"], 10)
        self.assertEqual(decoder["Ā"], 0)
        self.assertEqual(decoder["é"], 233)

    def test_content_ids_include_reserved_offset(self):
        ids, status, _ = mapping(["中国", "北京"], [encoded("北京".encode()), encoded("中国".encode())])
        self.assertEqual(ids[286], 1)
        self.assertEqual(ids[287], 0)
        self.assertTrue(np.all(ids[:30] == -1))
        self.assertEqual(status[0], "unmapped_control")

    def test_invalid_utf8_byte_tokens_do_not_collapse(self):
        ids, _, _ = mapping([], [encoded(b"\x80"), encoded(b"\x81")])
        self.assertEqual(ids[30 + 128], 0)
        self.assertEqual(ids[30 + 129], 1)

    def test_duplicate_source_spelling_is_not_guessed(self):
        ids, status, ambiguous = mapping(["中国"], [encoded("中国".encode())] * 2)
        self.assertEqual(ids[286], -1)
        self.assertEqual(status[286], "ambiguous")
        self.assertEqual(ambiguous, [{"target_id": 286, "source_ids": [0, 1]}])

    def test_source_control_is_not_ordinary_text(self):
        ids, status, _ = mapping(["<外>"], [encoded("<外>".encode())], [3])
        self.assertEqual(ids[286], -1)
        self.assertEqual(status[286], "unmatched_content")

    def test_unmatched_content_is_explicit(self):
        ids, status, _ = mapping(["没有"], [encoded(b"present")])
        self.assertEqual(ids[286], -1)
        self.assertEqual(status[286], "unmatched_content")

    def test_wrong_target_index_fails(self):
        with self.assertRaisesRegex(ValueError, "ID"):
            build_token_mapping(["中国"], {"中国": 0}, 287, 30, 286,
                                [encoded("中国".encode())], [1])

    def test_wrong_layout_fails(self):
        with self.assertRaisesRegex(ValueError, "layout"):
            build_token_mapping([], {}, 285, 30, 285, [], [])

    def test_token_type_count_must_match(self):
        with self.assertRaisesRegex(ValueError, "counts"):
            mapping(["中国"], [encoded("中国".encode())], [])

    def test_bundle_preserves_existing_assets_and_separate_roles(self):
        with tempfile.TemporaryDirectory(prefix="psi_token_contract_") as parent:
            root = Path(parent)
            old = root / "life_emb_str.npy"
            np.save(old, np.array([[99.0]], dtype=np.float32))
            old_hash = file_hash(old)
            target = root / "paired"
            values = {"life_ids": np.array([286]), "source_ids": np.array([12]),
                      "input_directions": np.array([[1.0, 2.0]], dtype=np.float32),
                      "output_directions": np.array([[3.0, 4.0]], dtype=np.float32)}
            manifest = {"runnable_model": False}
            write_bundle(target, values, {"status": ["matched"]}, manifest)
            saved = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
            self.assertFalse(saved["runnable_model"])
            for name, digest in saved["files_sha256"].items():
                self.assertEqual(file_hash(target / name), digest)
            np.testing.assert_array_equal(np.load(target / "input_directions.npy"), values["input_directions"])
            np.testing.assert_array_equal(np.load(target / "output_directions.npy"), values["output_directions"])
            self.assertEqual(file_hash(old), old_hash)
            with self.assertRaises(FileExistsError):
                write_bundle(target, values, {}, {})
            self.assertEqual(file_hash(old), old_hash)


if __name__ == "__main__":
    unittest.main()
