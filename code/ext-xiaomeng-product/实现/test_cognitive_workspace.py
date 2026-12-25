"""Tests for the environment-independent cognitive workspace."""

from __future__ import annotations

import json
import math
import unittest
from dataclasses import FrozenInstanceError
from types import MappingProxyType
from unittest.mock import patch

from cognitive_contracts import Observation
from cognitive_workspace import CognitiveWorkspace, WorkspaceItem


class WorkspaceItemTests(unittest.TestCase):
    def make_item(
        self,
        item_id: str = "item",
        *,
        kind: str = "note",
        payload: object | None = None,
        activation: float = 1.0,
        confidence: float = 0.5,
        source_ref: str | None = "test-source",
        created_mono_ns: int = 10,
        last_activated_mono_ns: int = 10,
    ) -> WorkspaceItem:
        return WorkspaceItem(
            item_id=item_id,
            kind=kind,
            payload={"value": item_id} if payload is None else payload,  # type: ignore[arg-type]
            activation=activation,
            confidence=confidence,
            source_ref=source_ref,
            created_mono_ns=created_mono_ns,
            last_activated_mono_ns=last_activated_mono_ns,
        )

    def test_accepts_json_primitives_and_nested_values(self) -> None:
        item = self.make_item(
            payload={
                "null": None,
                "boolean": True,
                "integer": 2,
                "float": 2.5,
                "text": "ok",
                "nested": {"items": ["x", 3]},
            }
        )

        self.assertIsInstance(item.payload, MappingProxyType)
        self.assertEqual(item.payload["nested"]["items"], ("x", 3))

    def test_rejects_blank_item_id(self) -> None:
        with self.assertRaises(ValueError):
            self.make_item(item_id=" \t")

    def test_rejects_non_string_item_id(self) -> None:
        with self.assertRaises(TypeError):
            self.make_item(item_id=3)  # type: ignore[arg-type]

    def test_rejects_blank_kind(self) -> None:
        with self.assertRaises(ValueError):
            self.make_item(kind="")

    def test_rejects_non_mapping_payload(self) -> None:
        with self.assertRaises(TypeError):
            self.make_item(payload=["not", "a", "mapping"])

    def test_rejects_non_string_payload_key(self) -> None:
        with self.assertRaises(TypeError):
            self.make_item(payload={1: "value"})

    def test_rejects_nan_in_payload(self) -> None:
        with self.assertRaises(ValueError):
            self.make_item(payload={"bad": math.nan})

    def test_rejects_infinity_in_payload(self) -> None:
        with self.assertRaises(ValueError):
            self.make_item(payload={"bad": math.inf})

    def test_rejects_set_in_payload(self) -> None:
        with self.assertRaises(TypeError):
            self.make_item(payload={"bad": {"not", "json"}})

    def test_rejects_bytes_in_payload(self) -> None:
        with self.assertRaises(TypeError):
            self.make_item(payload={"bad": b"not-json"})

    def test_rejects_arbitrary_object_in_payload(self) -> None:
        with self.assertRaises(TypeError):
            self.make_item(payload={"bad": object()})

    def test_rejects_cyclic_payload(self) -> None:
        payload: dict[str, object] = {}
        payload["self"] = payload

        with self.assertRaises(ValueError):
            self.make_item(payload=payload)

    def test_rejects_negative_activation(self) -> None:
        with self.assertRaises(ValueError):
            self.make_item(activation=-0.01)

    def test_rejects_nonfinite_activation(self) -> None:
        with self.assertRaises(ValueError):
            self.make_item(activation=math.inf)

    def test_rejects_confidence_outside_closed_interval(self) -> None:
        with self.assertRaises(ValueError):
            self.make_item(confidence=-0.01)
        with self.assertRaises(ValueError):
            self.make_item(confidence=1.01)

    def test_rejects_nonfinite_confidence(self) -> None:
        with self.assertRaises(ValueError):
            self.make_item(confidence=math.nan)

    def test_rejects_negative_timestamps(self) -> None:
        with self.assertRaises(ValueError):
            self.make_item(created_mono_ns=-1)
        with self.assertRaises(ValueError):
            self.make_item(last_activated_mono_ns=-1)

    def test_rejects_boolean_timestamp(self) -> None:
        with self.assertRaises(TypeError):
            self.make_item(created_mono_ns=True)  # type: ignore[arg-type]

    def test_item_is_frozen(self) -> None:
        item = self.make_item()

        with self.assertRaises(FrozenInstanceError):
            item.activation = 2.0  # type: ignore[misc]

    def test_payload_is_immutable_and_detached_from_input(self) -> None:
        payload = {"nested": {"values": [1]}}
        item = self.make_item(payload=payload)
        payload["nested"]["values"].append(2)

        self.assertEqual(item.payload["nested"]["values"], (1,))
        with self.assertRaises(TypeError):
            item.payload["new"] = "value"  # type: ignore[index]


class CognitiveWorkspaceTests(unittest.TestCase):
    def make_item(
        self,
        item_id: str,
        *,
        activation: float = 1.0,
        confidence: float = 0.5,
        timestamp: int = 10,
        payload: object | None = None,
    ) -> WorkspaceItem:
        return WorkspaceItem(
            item_id=item_id,
            kind="note",
            payload={"value": item_id} if payload is None else payload,  # type: ignore[arg-type]
            activation=activation,
            confidence=confidence,
            source_ref="test-source",
            created_mono_ns=timestamp,
            last_activated_mono_ns=timestamp,
        )

    def test_default_configuration(self) -> None:
        workspace = CognitiveWorkspace()

        self.assertEqual(workspace.capacity, 7)
        self.assertEqual(workspace.activation_decay, 0.95)
        self.assertEqual(workspace.snapshot(), ())

    def test_rejects_non_integer_capacity(self) -> None:
        with self.assertRaises(TypeError):
            CognitiveWorkspace(capacity=1.5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            CognitiveWorkspace(capacity=True)  # type: ignore[arg-type]

    def test_rejects_non_positive_capacity(self) -> None:
        with self.assertRaises(ValueError):
            CognitiveWorkspace(capacity=0)
        with self.assertRaises(ValueError):
            CognitiveWorkspace(capacity=-1)

    def test_rejects_invalid_decay(self) -> None:
        with self.assertRaises(ValueError):
            CognitiveWorkspace(activation_decay=-0.01)
        with self.assertRaises(ValueError):
            CognitiveWorkspace(activation_decay=1.01)
        with self.assertRaises(ValueError):
            CognitiveWorkspace(activation_decay=math.nan)
        with self.assertRaises(TypeError):
            CognitiveWorkspace(activation_decay="0.5")  # type: ignore[arg-type]

    def test_put_requires_workspace_item(self) -> None:
        with self.assertRaises(TypeError):
            CognitiveWorkspace().put("not-an-item")  # type: ignore[arg-type]

    def test_put_retains_item_below_capacity(self) -> None:
        workspace = CognitiveWorkspace(capacity=2)
        item = self.make_item("first")

        self.assertTrue(workspace.put(item))
        self.assertIs(workspace.get("first"), item)
        self.assertEqual(len(workspace.snapshot()), 1)

    def test_duplicate_put_replaces_without_growth_and_returns_true(self) -> None:
        workspace = CognitiveWorkspace(capacity=1)
        initial = self.make_item("same", activation=1.0, timestamp=1)
        replacement = self.make_item("same", activation=9.0, timestamp=2)

        self.assertTrue(workspace.put(initial))
        self.assertTrue(workspace.put(replacement))
        self.assertEqual(len(workspace.snapshot()), 1)
        self.assertIs(workspace.get("same"), replacement)
        self.assertEqual(workspace.get("same").activation, 9.0)  # type: ignore[union-attr]

    def test_capacity_evicts_lowest_competition_score(self) -> None:
        workspace = CognitiveWorkspace(capacity=2)
        low = self.make_item("low", activation=0.0, confidence=0.0, timestamp=10)
        medium = self.make_item("medium", activation=1.0, confidence=0.0, timestamp=10)
        high = self.make_item("high", activation=2.0, confidence=0.0, timestamp=10)

        workspace.put(low)
        workspace.put(medium)

        self.assertTrue(workspace.put(high))
        self.assertIsNone(workspace.get("low"))
        self.assertEqual({item.item_id for item in workspace.snapshot()}, {"medium", "high"})

    def test_capacity_rejects_new_lowest_candidate(self) -> None:
        workspace = CognitiveWorkspace(capacity=1)
        existing = self.make_item("existing", activation=2.0, confidence=1.0, timestamp=10)
        rejected = self.make_item("rejected", activation=0.0, confidence=0.0, timestamp=10)

        self.assertTrue(workspace.put(existing))
        self.assertFalse(workspace.put(rejected))
        self.assertEqual(workspace.snapshot(), (existing,))

    def test_capacity_scoring_includes_recency(self) -> None:
        workspace = CognitiveWorkspace(capacity=1)
        older = self.make_item("older", activation=1.0, confidence=0.0, timestamp=0)
        newer = self.make_item("newer", activation=0.5, confidence=0.0, timestamp=10)

        workspace.put(older)

        self.assertTrue(workspace.put(newer))
        self.assertEqual(workspace.snapshot(), (newer,))

    def test_capacity_scoring_includes_confidence(self) -> None:
        workspace = CognitiveWorkspace(capacity=1)
        less_confident = self.make_item("less", activation=1.0, confidence=0.0)
        more_confident = self.make_item("more", activation=0.2, confidence=1.0)

        workspace.put(less_confident)

        self.assertTrue(workspace.put(more_confident))
        self.assertEqual(workspace.snapshot(), (more_confident,))

    def test_tied_eviction_uses_item_id_deterministically(self) -> None:
        workspace = CognitiveWorkspace(capacity=2)
        for item_id in ("a", "b"):
            self.assertTrue(workspace.put(self.make_item(item_id, activation=1.0, confidence=0.5)))

        self.assertFalse(workspace.put(self.make_item("z", activation=1.0, confidence=0.5)))
        self.assertEqual(tuple(item.item_id for item in workspace.snapshot()), ("a", "b"))

        self.assertTrue(workspace.put(self.make_item("0", activation=1.0, confidence=0.5)))
        self.assertEqual(tuple(item.item_id for item in workspace.snapshot()), ("0", "a"))

    def test_activate_updates_activation_and_controlled_timestamp(self) -> None:
        workspace = CognitiveWorkspace()
        item = self.make_item("item", activation=1.0, timestamp=5)
        workspace.put(item)

        self.assertTrue(workspace.activate("item", amount=1.5, now_mono_ns=20))
        updated = workspace.get("item")
        self.assertEqual(updated.activation, 2.5)  # type: ignore[union-attr]
        self.assertEqual(updated.created_mono_ns, 5)  # type: ignore[union-attr]
        self.assertEqual(updated.last_activated_mono_ns, 20)  # type: ignore[union-attr]

    def test_activate_zero_amount_still_records_controlled_timestamp(self) -> None:
        workspace = CognitiveWorkspace()
        workspace.put(self.make_item("item", activation=3.0, timestamp=5))

        self.assertTrue(workspace.activate("item", amount=0.0, now_mono_ns=21))
        updated = workspace.get("item")
        self.assertEqual(updated.activation, 3.0)  # type: ignore[union-attr]
        self.assertEqual(updated.last_activated_mono_ns, 21)  # type: ignore[union-attr]

    def test_activate_missing_id_returns_false(self) -> None:
        workspace = CognitiveWorkspace()

        self.assertFalse(workspace.activate("missing", now_mono_ns=1))

    def test_activate_rejects_invalid_amount_or_timestamp(self) -> None:
        workspace = CognitiveWorkspace()
        workspace.put(self.make_item("item"))

        with self.assertRaises(ValueError):
            workspace.activate("item", amount=-0.1, now_mono_ns=1)
        with self.assertRaises(ValueError):
            workspace.activate("item", amount=math.inf, now_mono_ns=1)
        with self.assertRaises(ValueError):
            workspace.activate("item", now_mono_ns=-1)

    def test_activate_rejects_resulting_infinite_activation(self) -> None:
        workspace = CognitiveWorkspace()
        workspace.put(self.make_item("item", activation=float.fromhex("0x1.fffffffffffffp+1023")))

        with self.assertRaises(ValueError):
            workspace.activate(
                "item",
                amount=float.fromhex("0x1.fffffffffffffp+1023"),
                now_mono_ns=1,
            )

    def test_decay_applies_factor_and_preserves_timestamp(self) -> None:
        workspace = CognitiveWorkspace(activation_decay=0.25)
        workspace.put(self.make_item("item", activation=8.0, timestamp=8))

        workspace.decay()
        updated = workspace.get("item")
        self.assertEqual(updated.activation, 2.0)  # type: ignore[union-attr]
        self.assertEqual(updated.last_activated_mono_ns, 8)  # type: ignore[union-attr]

    def test_remove_returns_boolean(self) -> None:
        workspace = CognitiveWorkspace()
        workspace.put(self.make_item("item"))

        self.assertTrue(workspace.remove("item"))
        self.assertFalse(workspace.remove("item"))
        self.assertEqual(workspace.snapshot(), ())

    def test_clear_removes_all_items(self) -> None:
        workspace = CognitiveWorkspace()
        workspace.put(self.make_item("a"))
        workspace.put(self.make_item("b"))

        workspace.clear()

        self.assertEqual(workspace.snapshot(), ())

    def test_snapshot_is_stably_sorted_by_item_id(self) -> None:
        workspace = CognitiveWorkspace()
        for item_id in ("z", "a", "m"):
            workspace.put(self.make_item(item_id))

        self.assertEqual(tuple(item.item_id for item in workspace.snapshot()), ("a", "m", "z"))

    def test_top_uses_competition_order_and_limit(self) -> None:
        workspace = CognitiveWorkspace()
        workspace.put(self.make_item("a", activation=2.0, confidence=0.0, timestamp=0))
        workspace.put(self.make_item("b", activation=0.5, confidence=0.5, timestamp=5))
        workspace.put(self.make_item("c", activation=0.0, confidence=0.0, timestamp=10))

        self.assertEqual(tuple(item.item_id for item in workspace.top()), ("a", "b", "c"))
        self.assertEqual(tuple(item.item_id for item in workspace.top(2)), ("a", "b"))
        self.assertEqual(workspace.top(0), ())

    def test_top_validates_limit(self) -> None:
        workspace = CognitiveWorkspace()

        with self.assertRaises(ValueError):
            workspace.top(-1)
        with self.assertRaises(TypeError):
            workspace.top(True)  # type: ignore[arg-type]

    def test_to_dict_returns_fresh_ordinary_json_structure(self) -> None:
        workspace = CognitiveWorkspace()
        workspace.put(self.make_item("item", payload={"nested": {"values": [1]}}))

        serialized = workspace.to_dict()
        serialized["items"][0]["payload"]["nested"]["values"].append(2)

        current = workspace.to_dict()
        self.assertEqual(current["items"][0]["payload"]["nested"]["values"], [1])
        self.assertIsInstance(current["items"][0]["payload"], dict)

    def test_to_dict_uses_stable_item_order(self) -> None:
        workspace = CognitiveWorkspace()
        workspace.put(self.make_item("z"))
        workspace.put(self.make_item("a"))

        self.assertEqual(
            [item["item_id"] for item in workspace.to_dict()["items"]],
            ["a", "z"],
        )

    def test_canonical_json_is_stable_across_insertion_order(self) -> None:
        first = CognitiveWorkspace(capacity=3)
        second = CognitiveWorkspace(capacity=3)
        item_a = self.make_item("a", payload={"z": 1, "a": [2, 3]})
        item_b = self.make_item("b", payload={"environment_id": "sim-b"})

        first.put(item_b)
        first.put(item_a)
        second.put(item_a)
        second.put(item_b)

        self.assertEqual(first.canonical_json(), second.canonical_json())
        self.assertEqual(json.loads(first.canonical_json()), first.to_dict())

    def test_environment_contracts_are_passive_payload_data(self) -> None:
        screen_observation = Observation(
            observation_id="screen-observation",
            environment_id="screen",
            environment_version="v1",
            values=(1.0,),
            metadata={"pixels": 10},
            evidence_status="OBSERVED",
        )
        simulator_observation = Observation(
            observation_id="sim-observation",
            environment_id="simulator",
            environment_version="v2",
            values=(2.0,),
            metadata={"state": "ready"},
            evidence_status="OBSERVED",
        )
        workspace = CognitiveWorkspace(capacity=2)

        self.assertTrue(workspace.put(self.make_item("screen", payload=screen_observation.to_dict())))
        self.assertTrue(workspace.put(self.make_item("sim", payload=simulator_observation.to_dict())))

        payloads = [item.payload for item in workspace.snapshot()]
        self.assertEqual(payloads[0]["environment_id"], "screen")
        self.assertEqual(payloads[1]["environment_id"], "simulator")

    def test_operations_have_no_file_or_network_side_effects(self) -> None:
        workspace = CognitiveWorkspace()
        item = self.make_item("item")

        with patch("builtins.open", side_effect=AssertionError("unexpected file I/O")):
            with patch("socket.socket", side_effect=AssertionError("unexpected network I/O")):
                self.assertTrue(workspace.put(item))
                self.assertTrue(workspace.activate("item", now_mono_ns=2))
                workspace.decay()
                self.assertEqual(workspace.to_dict()["items"][0]["item_id"], "item")


if __name__ == "__main__":
    unittest.main()
