from pathlib import Path

p = Path(__file__).resolve().parents[1] / "brain3" / "local_error_division.py"
s = p.read_text(encoding="utf-8").replace("\r\n", "\n")


def rep(old: str, new: str, name: str) -> None:
    global s
    n = s.count(old)
    if n != 1:
        raise RuntimeError(f"{name}: expected exactly one occurrence, got {n}")
    s = s.replace(old, new, 1)


rep(
'''        self.toggle_left = 0
        self.last_context.zero_()
        self.thought_ticks = 0

    def freeze_thought''',
'''        self.toggle_left = 0
        if self.corollary_pre_h.numel() > 0:
            self.corollary_pre_h.zero_()
            self.corollary_last.zero_()
            self.corollary_drive.zero_()
            self.corollary_gate.zero_()
        self.corollary_pending = False
        self.last_context.zero_()
        self.thought_ticks = 0

    def freeze_thought''',
'reset_thought')

rep(
'''    def snapshot_thought(self) -> dict[str, torch.Tensor]:
        """Read-only clone of the continuous ThinkState."""
        return {
            "H_prev": self.H_prev.clone(),
            "input_trace": self.input_trace.clone(),
            "binding_trace": self.binding_trace.clone(),
            "hidden_trace": self.hidden_trace.clone(),
        }
''',
'''    def snapshot_thought(self) -> dict[str, torch.Tensor]:
        """Read-only clone of the continuous ThinkState."""
        snapshot = {
            "H_prev": self.H_prev.clone(),
            "input_trace": self.input_trace.clone(),
            "binding_trace": self.binding_trace.clone(),
            "hidden_trace": self.hidden_trace.clone(),
        }
        if self.corollary_pre_h.numel() > 0:
            snapshot["corollary_pre_h"] = self.corollary_pre_h.clone()
            snapshot["corollary_last"] = self.corollary_last.clone()
            snapshot["corollary_drive"] = self.corollary_drive.clone()
            snapshot["corollary_gate"] = self.corollary_gate.clone()
            snapshot["corollary_pending"] = torch.tensor(
                1 if self.corollary_pending else 0, dtype=torch.int64)
        return snapshot
''',
'snapshot_thought')

rep(
'''        self.toggle_left = 0
        self.last_context.zero_()
        self.thought_ticks = 0
        self.logit_a.zero_()
        self.a = torch.sigmoid(self.logit_a)

    # strict checkpoint''',
'''        self.toggle_left = 0
        if self.corollary_pre_h.numel() > 0:
            self.corollary_pre_h.zero_()
            self.corollary_last.zero_()
            self.corollary_drive.zero_()
            self.corollary_gate.zero_()
        self.corollary_pending = False
        self.last_context.zero_()
        self.thought_ticks = 0
        self.logit_a.zero_()
        self.a = torch.sigmoid(self.logit_a)

    # strict checkpoint''',
'reset_state')

rep(
'''            "last_error": float(self.last_error),
        }
''',
'''            "last_error": float(self.last_error),
            "corollary_pending": bool(self.corollary_pending),
        }
''',
'save pending')

rep(
'''        if self.cfg.action_readout:
            payload["tensors"]["A"] = self.A
        if self.cfg.hetero_state:
''',
'''        if self.cfg.action_readout:
            payload["tensors"]["A"] = self.A
        if int(self.cfg.corollary_dim) > 0:
            payload["tensors"]["R_cor"] = self.R_cor
            payload["tensors"]["corollary_pre_h"] = self.corollary_pre_h
            payload["tensors"]["corollary_last"] = self.corollary_last
            payload["tensors"]["corollary_drive"] = self.corollary_drive
            payload["tensors"]["corollary_gate"] = self.corollary_gate
        if self.cfg.hetero_state:
''',
'save corollary tensors')

rep(
'''        if field.cfg.action_readout:
            expected.add("A")
        if field.cfg.hetero_state:
''',
'''        if field.cfg.action_readout:
            expected.add("A")
        if int(field.cfg.corollary_dim) > 0:
            expected.add("R_cor")
            expected.add("corollary_pre_h")
            expected.add("corollary_last")
            expected.add("corollary_drive")
            expected.add("corollary_gate")
        if field.cfg.hetero_state:
''',
'load expected')

rep(
'''        field.error_ema = None if error_ema is None else torch.tensor(float(error_ema))
        field.parent_of = field.parent_of.long()
''',
'''        field.error_ema = None if error_ema is None else torch.tensor(float(error_ema))
        field.corollary_pending = bool(payload.get("corollary_pending", False))
        field.parent_of = field.parent_of.long()
''',
'load pending')

p.write_text(s.replace("\n", "\r\n"), encoding="utf-8", newline="")
print("A123 checkpoint/reset integration complete")
