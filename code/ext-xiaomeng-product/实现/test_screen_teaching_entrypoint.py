from screen_teaching_runtime import run_smoke


def test_isolated_entrypoint_uses_pixel_verified_virtual_actions(tmp_path):
    result = run_smoke(steps=3, storage_root=tmp_path)
    assert result["verified"] == 3
    assert result["inconclusive"] == 0
    assert result["event_stats"]["total_visual_events"] == 4
    assert result["event_stats"]["total_keyboard_events"] == 6
