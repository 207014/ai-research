import pytest

from event_extractor import ActionRecord, EventExtractor, VocalFeedback, VisualChange


FEEDS = (
    ("feed_sound", "_sound_buffer", {"timestamp": 0.0}),
    ("feed_visual", "_visual_buffer", {"timestamp": 1.25}),
    ("feed_action", "_action_buffer", {"timestamp": 2.5}),
    ("feed_vocal", "_vocal_buffer", {"timestamp": 3.75}),
)


@pytest.mark.parametrize("feed_name, buffer_name, event", FEEDS)
def test_feed_reads_timestamp_from_mapping(feed_name, buffer_name, event):
    extractor = EventExtractor()

    getattr(extractor, feed_name)(event)

    assert getattr(extractor, buffer_name)[-1][0] == event["timestamp"]


OBJECT_EVENTS = (
    ("feed_sound", "_sound_buffer", type("SoundEvent", (), {"timestamp": 4.0})()),
    ("feed_visual", "_visual_buffer", VisualChange(frame_id=1, timestamp=5.0, change_magnitude=0.1)),
    ("feed_action", "_action_buffer", ActionRecord(action_type="click", timestamp=6.0)),
    ("feed_vocal", "_vocal_buffer", VocalFeedback(vocal_type="tts_playback", content="test", timestamp=7.0)),
)


@pytest.mark.parametrize("feed_name, buffer_name, event", OBJECT_EVENTS)
def test_feed_reads_timestamp_from_object_attribute(feed_name, buffer_name, event):
    extractor = EventExtractor()

    getattr(extractor, feed_name)(event)

    assert getattr(extractor, buffer_name)[-1][0] == event.timestamp
