import queue
import threading
import unittest
from types import SimpleNamespace

try:
    import numpy as np
except ModuleNotFoundError:
    np = None

from RealtimeSTT.core.recording_buffers import queue_recorded_audio
from RealtimeSTT.core.transcription_api import result


class RecorderStub:
    """Minimal recorder state needed by queue_recorded_audio() and result()."""

    def __init__(self):
        self.recorded_audio_queue = queue.Queue()
        self.interrupt_stop_event = threading.Event()
        self.was_interrupted = threading.Event()
        self.is_shut_down = False
        self.last_recording_start_time = None
        self.last_recording_stop_time = None
        self.last_transcription_metadata = None
        self._current_recording_start = None
        self._current_recording_stop = None
        self._force_current_recording_lowercase_start = False
        self.transcribed_text = "hello"

    def wait_audio(self):
        """Pick up the oldest queued recording, the way wait_for_recorded_audio() does."""
        item = self.recorded_audio_queue.get_nowait()
        self._current_recording_start = item.get("recording_start")
        self._current_recording_stop = item.get("recording_stop")

    def transcribe(self, word_timestamps=None):
        return self.transcribed_text


def _frames():
    return [b"\x00\x00" * 160]


@unittest.skipIf(np is None, "NumPy is required for recording time tests")
class QueueRecordedAudioTimesTests(unittest.TestCase):
    def test_queue_entry_carries_recording_times(self):
        recorder = RecorderStub()
        queue_recorded_audio(
            recorder,
            _frames(),
            tail_audio=np.zeros(4, dtype=np.float32),
            recording_start=100.0,
            recording_stop=102.5,
        )
        item = recorder.recorded_audio_queue.get_nowait()
        self.assertEqual(item["recording_start"], 100.0)
        self.assertEqual(item["recording_stop"], 102.5)

    def test_queue_entry_defaults_times_to_none(self):
        recorder = RecorderStub()
        queue_recorded_audio(recorder, _frames(), tail_audio=np.zeros(4, dtype=np.float32))
        item = recorder.recorded_audio_queue.get_nowait()
        self.assertIsNone(item["recording_start"])
        self.assertIsNone(item["recording_stop"])


@unittest.skipIf(np is None, "NumPy is required for recording time tests")
class ResultRecordingTimesTests(unittest.TestCase):
    def test_result_uses_picked_up_recording_not_latest_globals(self):
        recorder = RecorderStub()
        queue_recorded_audio(
            recorder, _frames(), tail_audio=np.zeros(4, dtype=np.float32),
            recording_start=10.0, recording_stop=11.0,
        )
        # A newer recording has already finished: the globals describe it, not the queued one.
        recorder.last_recording_start_time = 20.0
        recorder.last_recording_stop_time = 21.0

        r = result(recorder)

        self.assertEqual(r.text, "hello")
        self.assertEqual(r.recording_start, 10.0)
        self.assertEqual(r.recording_stop, 11.0)

    def test_backlog_pairs_each_sentence_with_its_own_times(self):
        recorder = RecorderStub()
        spans = [(10.0, 11.0), (12.0, 13.5), (14.0, 16.0)]
        for start, stop in spans:
            queue_recorded_audio(
                recorder, _frames(), tail_audio=np.zeros(4, dtype=np.float32),
                recording_start=start, recording_stop=stop,
            )
        # All three finished while the globals were overwritten by the newest recording.
        recorder.last_recording_start_time = spans[-1][0]
        recorder.last_recording_stop_time = spans[-1][1]

        got = []
        for text in ["first", "second", "third"]:
            recorder.transcribed_text = text
            r = result(recorder)
            got.append((r.text, r.recording_start, r.recording_stop))

        self.assertEqual(
            got,
            [
                ("first", 10.0, 11.0),
                ("second", 12.0, 13.5),
                ("third", 14.0, 16.0),
            ],
        )

    def test_result_returns_none_when_shut_down(self):
        recorder = RecorderStub()
        queue_recorded_audio(recorder, _frames(), tail_audio=np.zeros(4, dtype=np.float32))
        recorder.is_shut_down = True
        self.assertIsNone(result(recorder))


if __name__ == "__main__":
    unittest.main()
