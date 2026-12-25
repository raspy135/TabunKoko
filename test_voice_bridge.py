"""Unit tests for voice_bridge.py (CPU TTS + speech.cpp oracle + STT button matching)."""
import struct
import unittest

from voice_bridge import (
    DEFAULT_ASR_MODEL,
    extract_button_query,
    match_button_label,
    parse_voice_command,
    pcm16_to_wav_bytes,
    wav_rms,
)


class TestVoiceCommands(unittest.TestCase):
    def test_hints_and_cancel(self):
        self.assertEqual(parse_voice_command("ここ"), ("hints", None))
        self.assertEqual(parse_voice_command("多分ここ"), ("hints", None))
        self.assertEqual(parse_voice_command("ヒント"), ("hints", None))
        self.assertEqual(parse_voice_command("キャンセル"), ("cancel", None))
        self.assertEqual(parse_voice_command("cancel"), ("cancel", None))

    def test_window_switch_and_field(self):
        self.assertEqual(parse_voice_command("次のウィンドウ"), ("switch", "right"))
        self.assertEqual(parse_voice_command("前"), ("switch", "left"))
        self.assertEqual(parse_voice_command("入力欄"), ("field", None))
        self.assertEqual(parse_voice_command("ジェスチャー"), ("gesture_toggle", None))

    def test_pick_open_hint_by_letter_phonetic_and_index(self):
        keys = ["A", "S", "D", "F"]
        self.assertEqual(parse_voice_command("S", active_hint_keys=keys), ("pick", "S"))
        self.assertEqual(parse_voice_command("エー", active_hint_keys=keys), ("pick", "A"))
        self.assertEqual(parse_voice_command("ディー", active_hint_keys=keys), ("pick", "D"))
        self.assertEqual(parse_voice_command("2番", active_hint_keys=keys), ("pick", "S"))
        self.assertEqual(parse_voice_command("決定", active_hint_keys=keys), ("pick", "ENTER"))

    def test_pick_open_hint_by_displayed_button_label(self):
        keys = ["A", "S", "D"]
        labels = ["キャリブレーション", "視線テスト", "設定"]
        self.assertEqual(
            parse_voice_command("視線テスト", active_hint_keys=keys, active_hint_labels=labels),
            ("pick", "S"),
        )
        self.assertEqual(
            parse_voice_command("設定を押して", active_hint_keys=keys, active_hint_labels=labels),
            ("pick", "D"),
        )

    def test_direct_button_query_when_hints_closed(self):
        self.assertEqual(parse_voice_command("保存を押して"), ("button", "保存を押して"))
        self.assertEqual(parse_voice_command("送信ボタンをクリック"), ("button", "送信ボタンをクリック"))
        self.assertEqual(parse_voice_command("キャリブレーション"), ("button", "キャリブレーション"))


class TestButtonLabelMatching(unittest.TestCase):
    def test_extract_button_query(self):
        self.assertEqual(extract_button_query("保存を押して"), ("保存", True))
        self.assertEqual(extract_button_query("設定を押して、"), ("設定", True))
        self.assertEqual(extract_button_query("保存ボタンを押してください。"), ("保存", True))
        self.assertEqual(extract_button_query("送信ボタンをクリック"), ("送信", True))
        self.assertEqual(extract_button_query("Click Settings."), ("settings", True))
        self.assertEqual(extract_button_query("送信。"), ("送信", False))

    def test_match_button_label_and_gaze_tiebreak(self):
        buttons = [
            ("保存", (10, 10, 80, 40)),
            ("名前を付けて保存", (10, 60, 140, 90)),
            ("送信", (100, 10, 170, 40)),
        ]
        hit = match_button_label("保存を押して", buttons)
        self.assertIsNotNone(hit)
        self.assertEqual(hit[1], "保存")
        self.assertEqual(hit[2], (10, 10, 80, 40))

        # Ties prefer the first button (nearest to gaze).
        dup = [("開く", (1, 1, 20, 20)), ("開く", (200, 200, 240, 240))]
        hit_dup = match_button_label("開く", dup)
        self.assertIsNotNone(hit_dup)
        self.assertEqual(hit_dup[0], 0)

    def test_short_query_requires_explicit_when_guarded(self):
        buttons = [("x", (0, 0, 20, 20))]
        self.assertIsNone(match_button_label("x", buttons, require_explicit_for_short=True))
        self.assertIsNotNone(match_button_label("xを押して", buttons, require_explicit_for_short=True))


class TestWavHelpers(unittest.TestCase):
    def test_default_asr_model_is_haas_ja(self):
        self.assertEqual(DEFAULT_ASR_MODEL, "haas-ja-v1.5:q4_k")

    def test_listener_prefers_irodori_listen_when_available(self):
        import os, tempfile
        from voice_bridge import SpeechCommandListener
        with tempfile.TemporaryDirectory() as tmp:
            fake_say = os.path.join(tmp, "irodori-cpu-say.exe")
            fake_sp = os.path.join(tmp, "speech.exe")
            fake_mdl = os.path.join(tmp, "Haas-629M-ja-v1.5-Q4_K.gguf")
            for p in (fake_say, fake_sp, fake_mdl):
                with open(p, "wb") as f:
                    f.write(b"x")
            listener = SpeechCommandListener(
                on_transcript=lambda _t: None,
                speech_exe=fake_sp,
                say_exe=fake_say,
                asr_model_path=fake_mdl,
            )
            self.assertTrue(listener.uses_irodori_listen)
            self.assertEqual(listener.backend, "irodori-cpu-say listen")

    def test_pcm16_to_wav_and_rms(self):
        samples = [16384, -16384] * 2400  # 0.1s at 48kHz
        pcm = struct.pack(f"<{len(samples)}h", *samples)
        wav_bytes = pcm16_to_wav_bytes(pcm, sample_rate=48000)
        rms, dur, sr = wav_rms(wav_bytes)
        self.assertEqual(sr, 48000)
        self.assertAlmostEqual(dur, 0.1, places=3)
        self.assertAlmostEqual(rms, 0.5, places=2)


if __name__ == "__main__":
    unittest.main()
