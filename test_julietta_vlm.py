"""Unit tests for julietta_vlm.py (RecursiveCompactVLM + keyboard/mouse executor + voice hooks)."""
import os
import tempfile
import unittest
import numpy as np

from julietta_vlm import (
    CROP_SIZE,
    JULIETTA_AVAILABLE,
    N_PATCHES,
    PATCH_DIM,
    TEXT_LEN,
    DesktopInputExecutor,
    RecursiveVLMRuntime,
    encode_screen_patches,
    encode_text_tokens,
)
from voice_bridge import parse_voice_command


class TestFeatureEncodersAndExecutor(unittest.TestCase):
    def test_encode_screen_patches_and_text(self):
        img = np.full((64, 64, 3), 200, dtype=np.uint8)
        patches = encode_screen_patches(img)
        self.assertEqual(patches.shape, (N_PATCHES, PATCH_DIM))
        self.assertTrue(-1.0 <= float(patches.min()) <= float(patches.max()) <= 1.0)

        toks = encode_text_tokens("保存")
        self.assertEqual(toks.shape, (TEXT_LEN,))
        self.assertGreater(int(toks[0]), 0)

    def test_dry_run_mouse_and_keyboard_executor(self):
        ex = DesktopInputExecutor(dry_run=True)
        self.assertTrue(ex.execute("click", x=120, y=240))
        self.assertTrue(ex.execute("right_click", x=100, y=200))
        self.assertTrue(ex.execute("double_click", x=50, y=60))
        self.assertTrue(ex.execute("scroll_down"))
        self.assertTrue(ex.execute("hotkey", key_name="copy"))
        self.assertTrue(ex.execute("type_text", text="こんにちは"))
        actions = [h["action"] for h in ex.history]
        self.assertIn("click", actions)
        self.assertIn("right_click", actions)
        self.assertIn("double_click", actions)
        self.assertIn("scroll", actions)
        self.assertIn("hotkey", actions)
        self.assertIn("type_text", actions)

    def test_voice_mouse_keyboard_and_vlm_commands(self):
        self.assertEqual(parse_voice_command("右クリック。"), ("mouse", "right_click"))
        self.assertEqual(parse_voice_command("ダブルクリック"), ("mouse", "double_click"))
        self.assertEqual(parse_voice_command("下にスクロール"), ("mouse", "scroll_down"))
        self.assertEqual(parse_voice_command("コピー。"), ("key_action", "copy"))
        self.assertEqual(parse_voice_command("貼り付け"), ("key_action", "paste"))
        self.assertEqual(parse_voice_command("こんにちはと入力。"), ("type_text", "こんにちは"))
        self.assertEqual(parse_voice_command("おまかせ。")[0], "vlm_run")


@unittest.skipUnless(JULIETTA_AVAILABLE, "julietta package not installed")
class TestJuliettaRecursiveVLM(unittest.TestCase):
    def test_recursive_online_training_and_checkpoint_roundtrip(self):
        with tempfile.TemporaryDirectory(prefix="tk_vlm_test_") as tmp:
            ckpt = os.path.join(tmp, "vlm.npz")
            rt = RecursiveVLMRuntime(ckpt_path=ckpt, d_model=64, n_head=4, n_recursions=3, lr=2e-3, dry_run_input=True)
            self.assertTrue(rt.available)

            img_click = np.zeros((CROP_SIZE, CROP_SIZE, 3), dtype=np.uint8)
            img_click[8:20, 8:20] = (240, 200, 40)
            img_copy = np.zeros((CROP_SIZE, CROP_SIZE, 3), dtype=np.uint8)
            img_copy[26:42, 26:42] = (50, 180, 255)

            rt.observe(img_click, "保存", "click", xy_norm=(0.25, 0.25), key_name="none", auto_train_steps=0)
            rt.observe(img_copy, "コピー", "hotkey", xy_norm=(0.5, 0.5), key_name="copy", auto_train_steps=0)

            loss0 = rt.train_steps(n_steps=1, batch_size=2)
            loss1 = rt.train_steps(n_steps=35, batch_size=2)
            self.assertLess(loss1, loss0 * 0.5)

            pred_c = rt.predict(img_click, "保存")
            pred_k = rt.predict(img_copy, "コピー")
            self.assertEqual(pred_c["action"], "click")
            self.assertEqual(pred_k["action"], "hotkey")
            self.assertEqual(pred_k["key"], "copy")

            # Save & reload checkpoint into a fresh runtime and confirm predictions persist.
            rt.save()
            self.assertTrue(os.path.isfile(ckpt))
            rt2 = RecursiveVLMRuntime(ckpt_path=ckpt, d_model=64, n_head=4, n_recursions=3, dry_run_input=True)
            pred_c2 = rt2.predict(img_click, "保存")
            pred_k2 = rt2.predict(img_copy, "コピー")
            self.assertEqual(pred_c2["action"], "click")
            self.assertEqual(pred_k2["action"], "hotkey")
            self.assertEqual(pred_k2["key"], "copy")


if __name__ == "__main__":
    unittest.main()
