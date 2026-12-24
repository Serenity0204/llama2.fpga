"""Board-free tests for llama2_host.py. Run: python3 -m unittest test_llama2_host"""

import unittest

from llama2_host import FRAME, MAX_PROMPT_BYTES, FrameReader, LineEditor, Session


class StubTokenizer:
    """Tiny SentencePiece stand-in: 0=<unk>, 1=<s>, 2=</s>, 3=<0x41>, then words."""

    PIECES = ["<unk>", "<s>", "</s>", "<0x41>", "▁Once", "▁upon", "▁a", "▁time", "!"]

    def vocab_size(self):
        return len(self.PIECES)

    def bos_id(self):
        return 1

    def eos_id(self):
        return 2

    def unk_id(self):
        return 0

    def id_to_piece(self, token):
        return self.PIECES[token]

    def is_byte(self, token):
        return self.PIECES[token].startswith("<0x")

    def decode(self, tokens):
        return " ⁇ "

    def encode(self, text, add_bos, add_eos):
        return [1] + [self.PIECES.index("▁" + word) for word in text.split()]


def ready(mode, vocab=len(StubTokenizer.PIECES), context=8):
    return FRAME + f"READY {mode} {vocab} {context} 1000\n".encode()


class Harness:
    def __init__(self, show_profile=False):
        self.sent = []
        self.out = []
        self.sleeps = 0
        self.session = Session(self.sent.append, self.out.append, tokenizer=StubTokenizer(),
                               sleep=self.sleep, show_profile=show_profile)

    def sleep(self, seconds):
        self.sleeps += 1

    @property
    def screen(self):
        return "".join(self.out)


class FrameReaderTest(unittest.TestCase):
    def test_splits_text_and_frames_across_packets(self):
        reader = FrameReader()
        events = reader.feed(b"menu> @LL") + reader.feed(b"M not a frame\n@LL") + reader.feed(b"M1 T 5\r\nok")
        self.assertEqual(events, [
            ("text", b"menu> @LL"),  # not at line start: plain text, one event per packet
            ("text", b"M not a frame\n"),
            ("frame", "T 5"),
            ("text", b"ok"),
        ])

    def test_prefix_mismatch_falls_back_to_text(self):
        self.assertEqual(FrameReader().feed(b"@X\n"), [("text", b"@X\n")])

    def test_overlong_frame_is_text(self):
        data = FRAME + b"A" * 200 + b"\n"
        events = FrameReader().feed(data)
        self.assertEqual(b"".join(v for k, v in events if k == "text"), data)


class LineEditorTest(unittest.TestCase):
    def test_utf8_and_backspace(self):
        editor = LineEditor()
        echo = "".join(editor.key(b) for b in "a你".encode())
        self.assertEqual(echo, "a你")
        self.assertEqual(editor.key(127), "\b \b")
        self.assertEqual(editor.submit(), "a")

    def test_overflow_rejects_line(self):
        editor = LineEditor(max_bytes=3)
        for b in b"abcd":
            editor.key(b)
        self.assertIsNone(editor.submit())
        self.assertEqual(editor.submit(), "")  # buffer was reset


class SessionTest(unittest.TestCase):
    def test_fixed_prompt_flow(self):
        h = Harness()
        h.session.read_board(ready("t"))
        self.assertEqual(h.sent, [FRAME + b"G 5 1 4 5 6 7\n"])
        h.session.read_board(FRAME + b"T 8\n" + FRAME + b"T 3\n")
        self.assertNotIn("!A", h.screen)  # nothing printed before DONE
        h.session.read_board(FRAME + b"DONE 2 500 2000\n")
        self.assertIn("Once upon a time!A", h.screen)  # prompt + continuation
        self.assertEqual(h.sleeps, len("Once upon a time!A"))  # one per printed character
        self.assertIn("| Tokens generated |          2 |", h.screen)
        self.assertIn("| TTFT (prefill)   |    0.500 s |", h.screen)
        self.assertIn("| Decode speed     | 0.50 tok/s |", h.screen)
        self.assertIn("| Overall speed    | 0.80 tok/s |", h.screen)
        self.assertIsNone(h.session.mode)

    def test_profile_hidden_by_default(self):
        h = Harness()
        h.session.read_board(ready("t"))
        h.session.read_board(
            FRAME + b"T 8\n" +
            FRAME + b"P backend npu\n" +
            FRAME + b"P prefill_tokens 5\n" +
            FRAME + b"P prefill.qkv_proj 500\n" +
            FRAME + b"P decode_tokens 2\n" +
            FRAME + b"P decode.qkv_proj 200\n" +
            FRAME + b"P npu_busy 1234\n" +
            FRAME + b"P npu_rd_beats 56\n" +
            FRAME + b"P npu_rd_stalls 7\n" +
            FRAME + b"P npu_wr_beats 89\n" +
            FRAME + b"DONE 1 500 200\n"
        )
        self.assertIn("Once upon a time!", h.screen)
        self.assertIn("| Tokens generated |", h.screen)
        self.assertNotIn("Prefill Profile", h.screen)
        self.assertNotIn("Decode Profile", h.screen)
        self.assertNotIn("NPU counters:", h.screen)
        self.assertNotIn("npu_busy", h.screen)

    def test_profile_table(self):
        h = Harness(show_profile=True)
        h.session.read_board(ready("t"))
        h.session.read_board(FRAME + b"T 8\n" + FRAME + b"P backend npu\n" + FRAME + b"P forwards 4\n" +
                             FRAME + b"P qkv 300\n" + FRAME + b"P ffn 100\n" + FRAME + b"P matmul 200\n" +
                             FRAME + b"P npu_busy 1234\n" + FRAME + b"P npu_rd_beats 56\n" +
                             FRAME + b"P npu_rd_stalls 7\n" + FRAME + b"P npu_wr_beats 89\n" +
                             FRAME + b"DONE 1 500 0\n")
        self.assertIn("| Op (backend=npu) | Cycles |  Share | Cycles/forward |", h.screen)
        self.assertIn("| qkv              |    300 |  75.0% |             75 |", h.screen)
        self.assertIn("|   matmul*        |    200 |  50.0% |             50 |", h.screen)
        self.assertIn("| total            |    400 | 100.0% |            100 |", h.screen)
        self.assertNotIn("| npu_busy", h.screen)
        self.assertIn("NPU counters: busy=1234, rd_beats=56, rd_stalls=7, wr_beats=89", h.screen)

    def test_split_prefill_decode_profile_tables(self):
        h = Harness(show_profile=True)
        h.session.read_board(ready("t"))
        h.session.read_board(
            FRAME + b"T 8\n" +
            FRAME + b"P backend cpu\n" +
            FRAME + b"P prefill_tokens 5\n" +
            FRAME + b"P prefill.qkv_proj 500\n" +
            FRAME + b"P prefill.gemm 400\n" +
            FRAME + b"P prefill.ffn_down 250\n" +
            FRAME + b"P decode_tokens 2\n" +
            FRAME + b"P decode.qkv_proj 200\n" +
            FRAME + b"P decode.gemv 150\n" +
            FRAME + b"P decode.ffn_down 100\n" +
            FRAME + b"P npu_busy 42\n" +
            FRAME + b"P npu_rd_beats 10\n" +
            FRAME + b"P npu_rd_stalls 1\n" +
            FRAME + b"P npu_wr_beats 20\n" +
            FRAME + b"DONE 1 500 200\n"
        )
        self.assertIn("Prefill Profile (GEMM) (backend=cpu, tok=5)", h.screen)
        self.assertIn("Decode Profile (GEMV) (backend=cpu, tok=2)", h.screen)
        self.assertIn("| qkv_proj", h.screen)
        self.assertIn("|   gemm*", h.screen)
        self.assertIn("|   gemv*", h.screen)
        self.assertIn("gemm/gemv runs inside projection, FFN, and classifier ops", h.screen)
        self.assertNotIn("| npu_busy", h.screen)
        self.assertIn("NPU counters: busy=42, rd_beats=10, rd_stalls=1, wr_beats=20", h.screen)

    def test_interactive_prompt_exit_and_crlf(self):
        h = Harness()
        h.session.read_board(ready("i"))
        h.session.read_keyboard(b"a time\r")
        self.assertEqual(h.sent, [FRAME + b"G 3 1 6 7\n"])
        h.session.read_board(FRAME + b"DONE 0 0 0\n")
        h.session.read_keyboard(b"\n/exit\r")  # LF of the earlier CR LF is swallowed
        self.assertEqual(h.sent[-1], FRAME + b"X\n")
        h.session.read_keyboard(b"\nt")  # LF after /exit is swallowed, rest goes to the menu
        self.assertEqual(h.sent[-1], b"t")

    def test_too_long_prompt(self):
        h = Harness()
        h.session.read_board(ready("i"))
        h.session.read_keyboard(b"x" * (MAX_PROMPT_BYTES + 1) + b"\n")
        self.assertIn(f"Prompt exceeds {MAX_PROMPT_BYTES} bytes.", h.screen)
        self.assertEqual(h.sent, [])

    def test_error_reprompts_in_interactive_and_exits_in_fixed(self):
        h = Harness()
        h.session.read_board(ready("i") + FRAME + b"ERR boom\n")
        self.assertTrue(h.screen.endswith("Llama2 error: boom\r\nprompt> "))
        h = Harness()
        h.session.read_board(ready("t") + FRAME + b"ERR boom\n")
        self.assertEqual(h.sent[-1], FRAME + b"X\n")

    def test_ctrl_c_during_interactive_generation_sends_exit(self):
        h = Harness()
        h.session.read_board(ready("i"))
        h.session.read_keyboard(b"Once\n")
        self.assertTrue(h.session.read_keyboard(b"\x03"))
        self.assertEqual(h.sent[-1], FRAME + b"X\n")

    def test_vocab_mismatch_refuses_to_start(self):
        h = Harness()
        h.session.read_board(ready("i", vocab=512))
        self.assertIn("could not start", h.screen)
        self.assertEqual(h.sent, [FRAME + b"X\n"])

    def test_invalid_token_raises(self):
        h = Harness()
        h.session.read_board(ready("t"))
        with self.assertRaises(ValueError):
            h.session.read_board(FRAME + b"T 99\n")


if __name__ == "__main__":
    unittest.main()
