"""Board-free tests for llama2_host.py. Run: python3 -m unittest test_llama2_host"""

from pathlib import Path
import unittest

from llama2_host import (
    FIXED_INSTRUCT_PROMPT,
    FRAME,
    MAX_PROMPT_BYTES,
    Detokenizer,
    FrameReader,
    HFTokenizer,
    LineEditor,
    Session,
    format_prompt,
    load_tokenizer,
)

SUPRA_TOK_PATH = Path.home() / "Downloads/supra50m-c/model/Supra-50M-Instruct/tokenizer.json"
SMOLLM2_TOK_PATH = Path(__file__).resolve().parent.parent / "assets/llama2/hf/SmolLM2-135M-Instruct/tokenizer.json"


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


class CustomBosTokenizer(StubTokenizer):
    """Stub tokenizer with bos=0, eos=2 (matching Supra-50M-Instruct)."""

    def bos_id(self):
        return 0

    def encode(self, text, add_bos, add_eos):
        ids = [self.PIECES.index("▁" + word) for word in text.split() if "▁" + word in self.PIECES]
        return ([0] + ids) if add_bos else ids


class GenericLlamaHostTest(unittest.TestCase):
    def test_six_field_ready_with_custom_bos_eos(self):
        sent, out = [], []
        session = Session(sent.append, out.append, tokenizer=CustomBosTokenizer(),
                          sleep=lambda _: None)
        session.read_board(FRAME + f"READY t {len(StubTokenizer.PIECES)} 8 1000 0 2\n".encode())
        self.assertEqual(session.bos_id, 0)
        self.assertEqual(session.eos_id, 2)
        self.assertEqual(sent, [FRAME + b"G 5 0 4 5 6 7\n"])

    def test_six_field_ready_rejects_mismatched_sp_bos(self):
        sent, out = [], []
        session = Session(sent.append, out.append, tokenizer=StubTokenizer(),
                          sleep=lambda _: None)
        session.read_board(FRAME + f"READY t {len(StubTokenizer.PIECES)} 8 1000 0 2\n".encode())
        self.assertIn("could not start", "".join(out))
        self.assertEqual(sent, [FRAME + b"X\n"])

    def test_format_prompt_templates(self):
        self.assertEqual(format_prompt("Hi", "none"), "Hi")
        alpaca = format_prompt("Hi", "alpaca")
        self.assertIn("### Instruction:\nHi\n\n### Response:\n", alpaca)
        chatml = format_prompt("Hi", "chatml")
        self.assertTrue(chatml.startswith("<|im_start|>system\n"))
        self.assertIn("<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n", chatml)
        with self.assertRaises(ValueError):
            format_prompt("Hi", "unknown")

    def test_hf_tokenizer_supra_and_alpaca_session(self):
        if not SUPRA_TOK_PATH.exists():
            self.skipTest(f"missing {SUPRA_TOK_PATH}")
        tok = load_tokenizer(SUPRA_TOK_PATH, 32000, board_bos=0, board_eos=2)
        self.assertIsInstance(tok, HFTokenizer)
        self.assertEqual((tok.vocab_size(), tok.bos_id(), tok.eos_id()), (32000, 0, 2))
        sent, out = [], []
        session = Session(sent.append, out.append, tokenizer=tok,
                          sleep=lambda _: None, chat_template="alpaca")
        session.read_board(FRAME + b"READY t 32000 1024 100000000 0 2\n")
        self.assertEqual(len(sent), 1)
        g_tokens = list(map(int, sent[0].decode().strip().split()[3:]))
        self.assertEqual(g_tokens[0], 0)
        reply_ids = tok.encode("AI is awesome.", add_bos=False, add_eos=False)
        for tid in reply_ids:
            session.read_board(FRAME + f"T {tid}\n".encode())
        session.read_board(FRAME + f"DONE {len(reply_ids)} 100 200\n".encode())
        screen = "".join(out)
        self.assertIn(f"Prompt: {FIXED_INSTRUCT_PROMPT}\r\n\r\nAI is awesome.", screen)
        self.assertNotIn("### Instruction:", screen)

    def test_hf_tokenizer_smollm2_and_chatml_session(self):
        if not SMOLLM2_TOK_PATH.exists():
            self.skipTest(f"missing {SMOLLM2_TOK_PATH}")
        tok = load_tokenizer(SMOLLM2_TOK_PATH, 49152, board_bos=1, board_eos=2)
        self.assertIsInstance(tok, HFTokenizer)
        self.assertEqual((tok.vocab_size(), tok.bos_id(), tok.eos_id()), (49152, 1, 2))
        sent, out = [], []
        session = Session(sent.append, out.append, tokenizer=tok,
                          sleep=lambda _: None, chat_template="chatml")
        session.read_board(FRAME + b"READY t 49152 1024 100000000 1 2\n")
        self.assertEqual(len(sent), 1)
        g_tokens = list(map(int, sent[0].decode().strip().split()[3:]))
        # <|im_start|> is token 1 (bos_id): must NOT be double-prepended!
        self.assertEqual(g_tokens[0], 1)
        self.assertNotEqual(g_tokens[1], 1)
        reply_ids = tok.encode("Hello! 😀", add_bos=False, add_eos=False)
        for tid in reply_ids:
            session.read_board(FRAME + f"T {tid}\n".encode())
        session.read_board(FRAME + f"DONE {len(reply_ids)} 100 200\n".encode())
        screen = "".join(out)
        self.assertIn(f"Prompt: {FIXED_INSTRUCT_PROMPT}\r\n\r\nHello! 😀", screen)
        self.assertNotIn("<|im_start|>", screen)
        self.assertNotIn("<|im_end|>", screen)

    def test_hf_detokenizer_multibyte_utf8(self):
        path = SMOLLM2_TOK_PATH if SMOLLM2_TOK_PATH.exists() else SUPRA_TOK_PATH
        if not path.exists():
            self.skipTest("no HF tokenizer available")
        tok = HFTokenizer(path)
        expected = "Hello, world! Café 😀"
        ids = tok.encode(expected, add_bos=False, add_eos=False)
        detok = Detokenizer(tok, 1)
        out = "".join(detok.push(tid) for tid in ids) + detok.finish()
        self.assertEqual(out, expected)


if __name__ == "__main__":
    unittest.main()
