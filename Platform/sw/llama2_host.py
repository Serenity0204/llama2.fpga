"""Host terminal and SentencePiece handling for the Llama2 UART protocol.

The board shares one UART between the menu console and Llama2. Protocol lines are
prefixed with FRAME (see Platform/sw/llama2/console.cc):
  board -> host: READY <mode> <vocab> <context> <clock_hz> | T <token> (sent after generation) |
                 P <name> <value> (backend, forward count and per-op cycles) |
                 DONE <count> <ttft_cycles> <decode_cycles> | ERR <reason>
  host -> board: G <count> <token>... | X
"""

import codecs
from dataclasses import dataclass, field
import os
from pathlib import Path
import select
import sys
import termios
import time
import tty


FRAME = b"@LLM1 "
MAX_FRAME_BYTES = 160  # longest legal board frame is far shorter; longer lines are plain text
TOKENIZER = Path(__file__).resolve().parent.parent / "assets" / "llama2" / "tok512.model"
FIXED_PROMPT = "Once upon a time"
MAX_PROMPT_BYTES = 255
TYPEWRITER_DELAY_S = 0.01  # per character when printing a finished generation
BACKSPACE = (8, 127)
ENTER = (10, 13)


def utf8_stream():
    return codecs.getincrementaldecoder("utf-8")(errors="replace")


def printable(text):
    """Drop C0/C1 control characters except tab and newlines."""
    return "".join(c for c in text if c in "\t\n\r" or ord(c) >= 32 and not 127 <= ord(c) <= 159)


def load_tokenizer(path, vocab_size):
    """Load tok512.model and check it matches the vocabulary the board reported."""
    import sentencepiece  # optional dependency, only needed once Llama2 starts

    tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(path))
    check_tokenizer(tokenizer, vocab_size)
    return tokenizer


def check_tokenizer(tokenizer, vocab_size):
    if (tokenizer.vocab_size(), tokenizer.bos_id(), tokenizer.eos_id()) != (vocab_size, 1, 2):
        raise ValueError("tok512.model does not match the FPGA vocabulary")


class FrameReader:
    """Split board output into plain console bytes and FRAME payloads.

    A frame starts only at the beginning of a line and ends at LF. Bytes that stop
    matching FRAME, or a line longer than MAX_FRAME_BYTES, fall back to plain text.
    """

    def __init__(self):
        self.line_start = True
        self.frame = bytearray()

    def feed(self, data):
        """Return events in arrival order: ("text", bytes) or ("frame", str)."""
        events = []
        plain = bytearray()
        for byte in data:
            if self.frame:
                self.frame.append(byte)
                if ((len(self.frame) <= len(FRAME) and not FRAME.startswith(self.frame))
                        or len(self.frame) > MAX_FRAME_BYTES):
                    plain.extend(self.frame)
                    self.frame.clear()
                    self.line_start = byte == 10
                elif byte == 10:
                    if plain:
                        events.append(("text", bytes(plain)))
                        plain.clear()
                    payload = self.frame[len(FRAME):-1].rstrip(b"\r")
                    self.frame.clear()
                    self.line_start = True
                    events.append(("frame", payload.decode("ascii", errors="replace")))
            elif self.line_start and byte == FRAME[0]:
                self.frame.append(byte)
            else:
                plain.append(byte)
                self.line_start = byte == 10
        if plain:
            events.append(("text", bytes(plain)))
        return events


class LineEditor:
    """Prompt line buffer with incremental UTF-8 input and a byte-size limit."""

    def __init__(self, max_bytes=MAX_PROMPT_BYTES):
        self.max_bytes = max_bytes
        self.reset()

    def reset(self):
        self.text = ""
        self.size = 0
        self.overflow = False
        self.decoder = utf8_stream()

    def key(self, byte):
        """Apply one non-Enter keystroke; return the text to echo."""
        if self.overflow:
            return ""
        if byte in BACKSPACE:
            if self.decoder.getstate()[0]:  # inside a partial UTF-8 sequence
                self.decoder.reset()
            elif self.text:
                self.size -= len(self.text[-1].encode("utf-8"))
                self.text = self.text[:-1]
                return "\b \b"
            return ""
        if byte >= 32 or byte == 9:
            char = self.decoder.decode(bytes([byte]))
            size = len(char.encode("utf-8"))
            if self.size + size > self.max_bytes:
                self.overflow = True
                return ""
            self.text += char
            self.size += size
            return char
        return ""

    def submit(self):
        """Finish the line and clear the buffer; return None if it was too long."""
        line = self.text + self.decoder.decode(b"", final=True)
        too_long = self.overflow or len(line.encode("utf-8")) > self.max_bytes
        self.reset()
        return None if too_long else line


class Detokenizer:
    """Turn generated token IDs into text, matching llama2.c's decode()."""

    def __init__(self, tokenizer, previous):
        self.tokenizer = tokenizer
        self.previous = previous
        self.decoder = utf8_stream()

    def push(self, token):
        piece = self.tokenizer.id_to_piece(token)
        if self.tokenizer.is_byte(token):
            data = bytes([int(piece[3:5], 16)])  # "<0xAB>"
        else:
            if token == self.tokenizer.unk_id():
                text = self.tokenizer.decode([token])
            else:
                text = piece.replace("▁", " ")
                if self.previous == self.tokenizer.bos_id() and text.startswith(" "):
                    text = text[1:]
            data = text.encode("utf-8")
        self.previous = token
        return self.decoder.decode(data)

    def finish(self):
        return self.decoder.decode(b"", final=True)


@dataclass
class Generation:
    decoder: Detokenizer
    prompt: str
    text: str = ""
    count: int = 0
    profile: dict = field(default_factory=dict)


NESTED_OPS = ("matmul", "gemm", "gemv")  # timed inside projection/FFN/classifier ops
NPU_COUNTER_KEYS = ("npu_busy", "npu_rd_beats", "npu_rd_stalls", "npu_wr_beats")


def ascii_table(rows, header=None):
    """First column left-aligned, the rest right-aligned."""
    cells = ([header] if header else []) + rows
    widths = [max(len(row[i]) for row in cells) for i in range(len(cells[0]))]

    def line(row):
        return "| " + " | ".join(cell.ljust(width) if i == 0 else cell.rjust(width)
                                 for i, (cell, width) in enumerate(zip(row, widths))) + " |"

    border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
    lines = [border] + ([line(header), border] if header else []) + [line(row) for row in rows]
    return "\n".join(lines + [border])


def _format_phase_table(title, backend, tokens, ops):
    total = sum(cycles for name, cycles in ops if name not in NESTED_OPS)

    def row(label, cycles):
        share = f"{100 * cycles / total:.1f}%" if total else "N/A"
        per_token = str(cycles // tokens) if tokens else "N/A"
        return (label, str(cycles), share, per_token)

    rows = [row(f"  {name}*" if name in NESTED_OPS else name, cycles) for name, cycles in ops]
    rows.append(row("total", total))
    table = ascii_table(rows, header=(f"{title} (backend={backend}, tok={tokens})", "Cycles", "Share", "Cycles/token"))
    return table


def _format_npu_counters(profile):
    if "npu_busy" not in profile:
        return None
    return (f"NPU counters: busy={profile['npu_busy']}, "
            f"rd_beats={profile.get('npu_rd_beats', '0')}, "
            f"rd_stalls={profile.get('npu_rd_stalls', '0')}, "
            f"wr_beats={profile.get('npu_wr_beats', '0')}")


def format_profile(profile):
    """Per-op cycle table(s) from the board's P frames.

    When split prefill.*/decode.* keys are present, renders separate Prefill
    (GEMM) and Decode (GEMV) tables. Falls back to the legacy single table for
    flat profiles.
    """
    backend = profile.get("backend", "?")
    prefill_ops = [(k[len("prefill."):], int(v)) for k, v in profile.items()
                   if k.startswith("prefill.") and k not in NPU_COUNTER_KEYS]
    decode_ops = [(k[len("decode."):], int(v)) for k, v in profile.items()
                  if k.startswith("decode.") and k not in NPU_COUNTER_KEYS]
    npu_line = _format_npu_counters(profile)

    if prefill_ops or decode_ops:
        sections = []
        if prefill_ops:
            prefill_tokens = int(profile.get("prefill_tokens", 0))
            sections.append(_format_phase_table("Prefill Profile (GEMM)", backend, prefill_tokens, prefill_ops))
        if decode_ops:
            decode_tokens = int(profile.get("decode_tokens", 0))
            sections.append(_format_phase_table("Decode Profile (GEMV)", backend, decode_tokens, decode_ops))
        has_nested = any(name in NESTED_OPS for name, _ in (prefill_ops + decode_ops))
        if has_nested:
            sections.append("* gemm/gemv runs inside projection, FFN, and classifier ops")
        if npu_line:
            sections.append(npu_line)
        return "\n".join(sections)

    forwards = int(profile.get("forwards", 0))
    ignored = ("backend", "forwards", *NPU_COUNTER_KEYS)
    ops = [(name, int(value)) for name, value in profile.items() if name not in ignored]
    total = sum(cycles for name, cycles in ops if name not in NESTED_OPS)

    def row(label, cycles):
        share = f"{100 * cycles / total:.1f}%" if total else "N/A"
        per_forward = str(cycles // forwards) if forwards else "N/A"
        return (label, str(cycles), share, per_forward)

    rows = [row(f"  {name}*" if name in NESTED_OPS else name, cycles) for name, cycles in ops]
    rows.append(row("total", total))
    table = ascii_table(rows, header=(f"Op (backend={backend})", "Cycles", "Share", "Cycles/forward"))
    extras = []
    if any(n in NESTED_OPS for n, _ in ops):
        extras.append("* matmul runs inside qkv, out_proj, ffn and classifier")
    if npu_line:
        extras.append(npu_line)
    return "\n".join([table] + extras)


def format_stats(count, ttft_cycles, decode_cycles, clock_hz):
    """Board-side timing as an ASCII table: TTFT covers prefill + first token, decode the rest."""
    ttft_s = ttft_cycles / clock_hz
    decode_s = decode_cycles / clock_hz
    total_s = ttft_s + decode_s
    decode_rate = f"{(count - 1) / decode_s:.2f} tok/s" if count > 1 and decode_s else "N/A"
    overall_rate = f"{count / total_s:.2f} tok/s" if count and total_s else "N/A"
    rows = [
        ("Tokens generated", str(count)),
        ("TTFT (prefill)", f"{ttft_s:.3f} s"),
        ("Decode speed", decode_rate),
        ("Overall speed", overall_rate),
        ("Total time", f"{total_s:.3f} s"),
        ("TTFT cycles", str(ttft_cycles)),
        ("Decode cycles", str(decode_cycles)),
        ("Clock", f"{clock_hz / 1e6:g} MHz"),
    ]
    return ascii_table(rows)


class Session:
    """Protocol state machine between the keyboard, the screen and the board.

    mode is None while the board menu owns the UART, "t" for the fixed prompt and
    "i" for interactive prompts. generation is set while a request is in flight.
    """

    def __init__(self, send, write, tokenizer_path=TOKENIZER, tokenizer=None,
                 sleep=time.sleep, typewriter_delay=TYPEWRITER_DELAY_S,
                 show_profile=False):
        self.send = send
        self.write = write
        self.sleep = sleep
        self.typewriter_delay = typewriter_delay
        self.show_profile = show_profile
        self.tokenizer_path = tokenizer_path
        self.tokenizer = tokenizer
        self.frames = FrameReader()
        self.serial_decoder = utf8_stream()
        self.editor = LineEditor()
        self.mode = None
        self.generation = None
        self.skip_lf = False  # swallow the LF of a CR LF that submitted a prompt

    def text(self, value):
        self.write(value.replace("\r\n", "\n").replace("\n", "\r\n"))

    # Board -> host

    def read_board(self, data):
        for kind, value in self.frames.feed(data):
            if kind == "text":
                self.write(self.serial_decoder.decode(value))
            else:
                self.handle_frame(value)

    def handle_frame(self, payload):
        command, _, body = payload.partition(" ")
        if command == "READY":
            self.ready(body)
        elif command == "ERR" and self.mode:
            self.generation = None
            self.text(f"\nLlama2 error: {body}\n")
            self.next_prompt()
        elif command == "T" and self.generation:
            token = int(body)
            if not 0 <= token < self.tokenizer.vocab_size():
                raise ValueError("FPGA sent an invalid token ID")
            self.generation.count += 1
            self.generation.text += self.generation.decoder.push(token)
        elif command == "P" and self.generation:
            name, _, value = body.partition(" ")
            self.generation.profile[name] = value
        elif command == "DONE" and self.generation:
            self.finish(*map(int, body.split()))

    def ready(self, body):
        try:
            mode, vocab, context, clock_hz = body.split()
            vocab, context, clock_hz = map(int, (vocab, context, clock_hz))
            if mode not in ("t", "i") or min(vocab, context, clock_hz) <= 0:
                raise ValueError("invalid FPGA model metadata")
            if self.tokenizer is None:
                self.tokenizer = load_tokenizer(self.tokenizer_path, vocab)
            else:
                check_tokenizer(self.tokenizer, vocab)
        except ImportError:
            self.text("Llama2 requires SentencePiece. Install it with python3 -m pip install sentencepiece.\n")
            self.exit_mode()
            return
        except (OSError, RuntimeError, ValueError) as exc:
            self.text(f"Llama2 could not start: {exc}\n")
            self.exit_mode()
            return
        self.mode = mode
        self.context = context
        self.clock_hz = clock_hz
        self.editor.reset()
        if mode == "t":
            self.text(f"Prompt: {FIXED_PROMPT}\n")
            self.submit(FIXED_PROMPT)
        else:
            self.text("Enter a story prompt or /exit to return to the menu.\nprompt> ")

    def typewrite(self, text):
        for char in printable(text):
            self.text(char)
            self.sleep(self.typewriter_delay)

    def finish(self, count, ttft_cycles, decode_cycles):
        generation = self.generation
        if count != generation.count or min(ttft_cycles, decode_cycles) < 0:
            raise ValueError("FPGA sent invalid generation statistics")
        self.text("\n")
        self.typewrite(generation.prompt + generation.text + generation.decoder.finish())
        self.text("\n\n" + format_stats(count, ttft_cycles, decode_cycles, self.clock_hz) + "\n")
        if self.show_profile and generation.profile:
            self.text(format_profile(generation.profile) + "\n")
        self.generation = None
        if self.mode == "i":
            self.text("prompt> ")
        else:
            self.mode = None  # the board returns to the menu after a fixed prompt

    # Host -> board

    def submit(self, prompt):
        ids = self.tokenizer.encode(prompt, add_bos=True, add_eos=False)
        if len(ids) > self.context:
            self.text("Prompt exceeds model context.\n")
            self.next_prompt()
            return
        self.generation = Generation(Detokenizer(self.tokenizer, ids[-1]), prompt)
        self.text("Generating...\n")
        payload = " ".join(map(str, ids))
        self.send(FRAME + f"G {len(ids)} {payload}\n".encode("ascii"))

    def next_prompt(self):
        """After an error: prompt again in interactive mode, otherwise leave Llama2."""
        if self.mode == "i":
            self.text("prompt> ")
        else:
            self.exit_mode()

    def exit_mode(self):
        self.send(FRAME + b"X\n")
        self.mode = None
        self.generation = None

    # Keyboard -> host

    def read_keyboard(self, data):
        """Handle keyboard bytes; return True if the user pressed Ctrl-C."""
        data, interrupt, _ = data.partition(b"\x03")
        mode = self.mode
        for i, byte in enumerate(data):
            if self.skip_lf:
                self.skip_lf = False
                if byte == 10:
                    continue
            if mode is None:
                self.send(data[i:])  # the board menu owns the keyboard
                break
            if self.mode != "i" or self.generation:
                break  # no prompt is being edited; drop typed-ahead keys
            self.edit(byte)
        if interrupt and self.mode and (self.mode == "i" or not self.generation):
            # In interactive mode the board reads X after the current generation and
            # returns to the menu. A fixed prompt returns to the menu on its own.
            self.exit_mode()
        return bool(interrupt)

    def edit(self, byte):
        if byte not in ENTER:
            self.write(self.editor.key(byte))
            return
        self.skip_lf = byte == 13
        self.text("\n")
        prompt = self.editor.submit()
        if prompt is None:
            self.text(f"Prompt exceeds {MAX_PROMPT_BYTES} bytes.\nprompt> ")
        elif prompt == "/exit":
            self.exit_mode()
        elif prompt.strip():
            self.submit(prompt)
        else:
            self.text("prompt> ")


def run_terminal(serial_port, tokenizer_path=TOKENIZER, show_profile=False):
    def write(text):
        if text:
            sys.stdout.write(text)
            sys.stdout.flush()

    session = Session(serial_port.write, write, tokenizer_path=tokenizer_path,
                      show_profile=show_profile)
    fd = sys.stdin.fileno()
    original = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        while True:
            ready, _, _ = select.select([fd, serial_port], [], [])
            if serial_port in ready:
                session.read_board(serial_port.read(serial_port.in_waiting or 1))
            if fd in ready:
                packet = os.read(fd, 4096)
                if not packet or session.read_keyboard(packet):
                    return
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, original)
