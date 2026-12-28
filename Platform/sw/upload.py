import argparse
import os
import sys
import serial
import time
import subprocess
import tempfile
import socket
import serial.tools.list_ports

from llama2_host import TOKENIZER, run_terminal

DDR_BASE = 0x60000000
MODEL_BASE = 0x64000000  # _model_region_start in runtime/linker.ld
MODEL_REGION_BYTES = 0x6FC00000 - MODEL_BASE
MODEL_HEADER_BYTES = 32
BOOT_DONE = b"D"

WORDS_PER_TXN = 256
BYTES_PER_WORD = 4
BYTES_PER_TXN = WORDS_PER_TXN * BYTES_PER_WORD
TXNS_PER_RUN = 16  # run_hw_axi several queued transactions per call
CHUNK_BYTES = 1 << 20  # one TCL script per MiB keeps memory flat for large models
JTAG_HZ = 30000000

SERVER_PORT = 3122
SERVER_TCL_PATH = "/tmp/vivado_jtag_server.tcl"
SERVER_LOG_PATH = "/tmp/vivado_jtag_server.log"

def start_vivado_server():
    try:
        with socket.create_connection(('localhost', SERVER_PORT), timeout=0.1):
            return
    except OSError:
        pass

    print(">> [INFO] Vivado background engine not found. Initializing...")

    tcl_code = f"""
    open_hw_manager
    connect_hw_server -url localhost:3121
    catch {{set_property PARAM.FREQUENCY {JTAG_HZ} [get_hw_targets *]}}
    open_hw_target

    set device [lindex [get_hw_devices] 0]
    current_hw_device $device
    refresh_hw_device $device

    set hw_axi_list [get_hw_axis]
    if {{[llength $hw_axi_list] == 0}} {{
        puts "ERROR: No JTAG-to-AXI Master found!"
        exit 1
    }}
    set ::hw_axi [lindex $hw_axi_list 0]
    reset_hw_axi $::hw_axi

    proc read_and_execute {{sock}} {{
        set len [gets $sock cmd]
        if {{$len < 0}} {{
            if {{[eof $sock]}} {{
                close $sock
                return
            }}
        }}
        if {{$cmd ne ""}} {{
            set ::client_sock $sock
            if {{[catch {{uplevel #0 $cmd}} err]}} {{
                puts $sock "ERROR: $err"
            }} else {{
                puts $sock "DONE"
            }}
            flush $sock
        }}
    }}

    proc handle_client {{sock addr port}} {{
        fconfigure $sock -buffering line -translation auto
        fileevent $sock readable [list read_and_execute $sock]
    }}

    socket -server handle_client {SERVER_PORT}
    puts "SERVER_READY"
    vwait forever
    """
    with open(SERVER_TCL_PATH, "w") as f:
        f.write(tcl_code)

    with open(SERVER_LOG_PATH, "w") as log_file:
        subprocess.Popen(
            ["vivado", "-mode", "tcl", "-source", SERVER_TCL_PATH, "-notrace", "-nolog", "-nojournal"],
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True 
        )

    start_time = time.time()
    while True:
        try:
            with socket.create_connection(('localhost', SERVER_PORT), timeout=0.5):
                print(">> [INFO] Vivado background engine is ready! Future uploads will be instant.")
                break
        except OSError:
            if time.time() - start_time > 45:
                print("\n>> [ERROR] Vivado server failed to start within 45s. Check board connection.")
                sys.exit(1)
            time.sleep(0.5)

def find_port():
    for p in serial.tools.list_ports.comports():
        if "USB" in p.device or "Digilent" in p.description:
            return p.device
    return None

def tcl_command(command):
    """Run one TCL command on the Vivado server and return its output lines."""
    with socket.create_connection(("localhost", SERVER_PORT)) as s:
        s.sendall(f"{command}\r\n".encode("utf-8"))
        lines = []
        for line in s.makefile("r"):
            line = line.strip()
            if line == "DONE":
                return lines
            if line.startswith("ERROR"):
                raise RuntimeError(line)
            lines.append(line)
    raise RuntimeError("Vivado server closed the connection")


def write_chunk_tcl(path, data, address):
    names = []
    with open(path, "w") as script:
        for offset in range(0, len(data), BYTES_PER_TXN):
            chunk = data[offset:offset + BYTES_PER_TXN]
            words = [f"{int.from_bytes(chunk[i:i + 4], 'little'):08X}"
                     for i in range(0, len(chunk), BYTES_PER_WORD)]
            name = f"txn_{len(names)}"
            script.write(f"create_hw_axi_txn -force {name} $::hw_axi -type WRITE "
                         f"-address {address + offset:08X} -len {len(words)} "
                         f"-data {{{'_'.join(reversed(words))}}}\n")
            names.append(name)
            if len(names) == TXNS_PER_RUN or offset + BYTES_PER_TXN >= len(data):
                txns = f"[get_hw_axi_txns {{{' '.join(names)}}}]"
                script.write(f"run_hw_axi -quiet {txns}\ndelete_hw_axi_txn {txns}\n")
                names = []


def upload_bytes(data, address, label):
    """Write `data` to DDR at `address` over JTAG-AXI, one MiB script at a time."""
    data += b"\0" * (-len(data) % BYTES_PER_WORD)
    fd, script = tempfile.mkstemp(suffix=".tcl")
    os.close(fd)
    start = time.time()
    try:
        for offset in range(0, len(data), CHUNK_BYTES):
            write_chunk_tcl(script, data[offset:offset + CHUNK_BYTES], address + offset)
            tcl_command(f"source {script}")
            done = min(offset + CHUNK_BYTES, len(data))
            elapsed = time.time() - start
            rate = done / max(elapsed, 1e-6)
            eta = (len(data) - done) / rate
            filled = 30 * done // len(data)
            sys.stdout.write(f"\r{label}: [{'█' * filled}{' ' * (30 - filled)}] "
                             f"{done * 100 // len(data)}% {done >> 10}/{len(data) >> 10} KiB "
                             f"{rate / 1024:.0f} KiB/s ETA {eta:.0f}s ")
            sys.stdout.flush()
        print()
        return True
    except (OSError, RuntimeError) as exc:
        print(f"\n>> [ERROR] Upload failed: {exc}")
        return False
    finally:
        os.unlink(script)


def read_bytes(address, count):
    words = count // 4
    lines = tcl_command(
        f"set t [create_hw_axi_txn -force rd $::hw_axi -type READ -address {address:08X} "
        f"-len {words}]; run_hw_axi -quiet $t; puts $::client_sock [get_property DATA $t]; "
        f"delete_hw_axi_txn $t")
    hex_words = [lines[-1][i:i + 8] for i in range(0, words * 8, 8)]
    return b"".join(int(w, 16).to_bytes(4, "little") for w in reversed(hex_words))


def do_upload(bin_path):
    with open(bin_path, "rb") as f:
        return upload_bytes(f.read(), DDR_BASE, "Firmware")


def upload_model(model_path, force):
    """Upload the model image unless DDR already holds the same one."""
    with open(model_path, "rb") as f:
        image = f.read()
    if len(image) > MODEL_REGION_BYTES or image[:4] != b"LMDL":
        print(f">> [ERROR] {model_path} is not a model image that fits the DDR model region")
        return False
    name = image[16:32].rstrip(b"\0").decode(errors="replace")
    if not force and read_bytes(MODEL_BASE, MODEL_HEADER_BYTES) == image[:MODEL_HEADER_BYTES]:
        print(f">> Model {name} already in DDR, skipping upload")
        return True
    print(f">> Uploading model {name} ({len(image) / 2**20:.1f} MiB) to 0x{MODEL_BASE:08X}")
    # Write the header last so an interrupted upload is never mistaken for a complete one.
    if not upload_bytes(image[MODEL_HEADER_BYTES:], MODEL_BASE + MODEL_HEADER_BYTES, "Model"):
        return False
    return upload_bytes(image[:MODEL_HEADER_BYTES], MODEL_BASE, "Header")


def main():
    parser = argparse.ArgumentParser(description="Upload firmware over JTAG and open a UART terminal")
    parser.add_argument("bin_path")
    parser.add_argument("--port", help="UART device (defaults to the detected USB serial port)")
    parser.add_argument("--tokenizer", default=TOKENIZER,
                        help="Tokenizer model (.model or .json) for Llama2 (default: %(default)s)")
    parser.add_argument("--chat-template", default="none", choices=["none", "alpaca", "chatml"],
                        help="Prompt chat template for Llama2 (default: %(default)s)")
    parser.add_argument("--model", help="LMDL model image to keep in the DDR model region")
    parser.add_argument("--force-model", action="store_true", help="upload the model even if DDR already holds it")
    parser.add_argument("--profile", action="store_true", default=False,
                        help="show per-op prefill/decode profiling tables after generation")
    args = parser.parse_args()
    port = args.port or find_port()

    if not port:
        print(">> [ERROR] No suitable USB serial port found.")
        sys.exit(1)

    start_vivado_server()

    with serial.Serial(port, 115200, timeout=0.1) as ser:
        print(f">> Listening on {port} ...")
        captured = ""

        # make run restarts the JTAG server, which normally resets the CPU into
        # the boot ROM; if it does not, the CPU Reset button does.
        start = time.time()
        hinted = False
        while True:
            if ser.in_waiting:
                text = ser.read(ser.in_waiting).decode("utf-8", "replace")
                print(text, end="", flush=True)
                captured += text
                if "SYNC" in captured:
                    break
            if not hinted and time.time() - start > 5:
                print(">> No bootloader yet: run make prog or press CPU Reset")
                hinted = True
            time.sleep(0.01)

        if args.model and not upload_model(args.model, args.force_model):
            sys.exit(1)
        if not do_upload(args.bin_path):
            sys.exit(1)

        ser.write(BOOT_DONE)
        ser.flush()
        print(">> Jump to 0x60000000")

        try:
            run_terminal(ser, args.tokenizer, show_profile=args.profile,
                         chat_template=args.chat_template)
        except KeyboardInterrupt:
            pass
        except ValueError as exc:
            sys.exit(f"Llama2 UART protocol error: {exc}")

if __name__ == "__main__":
    main()
