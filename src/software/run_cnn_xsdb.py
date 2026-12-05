"""Run the complete HLS test-vector batch through the Zybo AXI bridge.

The bitstream and PS initialization happen once. Each image is transferred with
one bulk XSDB binary write, then the bridge is started and polled until done.
The first image is read back and checked across all 256 AXI words by default.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile


BRIDGE = 0x40000000
CONTROL = BRIDGE + 0x000
STATUS = BRIDGE + 0x004
PREDICTION = BRIDGE + 0x008
SCORE0 = BRIDGE + 0x00C
SCORE1 = BRIDGE + 0x010
SCORE2 = BRIDGE + 0x014
IMAGE_BASE = BRIDGE + 0x100

IMAGE_BYTES = 1024
IMAGE_WORDS = 256
POLL_DELAY_MS = 5
MAX_POLLS = 400


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bitstream",
        type=Path,
        default=Path(os.environ.get(
            "ZYBO_BITSTREAM",
            r"C:\Users\jmmat\zybo_inference\zybo_inference.runs\impl_1\zynq_fall_cnn_wrapper.bit",
        )),
    )
    parser.add_argument(
        "--ps7-init",
        type=Path,
        default=Path(os.environ.get(
            "ZYBO_PS7_INIT",
            r"C:\Users\jmmat\Documents\fall_alert_zybo\zybo_workspace\fall_cnn_platform\export\fall_cnn_platform\hw\ps7_init.tcl",
        )),
    )
    parser.add_argument(
        "--batch-dir",
        type=Path,
        default=None,
        help="Directory containing manifest.csv and image_*.bin.",
    )
    parser.add_argument(
        "--xsdb",
        default=os.environ.get(
            "XSDB", r"C:\Xilinx\Vitis\2024.1\bin\xsdb.bat"
        ),
    )
    parser.add_argument("--limit", type=int, default=0)

    parser.add_argument(
    "--no-program",
    action="store_true",
    help="Do not reset or reprogram the FPGA; use the already programmed bitstream.",
    )
    parser.add_argument(
        "--verify-all",
        action="store_true",
        help="Read back all 256 words for every image; slower.",
    )
    parser.add_argument(
        "--quiet-xsdb",
        action="store_true",
        help="Suppress the full XSDB transcript.",
    )
    return parser.parse_args()


def find_batch(script_dir: Path, requested: Path | None) -> Path:
    if requested is not None:
        return requested
    candidates = [
        script_dir.parent / "hls" / "fall_cnn_hls" / "test_vectors" / "batch",
        script_dir / "test_vectors" / "batch",
    ]
    return next(
        (path for path in candidates if (path / "manifest.csv").exists()),
        candidates[0],
    )


def load_rows(batch_dir: Path) -> list[dict[str, str]]:
    with (batch_dir / "manifest.csv").open(
        "r", newline="", encoding="utf-8"
    ) as file:
        return list(csv.DictReader(file))


def build_tcl(
    bitstream: Path,
    ps7_init: Path,
    rows: list[dict[str, str]],
    batch_dir: Path,
    verify_all: bool,
    no_program: bool,
) -> str:
    lines = [
        "connect",
        'targets -set -filter {name =~ "ARM Cortex-A9 MPCore #0"}',
    ]

    if not no_program:
        lines.extend([
            "rst -system",
            "after 2000",
            f"fpga -f {{{bitstream.as_posix()}}}",
            f"source {{{ps7_init.as_posix()}}}",
            "ps7_init",
            "ps7_post_config",
        ])

    lines.extend([
        "configparams force-mem-access 1",
        'puts "XSDB_READY"',
    ])

    for image_number, row in enumerate(rows):
        image_path = (batch_dir / row["file"]).resolve()
        image = image_path.read_bytes()

        if len(image) != IMAGE_BYTES:
            raise ValueError(
                f"{image_path}: expected 1024 bytes, found {len(image)}"
            )

        lines.append(f'puts "IMAGE_BEGIN {row["file"]}"')

        lines.append(
            f"mwr -force -size w -bin -file {{{image_path.as_posix()}}} "
            f"0x{IMAGE_BASE:08X} {IMAGE_WORDS}"
        )

        if image_number == 0 or verify_all:
            lines.append('puts "READBACK_BEGIN"')

            for word in range(IMAGE_WORDS):
                address = IMAGE_BASE + word * 4

                lines.extend([
                    f"set rb_{word} [mrd -force -value 0x{address:08X}]",
                    f'puts "READBACK_WORD {word} $rb_{word}"',
                ])

            lines.append('puts "READBACK_END"')

        lines.extend([
            f"mwr -force 0x{CONTROL:08X} 1",
            "set done 0",
            "set polls 0",
            f"while {{$polls < {MAX_POLLS}}} {{",
            f"    set status [mrd -force -value 0x{STATUS:08X}]",
            "    if {($status & 1) != 0} { set done 1; break }",
            f"    after {POLL_DELAY_MS}",
            "    incr polls",
            "}",
            f"set prediction [mrd -force -value 0x{PREDICTION:08X}]",
            f"set score0 [mrd -force -value 0x{SCORE0:08X}]",
            f"set score1 [mrd -force -value 0x{SCORE1:08X}]",
            f"set score2 [mrd -force -value 0x{SCORE2:08X}]",
            f'puts "RESULT {row["file"]} $done $prediction $score0 $score1 $score2"',
            f'puts "IMAGE_END {row["file"]}"',
        ])

    return "\n".join(lines + ["disconnect", "exit"]) + "\n"


def parse_number(token: str) -> int:
    try:
        return int(token, 0)
    except ValueError:
        return int(token, 16)


def signed32(value: int) -> int:
    value &= 0xFFFFFFFF
    return value - 0x100000000 if value & 0x80000000 else value


def check_first_readback(output: str, image: bytes) -> None:
    block = re.search(
        r"READBACK_BEGIN\s*(.*?)\s*READBACK_END", output, re.S
    )
    if not block:
        print("READBACK: NOT PERFORMED")
        return

    actual = []
    for line in block.group(1).splitlines():
        match = re.search(
            r"READBACK_WORD\s+(\d+)\s+([0-9A-Fa-fxX]+)", line
        )
        if match:
            actual.append(parse_number(match.group(2)))

    expected = [
        struct.unpack_from("<I", image, index * 4)[0]
        for index in range(IMAGE_WORDS)
    ]
    mismatches = [
        (index, want, got)
        for index, (want, got) in enumerate(zip(expected, actual))
        if want != got
    ]

    print("===== IMAGE READBACK CHECK =====")
    print(f"Expected words: {len(expected)}")
    print(f"Actual words:   {len(actual)}")
    print(f"Mismatches: {len(mismatches)}")
    for index, want, got in mismatches[:10]:
        print(
            f"Word {index}: expected 0x{want:08X}, "
            f"actual 0x{got:08X}"
        )
    print(
        "READBACK:",
        "PASS" if len(actual) == IMAGE_WORDS and not mismatches else "FAIL",
    )


def main() -> None:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    batch_dir = find_batch(script_dir, args.batch_dir)

    for required in (args.bitstream, args.ps7_init, batch_dir / "manifest.csv"):
        if not required.exists():
            raise FileNotFoundError(f"Missing: {required}")

    rows = load_rows(batch_dir)
    if args.limit > 0:
        rows = rows[:args.limit]
    if not rows:
        raise RuntimeError("No images selected.")

    tcl_text = build_tcl(
    args.bitstream.resolve(),
    args.ps7_init.resolve(),
    rows,
    batch_dir,
    args.verify_all,
    args.no_program,
    )

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".tcl", delete=False, encoding="utf-8"
    ) as file:
        file.write(tcl_text)
        tcl_path = Path(file.name)

    try:
        result = subprocess.run(
            [args.xsdb, str(tcl_path)],
            text=True,
            capture_output=True,
            check=False,
        )
    finally:
        tcl_path.unlink(missing_ok=True)

    output = result.stdout + "\n" + result.stderr
    if not args.quiet_xsdb:
        print(output)

    errors = (
        "Memory write error",
        "AP transaction",
        "Cannot access FPGA",
        "Failed to download",
    )
    if result.returncode != 0 or any(error in output for error in errors):
        print(output)
        raise RuntimeError("XSDB failed.")

    check_first_readback(output, (batch_dir / rows[0]["file"]).read_bytes())

    pattern = re.compile(
        r"RESULT\s+(\S+)\s+(\d+)\s+(\d+)\s+"
        r"(-?\d+)\s+(-?\d+)\s+(-?\d+)"
    )
    results = pattern.findall(output)
    by_file = {row["file"]: row for row in rows}

    completed = fpga_correct = python_correct = agreement = 0

    print("===== INFERENCE RESULTS =====")
    for filename, done, prediction, score0, score1, score2 in results:
        row = by_file.get(filename)
        if row is None:
            continue

        fpga = int(prediction) & 3
        python = int(row["python_class"])
        true = int(row["true_class"])
        is_done = int(done) == 1

        completed += int(is_done)
        fpga_correct += int(is_done and fpga == true)
        python_correct += int(python == true)
        agreement += int(is_done and fpga == python)

        print(
            f"{filename}: done={done}, FPGA={fpga}, Python={python}, "
            f"true={true}, scores=({signed32(int(score0))}, "
            f"{signed32(int(score1))}, {signed32(int(score2))})"
        )

    total = len(rows)
    print("===== SUMMARY =====")
    print(f"Images selected: {total}")
    print(f"Results received: {len(results)}")
    print(f"Completed: {completed}/{total} ({100 * completed / total:.2f}%)")
    print(f"Python accuracy: {100 * python_correct / total:.2f}%")
    if completed:
        print(f"FPGA accuracy: {100 * fpga_correct / completed:.2f}%")
        print(f"FPGA/Python agreement: {100 * agreement / completed:.2f}%")


if __name__ == "__main__":
    main()
