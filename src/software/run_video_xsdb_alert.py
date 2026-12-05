"""Sequential low-light enhancement -> Zybo XSDB inference -> mobile alert.

Each frame follows this order:
    original -> laptop enhancement -> FPGA preprocessing -> XSDB inference
    -> prediction/streak -> mobile alert -> side-by-side display

The XSDB process and FPGA programming are started once. Use --no-program when
the bitstream is already programmed, especially when an ILA is armed.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import cv2
import numpy as np
import torch

from train_low_light import LowLightEnhancer


BRIDGE = 0x40000000
CONTROL = BRIDGE + 0x000
STATUS = BRIDGE + 0x004
PREDICTION = BRIDGE + 0x008
SCORE0 = BRIDGE + 0x00C
SCORE1 = BRIDGE + 0x010
SCORE2 = BRIDGE + 0x014
IMAGE_BASE = BRIDGE + 0x100

FRAME_SIZE = 32
IMAGE_BYTES = FRAME_SIZE * FRAME_SIZE
IMAGE_WORDS = IMAGE_BYTES // 4
POLL_DELAY_MS = 5
MAX_POLLS = 400
ALERT_THRESHOLD = 5

# Demo-only semantic remapping based on the observed FPGA behavior.
# These are RAW FPGA score-index IDs, not the original training-folder IDs.
# Change this table if the representative video test shows a different
# consistent permutation.
DEMO_LABELS = {
    0: "SAFE",
    1: "UNSAFE",
    2: "IRRELEVANT",
}

SOFTWARE_DIR = Path(__file__).resolve().parent
VIDEO_PATH = (
    Path(__file__).resolve().parents[2]
    / "tests"
    / "input_files"
    / "input_video.mp4"
)
LOW_LIGHT_MODEL_PATH = Path(
    os.environ.get(
        "LOW_LIGHT_MODEL_PATH",
        str(SOFTWARE_DIR / "models" / "low_light" /
            "best_low_light_enhancer.pt"),
    )
)
APP_SERVER_URL = os.environ.get(
    "FALL_ALERT_SERVER_URL", "http://10.112.33.89:50222"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, default=VIDEO_PATH)
    parser.add_argument("--server-url", default=APP_SERVER_URL)
    parser.add_argument(
        "--unsafe-class",
        type=int,
        default=1,
        help="Raw FPGA ID treated as UNSAFE for this demonstration.",
    )
    parser.add_argument("--unsafe-streak", type=int, default=ALERT_THRESHOLD)
    parser.add_argument("--frame-step", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--target-fps", type=float, default=7.0)
    parser.add_argument("--no-low-light", action="store_true")
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument(
        "--bitstream", type=Path,
        default=Path(os.environ.get(
            "ZYBO_BITSTREAM",
            r"C:\Users\jmmat\zybo_inference\zybo_inference.runs\impl_1\zynq_fall_cnn_wrapper.bit",
        )),
    )
    parser.add_argument(
        "--ps7-init", type=Path,
        default=Path(os.environ.get(
            "ZYBO_PS7_INIT",
            r"C:\Users\jmmat\Documents\fall_alert_zybo\zybo_workspace\fall_cnn_platform\export\fall_cnn_platform\hw\ps7_init.tcl",
        )),
    )
    parser.add_argument(
        "--xsdb",
        default=os.environ.get(
            "XSDB", r"C:\Xilinx\Vitis\2024.1\bin\xsdb.bat"
        ),
    )
    parser.add_argument(
        "--no-program", action="store_true",
        help="Do not reset or reprogram the already programmed FPGA.",
    )
    return parser.parse_args()


def load_low_light_model():
    if not LOW_LIGHT_MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Low-light checkpoint was not found: {LOW_LIGHT_MODEL_PATH}"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(
        LOW_LIGHT_MODEL_PATH, map_location=device, weights_only=False
    )
    if checkpoint.get("model_name") != "LowLightEnhancer":
        raise ValueError(
            "The checkpoint is not a LowLightEnhancer checkpoint. "
            f"Found: {checkpoint.get('model_name')!r}"
        )

    channels = int(checkpoint.get("channels", 40))
    blocks = int(checkpoint.get("blocks", 8))
    image_size = int(checkpoint.get("image_size", 64))
    model = LowLightEnhancer(channels=channels, blocks=blocks)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    print(f"Loaded low-light model: {LOW_LIGHT_MODEL_PATH}")
    print(f"Enhancer device: {device}")
    return model, image_size, device


def enhance_frame(frame: np.ndarray, model, image_size: int, device):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(
        gray, (image_size, image_size), interpolation=cv2.INTER_LINEAR
    )
    tensor = torch.from_numpy(small.copy()).float().div(255.0)
    tensor = tensor.unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        enhanced = model(tensor)[0, 0].clamp(0.0, 1.0)
    enhanced = enhanced.mul(255.0).round().byte().cpu().numpy()
    enhanced = cv2.resize(
        enhanced, (frame.shape[1], frame.shape[0]),
        interpolation=cv2.INTER_LINEAR,
    )
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)


def preprocess_frame(frame: np.ndarray) -> bytes:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(
        gray, (FRAME_SIZE, FRAME_SIZE), interpolation=cv2.INTER_LINEAR
    )
    payload = np.ascontiguousarray(small, dtype=np.uint8).tobytes()
    if len(payload) != IMAGE_BYTES:
        raise ValueError(f"Expected {IMAGE_BYTES} bytes, found {len(payload)}")
    return payload


def build_xsdb_tcl(bitstream: Path, ps7_init: Path,
                   no_program: bool) -> str:
    lines = [
        "connect",
        'targets -set -filter {name =~ "ARM Cortex-A9 MPCore #0"}',
    ]
    if not no_program:
        lines.extend([
            "rst -system", "after 2000",
            f"fpga -f {{{bitstream.as_posix()}}}",
            f"source {{{ps7_init.as_posix()}}}",
            "ps7_init", "ps7_post_config",
        ])

    lines.extend([
        "catch {stop}", "after 100", "configparams force-mem-access 1",
        'puts "XSDB_READY"', "flush stdout",
        "while {[gets stdin command] >= 0} {",
        "    if {$command eq \"EXIT\"} { break }",
        "    set fields [split $command \"\\t\"]",
        "    set frame_index [lindex $fields 0]",
        "    set frame_path [lindex $fields 1]",
        "    set captured_at [lindex $fields 2]",
        "    set write_start [clock milliseconds]",
        f"    mwr -force -size w -bin -file $frame_path 0x{IMAGE_BASE:08X} {IMAGE_WORDS}",
        "    set write_end [clock milliseconds]",
        "    set infer_start [clock milliseconds]",
        f"    mwr -force 0x{CONTROL:08X} 1",
        "    set done 0", "    set polls 0",
        f"    while {{$polls < {MAX_POLLS}}} {{",
        f"        set status [mrd -force -value 0x{STATUS:08X}]",
        "        if {($status & 1) != 0} {",
        "            set done 1", "            break", "        }",
        f"        after {POLL_DELAY_MS}", "        incr polls", "    }",
        "    set done_time [clock milliseconds]",
        f"    set prediction [mrd -force -value 0x{PREDICTION:08X}]",
        f"    set score0 [mrd -force -value 0x{SCORE0:08X}]",
        f"    set score1 [mrd -force -value 0x{SCORE1:08X}]",
        f"    set score2 [mrd -force -value 0x{SCORE2:08X}]",
        "    puts \"FRAME_RESULT $frame_index $captured_at $done $prediction $score0 $score1 $score2 $write_start $write_end $infer_start $done_time\"",
        "    flush stdout", "}", "disconnect", "exit",
    ])
    return "\n".join(lines) + "\n"


def parse_int(value: str) -> int:
    try:
        return int(value, 0)
    except ValueError:
        return int(value, 16)


def signed32(value: int) -> int:
    value &= 0xFFFFFFFF
    return value - 0x100000000 if value & 0x80000000 else value


def notify_mobile_app(server_url: str, unsafe_count: int) -> dict:
    packet = {
        "type": "BED_ALERT", "class_id": 2,
        "label": "UNSAFE", "unsafe_count": unsafe_count,
    }
    request = Request(
        server_url.rstrip("/") + "/simulate-fall",
        data=(json.dumps(packet) + "\n").encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urlopen(request, timeout=3) as response:
        result = json.loads(response.read().decode("utf-8"))
    if result.get("success") is not True:
        raise RuntimeError(f"Alert rejected by server: {result}")
    return result


def add_label(frame: np.ndarray, text: str, color) -> np.ndarray:
    output = frame.copy()
    cv2.rectangle(output, (0, 0), (output.shape[1], 42), (0, 0, 0), -1)
    cv2.putText(
        output, text, (12, 29), cv2.FONT_HERSHEY_SIMPLEX,
        0.75, color, 2, cv2.LINE_AA,
    )
    return output


def add_overlay(frame: np.ndarray, text: str, color) -> np.ndarray:
    output = frame.copy()
    cv2.rectangle(
        output, (0, output.shape[0] - 55),
        (output.shape[1], output.shape[0]), (0, 0, 0), -1
    )
    cv2.putText(
        output, text, (12, output.shape[0] - 20),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA,
    )
    return output


def wait_for_xsdb_ready(process) -> None:
    assert process.stdout is not None
    startup_output = []
    while True:
        line = process.stdout.readline()
        if not line:
            return_code = process.poll()
            details = "".join(startup_output).strip()
            raise RuntimeError(
                "XSDB exited before XSDB_READY "
                f"(return code: {return_code}).\n{details}"
            )
        startup_output.append(line)
        print(line, end="")
        if "XSDB_READY" in line:
            return


def read_frame_result(process) -> dict:
    assert process.stdout is not None
    pattern = re.compile(
        r"FRAME_RESULT\s+(\d+)\s+([0-9.]+)\s+(\d+)\s+(\S+)\s+"
        r"(\S+)\s+(\S+)\s+(\S+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)"
    )
    while True:
        line = process.stdout.readline()
        if not line:
            raise RuntimeError("XSDB exited before a frame result.")
        print(line, end="")
        match = pattern.search(line)
        if match:
            v = match.groups()
            return {
                "frame": int(v[0]),
                "captured_at_ms": float(v[1]),
                "done": int(v[2]),
                "prediction": parse_int(v[3]) & 3,
                "scores": [
                    signed32(parse_int(v[4])),
                    signed32(parse_int(v[5])),
                    signed32(parse_int(v[6])),
                ],
                "write_ms": int(v[8]) - int(v[7]),
                "fpga_inference_ms": int(v[10]) - int(v[9]),
                "done_at_ms": int(v[10]),
            }


def main() -> None:
    args = parse_args()
    if not args.video.is_file():
        raise FileNotFoundError(f"Video not found: {args.video}")
    if args.frame_step < 1 or args.target_fps <= 0:
        raise ValueError("frame-step must be >= 1 and target-fps must be > 0")
    if args.unsafe_streak < 1:
        raise ValueError("unsafe-streak must be >= 1")
    if not args.no_program:
        for path in (args.bitstream, args.ps7_init):
            if not path.exists():
                raise FileNotFoundError(f"Missing: {path}")

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {args.video}")

    enhancer = None
    enhancer_size = None
    enhancer_device = None
    if not args.no_low_light:
        enhancer, enhancer_size, enhancer_device = load_low_light_model()

    temp_dir = tempfile.TemporaryDirectory(prefix="zybo_live_frame_")
    frame_path = Path(temp_dir.name) / "current_frame.bin"
    tcl_file = None
    process = None
    report = []
    unsafe_count = 0
    alert_latched = False
    frame_index = 0
    source_index = 0
    frame_delay = max(1, int(1000 / args.target_fps))

    try:
        tcl_text = build_xsdb_tcl(
            args.bitstream.resolve(), args.ps7_init.resolve(), args.no_program
        )
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".tcl", delete=False, encoding="utf-8"
        ) as file:
            file.write(tcl_text)
            tcl_file = Path(file.name)

        process = subprocess.Popen(
            [args.xsdb, str(tcl_file)], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        wait_for_xsdb_ready(process)

        while True:
            loop_start = time.perf_counter()
            ok, original = cap.read()
            if not ok or original is None:
                break
            if source_index % args.frame_step != 0:
                source_index += 1
                continue

            captured_at_ms = time.time_ns() / 1_000_000
            enhance_start = time.perf_counter()
            enhanced = (
                enhance_frame(original, enhancer, enhancer_size, enhancer_device)
                if enhancer is not None else original.copy()
            )
            enhance_ms = (time.perf_counter() - enhance_start) * 1000

            preprocess_start = time.perf_counter()
            frame_path.write_bytes(preprocess_frame(enhanced))
            preprocess_ms = (time.perf_counter() - preprocess_start) * 1000

            command = (
                f"{frame_index}\t{frame_path.as_posix()}\t"
                f"{captured_at_ms}\n"
            )
            assert process.stdin is not None
            process.stdin.write(command)
            process.stdin.flush()
            result = read_frame_result(process)

            raw_prediction = result["prediction"]
            prediction_label = DEMO_LABELS.get(
                raw_prediction,
                "UNKNOWN",
            )
            done = result["done"] == 1
            is_unsafe = (
                done and raw_prediction == args.unsafe_class
            )

            if is_unsafe:
                unsafe_count += 1
            else:
                unsafe_count = 0
                alert_latched = False

            alert_result = None
            alert_sent = False
            if (
                is_unsafe
                and unsafe_count >= args.unsafe_streak
                and not alert_latched
            ):
                try:
                    post_start = time.perf_counter()
                    alert_result = notify_mobile_app(
                        args.server_url, unsafe_count
                    )
                    post_ms = (time.perf_counter() - post_start) * 1000
                    alert_latched = True
                    alert_sent = True
                    print(
                        f"ALERT_SENT frame={frame_index} "
                        f"post={post_ms:.1f}ms response={alert_result}"
                    )
                except (HTTPError, URLError, TimeoutError, OSError, ValueError) as error:
                    post_ms = None
                    print(f"ALERT_FAILED frame={frame_index}: {error}")
            else:
                post_ms = None

            result.update({
                "source_frame": source_index,
                "raw_prediction": raw_prediction,
                "semantic_prediction": prediction_label,
                "unsafe_streak": unsafe_count,
                "enhance_ms": round(enhance_ms, 3),
                "preprocess_ms": round(preprocess_ms, 3),
                "video_to_fpga_done_ms": round(
                    result["done_at_ms"] - captured_at_ms, 3
                ),
                "alert_post_ms": post_ms,
                "alert": alert_result,
            })
            report.append(result)

            if not args.no_display:
                if is_unsafe:
                    color, label = (0, 0, 255), "UNSAFE"
                elif prediction_label == "SAFE":
                    color, label = (0, 220, 0), "SAFE"
                elif prediction_label == "IRRELEVANT":
                    color, label = (0, 220, 220), "IRRELEVANT"
                else:
                    color, label = (255, 255, 255), prediction_label
                left = add_label(original, "Original", (255, 255, 255))
                right = add_label(enhanced, "Enhanced + FPGA", color)
                overlay = (
                    f"{label} (raw ID {raw_prediction}) | "
                    f"streak {unsafe_count}/{args.unsafe_streak} "
                    f"| FPGA {result['fpga_inference_ms']} ms"
                )
                if alert_sent:
                    overlay += " | ALERT SENT"
                right = add_overlay(right, overlay, color)
                cv2.imshow(
                    "Original vs Enhanced - FPGA Inference",
                    np.hstack((left, right)),
                )
                if cv2.waitKey(max(1, frame_delay)) & 0xFF == ord("q"):
                    break

            print(
                f"LATENCY frame={frame_index} "
                f"enhance={enhance_ms:.1f}ms "
                f"preprocess={preprocess_ms:.1f}ms "
                f"write={result['write_ms']}ms "
                f"fpga={result['fpga_inference_ms']}ms "
                f"raw={raw_prediction} label={prediction_label} "
                f"streak={unsafe_count}/{args.unsafe_streak}"
            )

            frame_index += 1
            source_index += 1
            if args.limit > 0 and frame_index >= args.limit:
                break
            remaining = (1.0 / args.target_fps) - (
                time.perf_counter() - loop_start
            )
            if remaining > 0:
                time.sleep(remaining)

        if process is not None and process.stdin is not None:
            process.stdin.write("EXIT\n")
            process.stdin.flush()
            process.stdin.close()
        if process is not None:
            return_code = process.wait(timeout=10)
            if return_code != 0:
                raise RuntimeError(f"XSDB exited with code {return_code}")

        report_path = Path.cwd() / "video_xsdb_alert_report.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved latency report: {report_path}")
        print(f"Frames processed: {len(report)}")
    finally:
        cap.release()
        if not args.no_display:
            cv2.destroyAllWindows()
        if process is not None and process.poll() is None:
            process.kill()
        if tcl_file is not None:
            tcl_file.unlink(missing_ok=True)
        temp_dir.cleanup()


if __name__ == "__main__":
    main()
