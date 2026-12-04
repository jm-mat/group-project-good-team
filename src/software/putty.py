import argparse
import sys
import serial


def main():
    parser = argparse.ArgumentParser(
        description="Simple serial monitor"
    )
    parser.add_argument(
        "--port",
        default="COM6",
        help="Serial port, for example COM6"
    )
    parser.add_argument(
        "--baud",
        type=int,
        default=115200,
        help="Baud rate"
    )

    args = parser.parse_args()

    try:
        with serial.Serial(
            port=args.port,
            baudrate=args.baud,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=0.5,
            xonxoff=False,
            rtscts=False,
            dsrdtr=False
        ) as ser:

            print(f"Listening on {args.port} at {args.baud} baud...")
            print("Press Ctrl+C to stop.")

            while True:
                data = ser.read(ser.in_waiting or 1)

                if data:
                    text = data.decode(
                        "utf-8",
                        errors="replace"
                    )
                    sys.stdout.write(text)
                    sys.stdout.flush()

    except serial.SerialException as error:
        print(f"Serial error: {error}")
        print("Make sure PuTTY and other serial programs are closed.")
        sys.exit(1)

    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()