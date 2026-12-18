
import argparse
import re
from pathlib import Path


# Match tqdm progress lines from training and validation
PROGRESS_PATTERN = re.compile(
    r"^\s*(?:Train|Validation)\s+\|\s+Epoch\s+\d+/\d+:\s+\d+%\s*\|"
)


def clean_log(input_path: Path, output_path: Path) -> None:
    if not input_path.is_file():
        raise FileNotFoundError(f"Log file not found: {input_path}")

    removed = 0
    kept = 0

    with input_path.open("r", encoding="utf-8", errors="replace") as source:
        with output_path.open("w", encoding="utf-8") as destination:
            for line in source:
                # Remove tqdm progress lines
                if PROGRESS_PATTERN.match(line):
                    removed += 1
                    continue

                # Remove empty or whitespace-only lines
                if not line.strip():
                    removed += 1
                    continue

                destination.write(line)
                kept += 1

    print(f"Original log: {input_path}")
    print(f"Cleaned log:  {output_path}")
    print(f"Lines removed: {removed}")
    print(f"Lines kept:    {kept}")


def main():
    parser = argparse.ArgumentParser(
        description="Remove tqdm training and validation progress lines from logs."
    )

    parser.add_argument(
        "log",
        type=Path,
        help="Path to the log file to clean."
    )

    args = parser.parse_args()

    output_path = args.log.with_name(
        f"{args.log.stem}_cleaned{args.log.suffix}"
    )

    clean_log(args.log, output_path)


if __name__ == "__main__":
    main()
