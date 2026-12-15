"""Cargo target runner for the Linux modular observer CI step."""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed


def main(binary, filters):
    listing = subprocess.check_output([binary, *filters, "--list"], text=True)
    names = [line.removesuffix(": test") for line in listing.splitlines() if line.endswith(": test")]
    if not names:
        sys.exit("No observer tests matched the CI filters")

    failed = False
    with ThreadPoolExecutor(max_workers=2) as workers:
        results = {
            workers.submit(
                subprocess.run,
                [binary, "--exact", name, "--include-ignored", "--test-threads=1"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            ): name
            for name in names
        }
        for task in as_completed(results):
            result = task.result()
            sys.stdout.buffer.write(result.stdout)
            sys.stdout.buffer.flush()
            if result.returncode:
                print(f"{results[task]} exited with status {result.returncode}", file=sys.stderr)
                failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2:]))
