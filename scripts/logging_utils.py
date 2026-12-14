"""Small stdout/stderr tee helper for reproducible command-line scripts."""
from pathlib import Path
import sys


class _Tee:
    def __init__(self, terminal, log):
        self.terminal = terminal
        self.log = log

    def write(self, value):
        self.terminal.write(value)
        self.log.write(value)
        return len(value)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def isatty(self):
        return self.terminal.isatty()


def install_log(name: str) -> Path:
    directory = Path("logs")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    log = path.open("a", encoding="utf-8", buffering=1)
    sys.stdout = _Tee(sys.stdout, log)
    sys.stderr = _Tee(sys.stderr, log)
    print(f"LOG: appending stdout/stderr to {path}", flush=True)
    return path
