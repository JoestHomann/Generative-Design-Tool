"""The other side of processes.py: runs the engine or the checker in a process of its own.

    python -m gdt_app.worker run SETUP.json OUT_DIR
    python -m gdt_app.worker check CERTIFICATE.json MATERIALS.json

Writes one JSON object per line to stdout. A line "stop" on stdin ends the optimization early;
when stdin closes, the app is gone and the process ends itself.
"""

from __future__ import annotations

import base64
import json
import os
import sys
import threading
import time
import traceback
from typing import Any

import numpy as np

SECONDS_BETWEEN_DESIGNS = 0.25
MAX_PREVIEW = 640  # elements along the longer side


def send(event: str, **fields: Any) -> None:
    print(json.dumps({"event": event, **fields}), flush=True)


def _listen(stop: threading.Event) -> None:
    for line in sys.stdin:
        if line.strip() == "stop":
            stop.set()
    os._exit(3)


def run(setup_path: str, out_dir: str, stop: threading.Event) -> None:
    from gdt import SetupError, api, events, fabrication
    from gdt.setup import load

    last_design = 0.0

    def progress(iteration: int, compliance: float, volume: float, change: float) -> None:
        send("progress", iteration=iteration, compliance=compliance)
        if stop.is_set():
            raise KeyboardInterrupt

    def searched(count: int, cost: float) -> None:
        progress(count, cost, 0.0, 0.0)

    def listener(event: events.Event) -> None:
        nonlocal last_design
        if isinstance(event, events.Phase):
            send("phase", name=event.name)
        elif time.monotonic() - last_design >= SECONDS_BETWEEN_DESIGNS:
            step = -(-max(event.nx, event.ny) // MAX_PREVIEW)
            preview = event.density.reshape(event.ny, event.nx)[::step, ::step]
            grey = (np.clip(preview, 0, 1) * 255).astype(np.uint8)
            send("design", nx=event.nx, ny=event.ny, rows=grey.shape[0], columns=grey.shape[1],
                 data=base64.b64encode(grey.tobytes()).decode("ascii"))
            last_design = time.monotonic()

    try:
        setup = load(setup_path)
        if fabrication.is_fabrication(setup):
            fabrication.run(setup, out_dir, progress=searched, listener=listener)
        else:
            api.run(setup, out_dir, progress=progress, listener=listener)
    except SetupError as err:
        send("failed", message="The setup cannot be solved:\n" + "\n".join(err.issues))
    else:
        send("done")


def check(certificate: str, library: str) -> None:
    import gdt_check

    report = gdt_check.check(certificate, material_library=library)
    send("checked", passed=report.passed,
         checks=[{"name": c.name, "passed": c.passed, "detail": c.detail} for c in report.checks])


def main() -> int:
    task, *paths = sys.argv[1:]
    stop = threading.Event()
    threading.Thread(target=_listen, args=(stop,), daemon=True).start()
    try:
        if task == "run":
            run(paths[0], paths[1], stop)
        else:
            check(paths[0], paths[1])
    except MemoryError:
        send("failed", message="There is not enough memory for this mesh. Use larger elements.")
    except Exception as err:
        traceback.print_exc()
        send("failed", message=f"{type(err).__name__}: {err}")
    sys.stdout.flush()
    os._exit(0)  # the listening thread still blocks on stdin


if __name__ == "__main__":
    main()
