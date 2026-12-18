import os
import socket
import time

timings = {}
previous = None


def progress(stage):
    global previous
    now = time.monotonic()
    if previous:
        timings[previous[0]] = round(1000 * (now - previous[1]))
    previous = stage, now
    path = os.getenv("NOTIFY_SOCKET")
    if path:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
            sock.setblocking(False)
            try:
                sock.sendto(
                    ("STATUS=" + stage).encode(),
                    "\0" + path[1:] if path.startswith("@") else path,
                )
            except OSError:
                pass
