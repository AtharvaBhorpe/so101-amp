"""Serves one episode to the agent's kernel over a local socket (multiprocessing.connection):
requests are (name, args, kwargs); replies are (True, value) or (False, (error kind, message))."""

import threading
import traceback
from multiprocessing.connection import Listener

from .episode import EpisodeOver, HarnessError
from .rh import ADDRESS, AUTHKEY


def serve(ep, address=ADDRESS, authkey=AUTHKEY, stop_event: threading.Event | None = None, verbose=True):
    lock = threading.Lock()
    listener = Listener(address, authkey=authkey)
    if verbose:
        print(f"episode served on {address[0]}:{address[1]}: {ep.instruction!r}", flush=True)

    def handle(conn):
        try:
            while True:
                try:
                    name, args, kwargs = conn.recv()
                except (EOFError, OSError):
                    return
                try:
                    if name == "view" and not lock.acquire(blocking=False):
                        val = ep.view(busy=True)  # a motion is running: draw from the last readings instead of waiting for it
                    else:
                        if name != "view":
                            lock.acquire()
                        try:
                            val = ep.call(name, *args, **kwargs)
                        finally:
                            lock.release()
                    conn.send((True, val))
                except EpisodeOver as e:
                    conn.send((False, ("EpisodeOver", str(e))))
                except HarnessError as e:
                    conn.send((False, ("HarnessError", str(e))))
                except TypeError as e:
                    conn.send((False, ("HarnessError", f"{name}: {e}")))
                except Exception as e:  # a bug on the harness side: say so plainly
                    conn.send((False, ("HarnessError", f"{name} failed inside the harness: {type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}")))
        finally:
            conn.close()

    def accept_loop():
        while stop_event is None or not stop_event.is_set():
            try:
                conn = listener.accept()
            except OSError:
                return
            threading.Thread(target=handle, args=(conn,), daemon=True).start()

    t = threading.Thread(target=accept_loop, daemon=True)
    t.start()
    return listener, t
