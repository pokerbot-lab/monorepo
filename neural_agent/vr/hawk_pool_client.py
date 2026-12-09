"""Tiny client for the shared hawk-daemon socket."""
import json
import socket


def call(socket_path, payload):
    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        conn.connect(socket_path)
        stream = conn.makefile("rwb", buffering=0)
        stream.write((json.dumps(payload) + "\n").encode())
        line = stream.readline()
        if not line:
            raise RuntimeError("hawk daemon closed the connection")
        return json.loads(line)
    finally:
        conn.close()
