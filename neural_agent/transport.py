from ipaddress import ip_address
from pathlib import Path

import grpc


def worker_channel(address, ca=None, cert=None, key=None):
    secure = any((ca, cert, key))
    if secure and not all((ca, cert, key)):
        raise ValueError("--tls-ca, --tls-cert and --tls-key must be supplied together")
    host, sep, port = address.rpartition(":")
    if (not sep or not host or not port.isascii() or not port.isdecimal()
            or len(port) > 5 or not 0 < int(port) <= 65535
            or any(c.isspace() or c in "/\\" for c in host)):
        raise ValueError("worker endpoint must be a host:port (bracket IPv6 addresses)")
    if host.startswith("[") and host.endswith("]"):
        if ip_address(host[1:-1]).version != 6:
            raise ValueError("brackets are only for IPv6 addresses")
        host = host[1:-1]
    elif any(c in ":[]" for c in host):
        raise ValueError("bracket IPv6 addresses")

    limit = 16 << 20
    options = [
        ("grpc.max_send_message_length", limit), ("grpc.max_receive_message_length", limit),
        ("grpc.enable_http_proxy", 0),
        ("grpc.keepalive_time_ms", 45_000), ("grpc.keepalive_timeout_ms", 10_000),
        ("grpc.http2.max_pings_without_data", 0),
    ]
    if secure:
        credentials = grpc.ssl_channel_credentials(
            root_certificates=Path(ca).read_bytes(),
            private_key=Path(key).read_bytes(),
            certificate_chain=Path(cert).read_bytes(),
        )
        # gRPC verifies the certificate against the endpoint host as supplied.
        return grpc.secure_channel(address, credentials, options=options)

    try:
        loopback = ip_address(host).is_loopback
    except ValueError:
        loopback = False
    if not loopback:
        raise ValueError("gRPC without mTLS requires a numeric loopback address")
    return grpc.insecure_channel(address, options=options)
