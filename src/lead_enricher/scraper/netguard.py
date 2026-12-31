"""Network egress guard: every outbound connection is resolved, checked and pinned before it is opened.

:func:`lead_enricher.scraper.urls.is_public_http_url` is a *syntactic* check - it rejects IP literals,
``localhost`` and intranet suffixes, but it cannot know that ``evil.example.com`` resolves to ``127.0.0.1``,
and Playwright's route handler only ever sees the first URL of a redirect chain. This module closes both
gaps at the socket layer:

* :class:`EgressGuard` resolves a host, refuses it unless **every** address it resolves to is public
  (global unicast, not loopback / private / link-local / CGNAT / multicast / reserved) and the port is
  allowed, and returns the validated addresses so the caller connects to exactly what was checked (no DNS
  rebinding window between check and connect).
* :class:`EgressProxy` is a tiny local HTTP proxy (``CONNECT`` for HTTPS, absolute-form requests for plain
  HTTP) that applies the guard to every connection. Chromium contexts and the shared ``httpx`` client are
  both pointed at it, so redirect hops, sub-resources and fallbacks are all covered by one policy.
"""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import socket
import time
from collections import deque
from collections.abc import Awaitable, Callable, Collection
from dataclasses import dataclass
from typing import Final
from urllib.parse import urlsplit

from lead_enricher.scraper.urls import is_public_hostname

Resolver = Callable[[str, int], Awaitable[list[str]]]
IpPolicy = Callable[[str], bool]
HostPolicy = Callable[[str], bool]

GUARD_HEADER: Final[str] = "X-Egress-Guard"
_MAX_HEAD_BYTES: Final[int] = 64 * 1024
_HOP_BY_HOP: Final[frozenset[str]] = frozenset(
    {"proxy-connection", "proxy-authorization", "connection", "keep-alive", "te", "trailer", "upgrade"}
)
# NAT64 prefixes: a gateway translates these to the IPv4 address in the low 32 bits.
_NAT64_WELL_KNOWN: Final[ipaddress.IPv6Network] = ipaddress.IPv6Network("64:ff9b::/96")  # RFC 6052
_NAT64_LOCAL_USE: Final[ipaddress.IPv6Network] = ipaddress.IPv6Network("64:ff9b:1::/48")  # RFC 8215


def is_public_ip(address: str) -> bool:
    """True only for globally routable unicast addresses.

    IPv4-mapped, 6to4 and well-known-prefix NAT64 addresses are judged by the IPv4 address they reach
    (``64:ff9b::7f00:1`` is loopback); local-use NAT64 translates to operator-defined targets and is refused.
    """
    try:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address):
        if ip in _NAT64_LOCAL_USE:
            return False
        if ip in _NAT64_WELL_KNOWN:
            ip = ipaddress.IPv4Address(int(ip) & 0xFFFF_FFFF)
        else:
            mapped = ip.ipv4_mapped or ip.sixtofour
            if mapped is not None:
                ip = mapped
    return ip.is_global and not ip.is_multicast


async def system_resolver(host: str, port: int) -> list[str]:
    loop = asyncio.get_running_loop()
    infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    addresses: list[str] = []
    for _family, _type, _proto, _canon, sockaddr in infos:
        address = str(sockaddr[0])
        if address not in addresses:
            addresses.append(address)
    return addresses


@dataclass(frozen=True, slots=True)
class EgressDecision:
    allowed: bool
    host: str
    port: int
    addresses: tuple[str, ...] = ()
    reason: str = ""


class EgressGuard:
    """Resolve-then-check policy for outbound TCP connections."""

    def __init__(
        self,
        *,
        resolver: Resolver | None = None,
        allowed_ports: Collection[int] = (80, 443),
        ip_allowed: IpPolicy = is_public_ip,
        hostname_allowed: HostPolicy = is_public_hostname,
        resolve_timeout_s: float = 5.0,
        cache_ttl_s: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._resolver = resolver or system_resolver
        self._allowed_ports = frozenset(allowed_ports)
        self._ip_allowed = ip_allowed
        self._hostname_allowed = hostname_allowed
        self._resolve_timeout_s = resolve_timeout_s
        self._cache_ttl_s = cache_ttl_s
        self._clock = clock
        self._cache: dict[str, tuple[float, tuple[str, ...]]] = {}
        self._denials: deque[tuple[float, str]] = deque(maxlen=64)

    def _deny(self, host: str, port: int, reason: str) -> EgressDecision:
        self._denials.append((self._clock(), f"{host}:{port} ({reason})"))
        return EgressDecision(False, host, port, reason=reason)

    def denials_since(self, since: float) -> list[str]:
        """Human-readable denials recorded at or after ``since`` (same clock as the guard)."""
        return [text for at, text in self._denials if at >= since]

    def now(self) -> float:
        return self._clock()

    async def _resolve(self, host: str, port: int) -> tuple[str, ...]:
        cached = self._cache.get(host)
        if cached is not None and self._clock() - cached[0] < self._cache_ttl_s:
            return cached[1]
        addresses = tuple(await asyncio.wait_for(self._resolver(host, port), timeout=self._resolve_timeout_s))
        self._cache[host] = (self._clock(), addresses)
        return addresses

    async def check(self, host: str, port: int) -> EgressDecision:
        host = host.strip().strip("[]").lower().rstrip(".")
        if not host:
            return self._deny(host, port, "no host")
        if port not in self._allowed_ports:
            return self._deny(host, port, f"port {port} is not allowed")
        try:
            ipaddress.ip_address(host.split("%", 1)[0])
        except ValueError:
            pass
        else:
            if not self._ip_allowed(host):
                return self._deny(host, port, "non-public IP address")
            return EgressDecision(True, host, port, (host,))
        if not self._hostname_allowed(host):
            return self._deny(host, port, "non-public host name")
        try:
            addresses = await self._resolve(host, port)
        except (OSError, TimeoutError) as exc:
            return self._deny(host, port, f"DNS lookup failed: {type(exc).__name__}")
        if not addresses:
            return self._deny(host, port, "DNS returned no addresses")
        blocked = [address for address in addresses if not self._ip_allowed(address)]
        if blocked:
            return self._deny(host, port, f"resolves to non-public {', '.join(blocked[:3])}")
        # IPv4 first: hosts without IPv6 routing fail fast on v6 addresses anyway, but this saves a timeout.
        ordered = sorted(addresses, key=lambda address: ":" in address)
        return EgressDecision(True, host, port, tuple(ordered))


def _split_host_port(authority: str, default_port: int) -> tuple[str, int]:
    authority = authority.strip()
    if authority.startswith("["):
        host, _, rest = authority[1:].partition("]")
        port_text = rest[1:] if rest.startswith(":") else ""
    else:
        host, sep, port_text = authority.rpartition(":")
        if not sep:
            host, port_text = authority, ""
    port = int(port_text) if port_text else default_port
    if not 0 < port < 65536:
        raise ValueError(f"bad port {port}")
    return host, port


class EgressProxy:
    """A loopback HTTP proxy that applies an :class:`EgressGuard` to every connection it opens."""

    def __init__(self, guard: EgressGuard, *, connect_timeout_s: float = 10.0, idle_timeout_s: float = 90.0) -> None:
        self.guard = guard
        self._connect_timeout_s = connect_timeout_s
        self._idle_timeout_s = idle_timeout_s
        self._server: asyncio.Server | None = None
        self._tasks: set[asyncio.Task[None]] = set()
        self._port = 0

    @property
    def url(self) -> str:
        if self._server is None:
            raise RuntimeError("EgressProxy.start() has not been called")
        return f"http://127.0.0.1:{self._port}"

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._on_client, "127.0.0.1", 0)
        self._port = int(self._server.sockets[0].getsockname()[1])

    async def close(self) -> None:
        server, self._server = self._server, None
        if server is not None:
            server.close()
        for task in list(self._tasks):
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        if server is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(server.wait_closed(), timeout=2.0)

    async def __aenter__(self) -> EgressProxy:
        await self.start()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.close()

    # -- connection handling ------------------------------------------------------------------
    async def _on_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        if task is not None:
            self._tasks.add(task)
        try:
            await self._serve(reader, writer)
        except (asyncio.CancelledError, Exception):
            pass
        finally:
            if task is not None:
                self._tasks.discard(task)
            await self._close_writer(writer)

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=self._idle_timeout_s)
        except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, TimeoutError):
            return
        if len(head) > _MAX_HEAD_BYTES:
            await self._reply(writer, 431, "request head too large")
            return
        lines = head.decode("latin-1").split("\r\n")
        try:
            method, target, version = lines[0].split(" ", 2)
        except ValueError:
            await self._reply(writer, 400, "malformed request line")
            return
        if method.upper() == "CONNECT":
            await self._tunnel(reader, writer, target)
        else:
            await self._forward(reader, writer, method, target, version, lines[1:])

    async def _open_upstream(
        self, host: str, port: int
    ) -> tuple[EgressDecision, tuple[asyncio.StreamReader, asyncio.StreamWriter] | None]:
        decision = await self.guard.check(host, port)
        if not decision.allowed:
            return decision, None
        for address in decision.addresses:
            try:
                streams = await asyncio.wait_for(
                    asyncio.open_connection(address, port), timeout=self._connect_timeout_s
                )
            except (OSError, TimeoutError):
                continue
            return decision, streams
        return EgressDecision(False, host, port, decision.addresses, "connection failed"), None

    async def _tunnel(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, target: str) -> None:
        try:
            host, port = _split_host_port(target, 443)
        except ValueError:
            await self._reply(writer, 400, "bad CONNECT target")
            return
        decision, upstream = await self._open_upstream(host, port)
        if upstream is None:
            await self._reply(writer, 403 if decision.reason != "connection failed" else 502, decision.reason)
            return
        writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
        await writer.drain()
        await self._relay(reader, writer, *upstream)

    async def _forward(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        method: str,
        target: str,
        version: str,
        header_lines: list[str],
    ) -> None:
        try:
            parts = urlsplit(target)
            if parts.scheme.lower() != "http" or not parts.hostname:
                raise ValueError(target)
            host, port = parts.hostname, parts.port or 80
        except ValueError:
            await self._reply(writer, 400, "only absolute http:// URLs can be proxied without CONNECT")
            return
        decision, upstream = await self._open_upstream(host, port)
        if upstream is None:
            await self._reply(writer, 403 if decision.reason != "connection failed" else 502, decision.reason)
            return
        path = parts.path or "/"
        if parts.query:
            path = f"{path}?{parts.query}"
        kept = [line for line in header_lines if line and line.split(":", 1)[0].strip().lower() not in _HOP_BY_HOP]
        rewritten = "\r\n".join([f"{method} {path} {version}", *kept, "Connection: close", "", ""])
        upstream_reader, upstream_writer = upstream
        upstream_writer.write(rewritten.encode("latin-1"))
        await upstream_writer.drain()
        await self._relay(reader, writer, upstream_reader, upstream_writer)

    async def _relay(
        self,
        client_reader: asyncio.StreamReader,
        client_writer: asyncio.StreamWriter,
        upstream_reader: asyncio.StreamReader,
        upstream_writer: asyncio.StreamWriter,
    ) -> None:
        upload = asyncio.ensure_future(self._pipe(client_reader, upstream_writer))
        download = asyncio.ensure_future(self._pipe(upstream_reader, client_writer))
        try:
            done, _pending = await asyncio.wait({upload, download}, return_when=asyncio.FIRST_COMPLETED)
            if download not in done:
                # The client finished sending; let the response drain for a bounded time.
                with contextlib.suppress(TimeoutError, asyncio.CancelledError):
                    await asyncio.wait_for(asyncio.shield(download), timeout=self._idle_timeout_s)
        finally:
            for task in (upload, download):
                task.cancel()
            await asyncio.gather(upload, download, return_exceptions=True)
            await self._close_writer(upstream_writer)

    async def _pipe(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while True:
                data = await asyncio.wait_for(reader.read(65_536), timeout=self._idle_timeout_s)
                if not data:
                    break
                writer.write(data)
                await writer.drain()
        except (OSError, TimeoutError):
            pass
        finally:
            with contextlib.suppress(Exception):
                if writer.can_write_eof():
                    writer.write_eof()

    @staticmethod
    async def _reply(writer: asyncio.StreamWriter, status: int, reason: str) -> None:
        body = f"egress refused: {reason}\n".encode()
        phrase = {400: "Bad Request", 403: "Forbidden", 431: "Request Header Fields Too Large"}.get(
            status, "Bad Gateway"
        )
        head = (
            f"HTTP/1.1 {status} {phrase}\r\n{GUARD_HEADER}: denied\r\nContent-Type: text/plain\r\n"
            f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n"
        )
        with contextlib.suppress(Exception):
            writer.write(head.encode("latin-1") + body)
            await writer.drain()

    @staticmethod
    async def _close_writer(writer: asyncio.StreamWriter) -> None:
        with contextlib.suppress(Exception):
            writer.close()
            await asyncio.wait_for(writer.wait_closed(), timeout=2.0)
