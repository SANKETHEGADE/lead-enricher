"""Egress guard: resolve-then-check policy, the loopback proxy, and its use by the plain-HTTP fetch path."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx
import pytest

from conftest import make_settings
from lead_enricher.scraper.browser import DomainBrowserSession, build_http_client
from lead_enricher.scraper.netguard import GUARD_HEADER, EgressGuard, EgressProxy, is_public_ip


@pytest.mark.parametrize(
    ("address", "public"),
    [
        ("93.184.215.14", True),
        ("2606:4700::6810:84e5", True),
        ("127.0.0.1", False),
        ("10.1.2.3", False),
        ("172.16.0.1", False),
        ("192.168.1.1", False),
        ("169.254.169.254", False),  # cloud metadata
        ("100.64.0.1", False),  # CGNAT
        ("0.0.0.0", False),
        ("224.0.0.1", False),  # multicast
        ("::1", False),
        ("fd00::1", False),
        ("fe80::1%eth0", False),
        ("::ffff:127.0.0.1", False),  # IPv4-mapped loopback
        ("::ffff:93.184.215.14", True),
        ("64:ff9b::7f00:1", False),  # RFC 6052 NAT64 of 127.0.0.1
        ("64:ff9b::a9fe:a9fe", False),  # NAT64 of 169.254.169.254
        ("64:ff9b::808:808", True),  # NAT64 of 8.8.8.8
        ("64:ff9b:1::808:808", False),  # RFC 8215 local-use NAT64 is refused outright
        ("64:ff9b:1:abcd::5db8:d70e", False),
        ("not-an-ip", False),
    ],
)
def test_is_public_ip(address: str, public: bool) -> None:
    assert is_public_ip(address) is public


def fake_resolver(table: dict[str, list[str]], calls: list[str] | None = None) -> Any:
    async def resolve(host: str, port: int) -> list[str]:
        if calls is not None:
            calls.append(host)
        if host not in table:
            raise OSError("NXDOMAIN")
        return table[host]

    return resolve


async def test_guard_refuses_hosts_that_resolve_to_private_addresses() -> None:
    guard = EgressGuard(
        resolver=fake_resolver(
            {
                "www.postman.com": ["104.18.1.1", "2606:4700::1"],
                "rebind.attacker.com": ["127.0.0.1"],
                "split.attacker.com": ["104.18.1.1", "10.0.0.5"],
            }
        )
    )

    allowed = await guard.check("www.postman.com", 443)
    rebind = await guard.check("rebind.attacker.com", 443)
    split = await guard.check("split.attacker.com", 80)
    missing = await guard.check("nxdomain.attacker.com", 443)

    assert allowed.allowed and allowed.addresses == ("104.18.1.1", "2606:4700::1")  # IPv4 first
    assert not rebind.allowed and "127.0.0.1" in rebind.reason
    assert not split.allowed and "10.0.0.5" in split.reason  # every answer must be public, not just one
    assert not missing.allowed and "DNS lookup failed" in missing.reason


async def test_guard_refuses_dns64_answers_that_translate_to_private_addresses() -> None:
    guard = EgressGuard(
        resolver=fake_resolver(
            {"nat64.attacker.com": ["64:ff9b::a9fe:a9fe"], "v6only.example.org": ["64:ff9b::808:808"]}
        )
    )

    refused = await guard.check("nat64.attacker.com", 80)
    allowed = await guard.check("v6only.example.org", 443)

    assert not refused.allowed and "64:ff9b::a9fe:a9fe" in refused.reason  # the gateway would reach 169.254.169.254
    assert allowed.allowed and allowed.addresses == ("64:ff9b::808:808",)
    assert not (await guard.check("[64:ff9b::7f00:1]", 443)).allowed  # an IP literal is judged the same way


async def test_guard_checks_ip_literals_ports_and_hostnames_without_dns() -> None:
    calls: list[str] = []
    guard = EgressGuard(resolver=fake_resolver({}, calls))

    assert not (await guard.check("169.254.169.254", 80)).allowed
    assert not (await guard.check("[::1]", 443)).allowed
    assert not (await guard.check("localhost", 443)).allowed
    assert not (await guard.check("printer.internal", 443)).allowed
    assert not (await guard.check("www.postman.com", 8080)).allowed
    assert (await guard.check("93.184.215.14", 443)).allowed
    assert calls == []  # none of these needed a lookup


async def test_guard_caches_answers_and_records_denials() -> None:
    calls: list[str] = []
    now = [100.0]
    guard = EgressGuard(
        resolver=fake_resolver({"a.example.org": ["93.184.215.14"], "b.example.org": ["10.0.0.1"]}, calls),
        cache_ttl_s=30.0,
        clock=lambda: now[0],
    )

    await guard.check("a.example.org", 443)
    await guard.check("a.example.org", 443)
    now[0] = 131.0
    await guard.check("a.example.org", 443)
    mark = guard.now()
    await guard.check("b.example.org", 443)

    assert calls == ["a.example.org", "a.example.org", "b.example.org"]  # a.example.org re-resolved only after the TTL
    assert guard.denials_since(mark) == ["b.example.org:443 (resolves to non-public 10.0.0.1)"]
    assert guard.denials_since(mark + 1) == []


# -- the proxy against a real local server ----------------------------------------------------------------


class _Upstream(BaseHTTPRequestHandler):
    seen: list[str]

    def do_GET(self) -> None:
        self.seen.append(self.path)
        port = self.server.server_address[1]
        if self.path == "/hop":
            self.send_response(302)
            self.send_header("Location", f"http://localhost:{port}/secret")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        body = f"<html><body>{self.path} {self.headers.get('Connection')}</body></html>".encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        return None


@pytest.fixture
def upstream() -> Iterator[tuple[int, list[str]]]:
    seen: list[str] = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), type("Upstream", (_Upstream,), {"seen": seen}))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield int(server.server_address[1]), seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def loopback_only_guard(port: int) -> EgressGuard:
    """Treat 127.0.0.1 as the only "public" address; ``localhost`` resolves to a refused one."""
    return EgressGuard(
        resolver=fake_resolver({"localhost": ["127.0.0.2"], "site.example.org": ["127.0.0.1"]}),
        allowed_ports={port},
        ip_allowed=lambda address: address == "127.0.0.1",
        hostname_allowed=lambda host: True,
    )


async def test_proxy_forwards_allowed_http_and_refuses_the_rest(upstream: tuple[int, list[str]]) -> None:
    port, seen = upstream
    async with (
        EgressProxy(loopback_only_guard(port)) as proxy,
        httpx.AsyncClient(proxy=proxy.url, trust_env=False) as client,
    ):
        ok = await client.get(f"http://site.example.org:{port}/ok?x=1")
        refused = await client.get(f"http://localhost:{port}/secret")

    assert ok.status_code == 200 and "/ok?x=1 close" in ok.text  # origin-form path, Connection: close upstream
    assert refused.status_code == 403 and refused.headers[GUARD_HEADER] == "denied"
    assert "127.0.0.2" in refused.text
    assert seen == ["/ok?x=1"]  # the refused request never reached the server


async def test_proxy_connect_tunnels_are_guarded(upstream: tuple[int, list[str]]) -> None:
    port, seen = upstream
    async with EgressProxy(loopback_only_guard(port)) as proxy:
        proxy_port = int(proxy.url.rsplit(":", 1)[1])

        async def connect(target: str) -> bytes:
            reader, writer = await asyncio.open_connection("127.0.0.1", proxy_port)
            writer.write(f"CONNECT {target} HTTP/1.1\r\nHost: {target}\r\n\r\n".encode())
            await writer.drain()
            status = await reader.readuntil(b"\r\n\r\n")
            if b" 200 " in status:
                writer.write(b"GET /tunnelled HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
                await writer.drain()
            status += await asyncio.wait_for(reader.read(), timeout=5)
            writer.close()
            return status

        allowed = await connect(f"127.0.0.1:{port}")
        refused = await connect(f"localhost:{port}")
        wrong_port = await connect("127.0.0.1:22")

    assert allowed.startswith(b"HTTP/1.1 200") and b"/tunnelled" in allowed
    assert refused.startswith(b"HTTP/1.1 403") and b"127.0.0.2" in refused
    assert wrong_port.startswith(b"HTTP/1.1 403") and b"port 22" in wrong_port
    assert seen == ["/tunnelled"]


async def test_guarded_http_fetch_refuses_a_redirect_into_a_private_address(upstream: tuple[int, list[str]]) -> None:
    port, seen = upstream
    guard = loopback_only_guard(port)
    async with EgressProxy(guard) as proxy:
        client = build_http_client(make_settings(), proxy=proxy.url)
        session = DomainBrowserSession(None, client, make_settings(), allow_private_hosts=True, guard=guard)
        try:
            result = await session.fetch(f"http://site.example.org:{port}/hop")
            status = await session.probe(f"http://localhost:{port}/secret")
        finally:
            await client.aclose()

    assert result.status == "error" and result.method == "httpx"
    assert "refused by egress guard" in result.detail and "127.0.0.2" in result.detail
    assert status is None
    assert seen == ["/hop"]  # the redirect target was resolved, refused, and never contacted
