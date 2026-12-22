"""Read one public HTTPS resource. No redirects, credentials, proxies or scripts."""
import asyncio
import ipaddress
import socket
from pathlib import PurePosixPath

import httpx
from bs4 import BeautifulSoup
from fastapi import HTTPException

MAX_BYTES = 12 * 1024 * 1024
MAX_HTML = 2 * 1024 * 1024
TYPES = {
    "image/jpeg": "jpg", "image/png": "png", "image/webp": "webp", "image/bmp": "bmp",
    "audio/wav": "wav", "audio/x-wav": "wav", "audio/mpeg": "mp3", "audio/flac": "flac",
    "application/pdf": "pdf", "text/plain": "txt", "text/html": "html",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
}


async def public_address(host):
    # Limit outbound connections to routable IPv4. Never resolve the hostname again.
    results = await asyncio.get_running_loop().getaddrinfo(
        host, 443, family=socket.AF_INET, type=socket.SOCK_STREAM,
    )
    addresses = [ipaddress.IPv4Address(item[4][0]) for item in results]
    if not addresses or any(not ip.is_global or ip.is_multicast or ip.is_reserved for ip in addresses):
        raise HTTPException(400, "Only public websites can be checked.")
    return str(addresses[0])


async def fetch_public_url(value):
    try:
        url = httpx.URL(value.strip())
        host = url.raw_host.decode("ascii")
        if (url.scheme != "https" or url.port or url.userinfo or "." not in host
                or ":" in host or "%" in host or "\\" in host):
            raise HTTPException(400, "Enter a public HTTPS link without credentials or a custom port.")
        async with asyncio.timeout(15):
            ip = await public_address(host)
            # Keep the original Host and TLS certificate verification name.
            async with httpx.AsyncClient(trust_env=False, follow_redirects=False, timeout=8) as client:
                async with client.stream(
                    "GET", url.copy_with(host=ip),
                    headers={"Host": host, "Accept-Encoding": "identity"},
                    extensions={"sni_hostname": host},
                ) as response:
                    if response.is_redirect:
                        raise HTTPException(400, "Paste the final URL after the redirect.")
                    if response.status_code != 200:
                        raise HTTPException(422, "The site did not return a public file or article.")
                    if response.headers.get("content-encoding", "identity").lower() != "identity":
                        raise HTTPException(415, "Download this compressed response and upload the file.")
                    content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
                    ext = TYPES.get(content_type)
                    if content_type == "application/octet-stream":
                        ext = PurePosixPath(url.path).suffix.lstrip(".").lower()
                        if ext not in set(TYPES.values()) | {"jpeg"}:
                            ext = None
                    if not ext:
                        raise HTTPException(415, "Link to an image, voice clip, document or article.")
                    limit = MAX_HTML if ext == "html" else MAX_BYTES
                    data = bytearray()
                    async for chunk in response.aiter_raw():
                        if len(data) + len(chunk) > limit:
                            raise HTTPException(413, f"Linked content exceeds {limit // 1048576} MB.")
                        data.extend(chunk)
                    return f"{host}.{ext}", bytes(data)
    except (httpx.InvalidURL, ValueError, UnicodeError):
        raise HTTPException(400, "Invalid HTTPS link.") from None
    except (httpx.HTTPError, OSError, TimeoutError):
        raise HTTPException(422, "Could not reach that public link. Try uploading a file.") from None


def article_text(data):
    page = BeautifulSoup(data, "html.parser")
    for element in page.select("script, style, nav, header, footer, aside, form, noscript, [hidden]"):
        element.decompose()
    body = page.find("article") or page.find("main") or page.body or page
    return "\n".join(p.get_text(" ", strip=True) for p in body.find_all("p"))
