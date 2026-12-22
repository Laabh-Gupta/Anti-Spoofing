"""Bounded public HTTPS reader for direct files, articles and static media embeds."""
import asyncio
import ipaddress
import socket
import zlib
from pathlib import PurePosixPath

import httpx
from bs4 import BeautifulSoup
from fastapi import HTTPException

MAX_BYTES = 12 * 1024 * 1024
MAX_HTML = 2 * 1024 * 1024
EXTENSIONS = {
    "image": {"jpg", "jpeg", "png", "webp", "bmp"},
    "voice": {"wav", "mp3", "flac"},
    "text": {"txt", "docx", "pdf"},
    "video": {"mp4", "webm", "mov", "m4v"},
}
TYPES = {
    "image/jpeg": "jpg", "image/jpg": "jpg", "image/png": "png",
    "image/webp": "webp", "image/bmp": "bmp", "image/x-ms-bmp": "bmp",
    "audio/wav": "wav", "audio/x-wav": "wav", "audio/wave": "wav",
    "audio/vnd.wave": "wav", "audio/mpeg": "mp3", "audio/mp3": "mp3",
    "audio/x-mp3": "mp3", "audio/flac": "flac", "audio/x-flac": "flac",
    "video/mp4": "mp4", "video/webm": "webm", "video/quicktime": "mov", "video/x-m4v": "m4v",
    "application/pdf": "pdf", "text/plain": "txt", "text/html": "html",
    "application/xhtml+xml": "html",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
}
LABELS = {"image": "image", "voice": "audio", "text": "text", "video": "video"}


async def public_address(host):
    # Pin the validated address for this request. Repeat at every new destination.
    results = await asyncio.get_running_loop().getaddrinfo(
        host, 443, family=socket.AF_INET, type=socket.SOCK_STREAM,
    )
    addresses = [ipaddress.IPv4Address(item[4][0]) for item in results]
    if not addresses or any(not ip.is_global or ip.is_multicast or ip.is_reserved for ip in addresses):
        raise HTTPException(400, "Only public websites can be checked.")
    return str(addresses[0])


def checked_host(url):
    host = url.raw_host.decode("ascii")
    if (url.scheme != "https" or url.port or url.userinfo or "." not in host or len(str(url)) > 2048
            or any(c in host for c in ":%\\") or not host.isascii()):
        raise HTTPException(400, "Use a public HTTPS link without credentials or a custom port.")
    # Reject literal private addresses even before name resolution.
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return host
    if not ip.is_global or ip.is_multicast or ip.is_reserved:
        raise HTTPException(400, "Only public websites can be checked.")
    return host


def extension(url, mime, data):
    # CDNs often serve a generic type and omit the extension from signed URLs.
    if mime in TYPES and mime != "text/plain":
        return TYPES[mime]
    if mime in ("", "binary/octet-stream", "application/octet-stream", "text/plain"):
        for marker, suffix in ((b"\xff\xd8\xff", "jpg"), (b"\x89PNG\r\n\x1a\n", "png"),
                               (b"ID3", "mp3"), (b"fLaC", "flac"), (b"%PDF-", "pdf"),
                               (b"\x1aE\xdf\xa3", "webm")):
            if data.startswith(marker):
                return suffix
        if data[:4] == b"RIFF":
            return {b"WEBP": "webp", b"WAVE": "wav"}.get(data[8:12])
        if data[4:8] == b"ftyp":
            return "mp4"
        ext = PurePosixPath(url.path).suffix.lower().lstrip(".")
        if ext in TYPES.values() or ext == "jpeg":
            return ext
        if mime == "text/plain":
            return "txt"
    return None


async def read_body(response, limit):
    encoding = response.headers.get("content-encoding", "identity").lower().strip()
    if encoding not in {"identity", "gzip"}:
        raise HTTPException(415, "Unsupported HTTP compression. Upload the file instead.")
    size = response.headers.get("content-length", "")
    message = f"Linked content exceeds {limit // 1048576} MB."
    if size.isdecimal() and int(size) > limit:
        raise HTTPException(413, message)
    decoder = zlib.decompressobj(16 + zlib.MAX_WBITS) if encoding == "gzip" else None
    body, received = bytearray(), 0
    async for chunk in response.aiter_raw(65536):
        received += len(chunk)
        if received > limit:
            raise HTTPException(413, message)
        block = decoder.decompress(chunk, limit - len(body) + 1) if decoder else chunk
        if len(body) + len(block) > limit:
            raise HTTPException(413, message)
        body.extend(block)
    if decoder and (not decoder.eof or decoder.unused_data):
        raise HTTPException(422, "Incomplete or invalid compressed content.")
    return bytes(body)


async def download(url):
    for _ in range(4):
        host = checked_host(url)
        ip = await public_address(host)
        # A fresh client per hop avoids replaying cookies or reusing a TLS connection
        # for a different origin hosted on the same public IP.
        async with httpx.AsyncClient(trust_env=False, follow_redirects=False, timeout=8) as client:
            async with client.stream(
                "GET", url.copy_with(host=ip),
                headers={"Host": host, "Accept-Encoding": "identity"},
                extensions={"sni_hostname": host},
            ) as response:
                if response.has_redirect_location:
                    url = url.join(response.headers["location"])
                    continue
                if response.status_code != 200:
                    raise HTTPException(422, "The site did not return public content. Try a direct file.")
                mime = response.headers.get("content-type", "").split(";")[0].strip().lower()
                data = await read_body(response, MAX_HTML if TYPES.get(mime) == "html" else MAX_BYTES)
                ext = extension(url, mime, data)
                if not ext:
                    raise HTTPException(415, "Link to a supported image, audio file, video, document or article.")
                if ext == "html" and len(data) > MAX_HTML:
                    raise HTTPException(413, "Linked web pages must be under 2 MB.")
                return url, ext, data
    raise HTTPException(400, "Too many redirects. Use the final public URL.")


def page_parts(data):
    page = BeautifulSoup(data, "html.parser")
    for element in page.select("script, style, nav, header, footer, aside, form, noscript, [hidden]"):
        element.decompose()
    return page, page.find("article") or page.find("main") or page.body or page


def paragraphs(body):
    return "\n".join(p.get_text(" ", strip=True) for p in body.find_all("p"))


def article_text(data):
    return paragraphs(page_parts(data)[1])


def embedded(page, body, kind):
    tag = {"image": "img", "voice": "audio", "video": "video"}[kind]
    for element in body.select(tag):
        if tag == "img" and any(str(element.get(k, "")).isdigit() and
                                int(element[k]) < 32 for k in ("width", "height")):
            continue
        for item in [element, *element.find_all("source")]:
            src = item.get("data-src") or item.get("src") or ""
            mime = item.get("type", "").split(";")[0].strip().lower()
            ext = PurePosixPath(src.split("?")[0]).suffix.lstrip(".").lower()
            if not src or src.startswith(("data:", "blob:", "#")):
                continue
            if (mime and mime not in TYPES) or ext in {"m3u8", "mpd", "svg", "gif", "ogg", "avif"}:
                continue
            return src
    property_name = "og:" + LABELS[kind]
    for prop in [property_name + ":secure_url", property_name, property_name + ":url"]:
        item = page.find("meta", property=prop)
        if item and item.get("content"):
            return item["content"]
    return None


async def fetch_public_url(value, target="auto"):
    if target == "audio":
        target = "voice"
    if target != "auto" and target not in EXTENSIONS:
        raise HTTPException(400, "Choose text, image, audio or video.")
    try:
        async with asyncio.timeout(25):
            url, ext, data = await download(httpx.URL(value.strip()))
            if ext == "html" and target != "text":
                page, body = page_parts(data)
                if target != "auto" or len(paragraphs(body).split()) < 20:
                    options = ["video", "voice", "image"] if target == "auto" else [target]
                    for kind in options:
                        src = embedded(page, body, kind)
                        if src:
                            target = kind
                            url, ext, data = await download(url.join(src.strip()))
                            break
                    else:
                        if target != "auto":
                            raise HTTPException(422, f"No static {LABELS[target]} found. Paste a direct file link.")
            if target != "auto" and ext not in EXTENSIONS[target] and not (target == "text" and ext == "html"):
                raise HTTPException(415, f"This link did not return supported {LABELS[target]}. Try a direct file.")
            return f"{url.raw_host.decode('ascii')}.{ext}", data
    except (httpx.InvalidURL, ValueError, UnicodeError, zlib.error):
        raise HTTPException(400, "Invalid HTTPS link or response.") from None
    except (httpx.HTTPError, OSError, TimeoutError):
        raise HTTPException(422, "Could not reach that public link. Try uploading the file.") from None
