"""Public MAG sources only. Scoped resolver fallback, hostname verification stays on."""

from pathlib import Path
import hashlib
import http.client
import ipaddress
import json
import os
import shutil
import socket
import ssl
import subprocess
import threading
import time
import urllib.error
import urllib.request
import urllib.parse
import uuid

CA = Path(__file__).with_name("mozilla.pem")
CERT = "50f79f98dac192b20dbf73f35c56f0b0c557ab267ff5199d1117cc1180b70785"
DIRECT = ("files.grouplens.org", "www.cs.cornell.edu", "snap.stanford.edu", "mcauleylab.ucsd.edu")
ALLOWED = DIRECT + (
    "raw.githubusercontent.com",
    "huggingface.co",
    "drive.usercontent.google.com",
    "drive.google.com",
    "www.kaggle.com",
    "api.kaggle.com",
    "kaggle.com",
    "storage.googleapis.com",
    "www.cornell.edu",
    "ebnerd-dataset.s3.eu-west-1.amazonaws.com",
    "brianmcfee.net",
    "codeload.github.com",
    "grouplens.org",
)
SUFFIX = (
    ".xethub.hf.co",
    ".huggingface.co",
    ".googleusercontent.com",
    ".usercontent.google.com",
    ".googleapis.com",
    ".kaggleusercontent.com",
    ".kaggle.com",
)


def approved(host):
    return host in ALLOWED or host.endswith(SUFFIX)


def public_host(host):
    return (
        host
        if host in ALLOWED
        else next(("subdomain" + s for s in SUFFIX if host.endswith(s)), "other-host")
    )


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class Lookup:
    def __init__(self, contexts, emit, enabled):
        self.contexts = contexts
        self.emit = emit
        self.enabled = enabled
        self.answers = {}
        self.guard = threading.Lock()

    @staticmethod
    def parse(name, obj):
        if obj.get("Status") != 0 or obj.get("TC"):
            return []
        question = obj.get("Question") or []
        if (
            not question
            or question[0].get("name", "").lower().rstrip(".") != name
            or question[0].get("type") != 1
        ):
            return []
        valid = {name}
        for rec in obj.get("Answer", []):
            if (
                rec.get("type") == 5
                and rec.get("name", "").lower().rstrip(".") in valid
            ):
                valid.add(rec["data"].lower().rstrip("."))
        out = []
        for rec in obj.get("Answer", []):
            if (
                rec.get("type") != 1
                or rec.get("name", "").lower().rstrip(".") not in valid
            ):
                continue
            ip = ipaddress.IPv4Address(rec["data"])
            if (
                ip.is_global
                and not ip.is_multicast
                and not ip.is_reserved
                and str(ip) not in out
            ):
                out.append(str(ip))
        return out[:3]

    def query(self, name):
        if not self.enabled or not approved(name):
            return []
        with self.guard:
            t, ips = self.answers.get(name, (0, []))
            if t > time.monotonic():
                return ips
            params = urllib.parse.urlencode(dict(name=name, type="A"))
            ips = []
            for ctx in self.contexts:
                try:
                    opener = urllib.request.build_opener(
                        NoRedirect(), urllib.request.HTTPSHandler(context=ctx)
                    )
                    with opener.open(
                        "https://dns.google/resolve?" + params, timeout=10
                    ) as r:
                        obj = json.loads(r.read(65536))
                    ips = self.parse(name, obj)
                    break
                except (OSError, ValueError, TypeError, KeyError, AttributeError):
                    continue
            self.emit("DNS_HTTPS", public_host(name), "OK" if ips else "UNAVAILABLE")
            self.answers[name] = (time.monotonic() + (60 if ips else 15), ips)
            return ips

    def dial(self, address, timeout=60, source_address=None, *args, **kwargs):
        host, port = address
        try:
            return socket.create_connection(
                address, timeout, source_address, *args, **kwargs
            )
        except socket.gaierror as ex:
            host = host.lower().rstrip(".")
            self.emit("SYSTEM_DNS", public_host(host), "ERRNO", ex.errno)
            if port != 443 or not self.enabled or not approved(host):
                raise
            for ip in self.query(host):
                try:
                    # Only the TCP destination changes. HTTPSConnection still owns the original hostname and SNI.
                    return socket.create_connection(
                        (ip, port), min(timeout or 60, 15), source_address
                    )
                except OSError:
                    continue
            raise


class Network:
    def __init__(self, fetch, emit, doh=True):
        self.fetch = fetch
        self.emit = emit
        if hashlib.sha256(CA.read_bytes()).hexdigest() != CERT:
            raise RuntimeError("CA_BUNDLE_MISMATCH")
        self.contexts = [
            ssl.create_default_context(),
            ssl.create_default_context(cafile=str(CA)),
        ]
        for ctx in self.contexts:
            if ctx.verify_mode != ssl.CERT_REQUIRED or not ctx.check_hostname:
                raise RuntimeError("INVALID_TLS_POLICY")
        self.lookup = Lookup(self.contexts, emit, doh)
        self.original_resolve = fetch.resolve

    def connect(self, link, start, system):
        f = self.fetch
        parts = urllib.parse.urlsplit(link)
        f.require(
            parts.scheme == "https"
            and parts.hostname
            and not parts.username
            and parts.port in (None, 443),
            "HTTPS_REQUIRED",
        )
        lookup = self.lookup
        emit = self.emit

        class Https(http.client.HTTPSConnection):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self._create_connection = lookup.dial

            def connect(self):
                try:
                    super().connect()
                except ssl.SSLCertVerificationError as exc:
                    emit(
                        "CERT_VERIFY",
                        public_host(self._tunnel_host or self.host),
                        "CODE",
                        getattr(exc, "verify_code", "unknown"),
                    )
                    raise

        class Handler(urllib.request.HTTPSHandler):
            def https_open(self, req):
                return self.do_open(Https, req, context=self._context)

        headers = {
            "User-Agent": "MAG dataset reader/1.0",
            "Accept-Encoding": "identity",
        }
        if start:
            headers["Range"] = "bytes=%d-" % start
        for i, ctx in enumerate(self.contexts):
            opener = urllib.request.build_opener(f.Secure(), Handler(context=ctx))
            try:
                return opener.open(
                    urllib.request.Request(link, headers=headers),
                    timeout=18 if parts.hostname in DIRECT else (90 if parts.hostname == "huggingface.co" else 45)
                )
            except urllib.error.URLError as ex:
                if i or not isinstance(ex.reason, ssl.SSLCertVerificationError):
                    raise
                emit("TLS_RETRY", "MOZILLA", public_host(parts.hostname))
        raise f.Invalid("TLS_CERTIFICATE")

    def native(self, name, meta, cache, progress):
        f = self.fetch
        root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
        curl = root / "System32/curl.exe"
        if os.name != "nt" or not curl.is_file():
            raise f.Invalid("TLS_CERTIFICATE")
        url = meta["url"]
        f.require(urllib.parse.urlsplit(url).hostname in DIRECT, "TLS_CERTIFICATE")
        final = cache / name
        f.require(not os.path.lexists(final), "CACHE_CONFLICT")
        f.require(
            shutil.disk_usage(cache).free > meta["size"] + 128 * 1024**2, "DISK_SPACE"
        )
        work = cache / (".native_" + uuid.uuid4().hex)
        self.emit("NETWORK_RETRY", "WINDOWS_CURL", name)
        try:
            cmd = [
                str(curl),
                "-q",
                "--fail",
                "--silent",
                "--show-error",
                "--ipv4",
                "--http1.1",
                "--location",
                "--max-redirs",
                "6",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--connect-timeout",
                "20",
                "--speed-time",
                "30",
                "--speed-limit",
                "1024",
                "--max-time",
                "1800",
                "--max-filesize",
                str(meta["size"]),
                "--output",
                str(work),
                "--url",
                url,
            ]
            with subprocess.Popen(cmd, cwd=cache, stdin=subprocess.DEVNULL,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as p:
                try:
                    while p.poll() is None:
                        if progress:
                            progress(name,work.stat().st_size if work.exists() else 0,meta["size"])
                        try:
                            p.wait(timeout=1)
                        except subprocess.TimeoutExpired:
                            continue
                finally:
                    if p.poll() is None:
                        p.kill()
                        p.wait()
            if p.returncode:
                self.emit("WINDOWS_CURL", name, "EXIT", p.returncode)
                raise f.Invalid(
                    {6: "DNS_ERROR", 28: "TIMEOUT", 60: "TLS_CERTIFICATE"}.get(
                        p.returncode, "CURL_" + str(p.returncode)
                    )
                )
            f.require(f.verified(work, meta) == "SHA256", "DIGEST_MISMATCH")
            os.rename(work, final)
            return final, "DOWNLOADED", "SHA256"
        finally:
            work.unlink(missing_ok=True)

    def transfer(self, name, db, cache, local_dirs, online, progress):
        f = self.fetch
        try:
            return self.original_resolve(name, db, cache, local_dirs, online, progress)
        except Exception as exc:
            what = f.why(exc)
            if not online or isinstance(exc,f.Suspended):
                raise
            if (
                (what in ("TLS_CERTIFICATE","INCOMPLETE","IncompleteRead","RemoteDisconnected")
                 or what.startswith(("NETWORK_", "ConnectionResetError", "TimeoutError", "SSLError")))
                and os.name == "nt"
                and urllib.parse.urlsplit(db["files"][name]["url"]).hostname in DIRECT
            ):
                return self.native(name, db["files"][name], cache, progress)
            if what in ("INVALID_RANGE", "HTTP_416"):
                return self.original_resolve(
                    name, db, cache, local_dirs, online, progress
                )
            raise
