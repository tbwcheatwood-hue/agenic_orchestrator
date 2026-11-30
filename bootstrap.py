"""LM Link Swarm worker bootstrap (stdlib only, cross-platform).

Piped straight from the controller, so it must never import anything that is
not in the Python standard library:

    curl -s http://<controller-lan-ip>:<port>/bootstrap.py | python3 - --token <token>
    curl -s http://<controller-lan-ip>:<port>/bootstrap.py | python3 - --token <token> --install

It (1) refuses any controller address outside RFC1918 / Tailscale CGNAT /
loopback, (2) verifies and saves worker_agent.py, (3) creates a private venv
with the daemon's dependencies, and (4) either runs the daemon in the
foreground or, with --install, registers it as a per-user background service
(systemd user unit, launchd agent, or Scheduled Task).

The address allow-list is duplicated from worker_agent.py on purpose: this
script has to validate where it downloads from before it has anything to import.
"""
from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import platform
import re
import socket
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

# Filled in by the controller when it serves this file.
CONTROLLER_URL = "__CONTROLLER_URL__"
WORKER_SHA256 = "__WORKER_SHA256__"

INSTALL_DIR = Path.home() / ".lmlink-swarm"
VENV_DIR = INSTALL_DIR / "venv"
WORKER_FILE = INSTALL_DIR / "worker_agent.py"
LOG_FILE = INSTALL_DIR / "worker.log"
REQUIREMENTS = ("fastapi", "uvicorn", "zeroconf", "psutil")
ALLOWED_NETWORKS = (
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10", "127.0.0.0/8",
    "::1/128", "fc00::/7", "fe80::/10",
)


def say(message: str) -> None:
    print(f"[lmlink-swarm] {message}", file=sys.stderr, flush=True)


def fail(message: str, code: int = 1) -> None:
    say(f"ERROR: {message}")
    sys.exit(code)


# ---- air-gap kill-switch (mirror of worker_agent.is_allowed_address) ----

def _canonical(address: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    ip = ipaddress.ip_address(address.split("%", 1)[0])
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        elif ip.sixtofour is not None:
            ip = ip.sixtofour
        elif ip.teredo is not None:
            ip = ip.teredo[1]
    return ip


def is_allowed_address(address: str) -> bool:
    try:
        ip = _canonical(address)
    except ValueError:
        return False
    return any(ip in ipaddress.ip_network(net) for net in ALLOWED_NETWORKS)


def check_controller(url: str) -> None:
    """Hard-block public controllers and unresolved names before any request is made."""
    match = re.fullmatch(r"https?://(\[[^\]]+\]|[^/:]+)(:\d+)?", url)
    if not match:
        fail(f"controller URL is malformed: {url!r}")
    host = match.group(1).strip("[]")
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        fail(f"cannot resolve controller {host}: {exc}")
    addresses = list(dict.fromkeys(info[4][0].split("%", 1)[0] for info in infos))
    blocked = [a for a in addresses if not is_allowed_address(a)]
    if not addresses or blocked:
        fail(f"refusing controller {host}: resolves outside the air-gap allow-list {blocked or addresses}")
    say(f"controller {host} is inside the air-gap allow-list")


# ---- download & environment ----

def fetch(url: str) -> bytes:
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            return response.read()
    except (urllib.error.URLError, OSError, ValueError) as exc:
        fail(f"could not download {url}: {exc}")


def download_worker() -> None:
    source = fetch(f"{CONTROLLER_URL}/worker_agent.py")
    digest = hashlib.sha256(source).hexdigest()
    if re.fullmatch(r"[0-9a-f]{64}", WORKER_SHA256) and digest != WORKER_SHA256:
        fail("downloaded worker_agent.py failed its integrity check; run the command again")
    INSTALL_DIR.mkdir(parents=True, exist_ok=True)
    WORKER_FILE.write_bytes(source)
    say(f"saved worker_agent.py ({len(source)} bytes, sha256 {digest[:12]})")


def run_ok(args: list[str], **kwargs: object) -> bool:
    try:
        return subprocess.run(args, check=False, **kwargs).returncode == 0  # type: ignore[arg-type]
    except OSError:
        return False


def python_in_venv() -> Path:
    return VENV_DIR / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def dependencies_satisfied(python: Path) -> bool:
    quiet: dict = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    return run_ok([str(python), "-c", "import fastapi, uvicorn, zeroconf, psutil"], **quiet)


def ensure_environment() -> Path:
    """Return a Python executable that can import the daemon's dependencies."""
    if dependencies_satisfied(python_in_venv()):
        return python_in_venv()
    quiet: dict = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    say(f"preparing virtual environment in {VENV_DIR}")
    if not run_ok([sys.executable, "-m", "venv", str(VENV_DIR)]):
        # Some distros ship Python without the venv module (Ubuntu without python3-venv).
        say("venv unavailable; falling back to a per-user install")
        if not run_ok([sys.executable, "-m", "pip", "install", "--user", "--quiet", *REQUIREMENTS]):
            fail("could not install dependencies: install python3-venv, or fastapi/uvicorn/zeroconf/psutil by hand")
        return Path(sys.executable)
    if not run_ok([str(python_in_venv()), "-m", "pip", "install", "--quiet", "--disable-pip-version-check", *REQUIREMENTS]):
        fail("pip could not install the worker dependencies")
    return python_in_venv()


# ---- service installation ----

def systemd_quote(token: str) -> str:
    """Quote an ExecStart token. Unquoted '-' prefixes mean 'ignore failure' to systemd."""
    if re.fullmatch(r"[A-Za-z0-9_./@:+,\-]+", token) and not token.startswith("-"):
        return token
    return '"' + token.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%") + '"'


def install_systemd(command: list[str]) -> bool:
    quiet: dict = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    if not run_ok(["systemctl", "--user", "show-environment"], **quiet):
        return False
    unit_dir = Path.home() / ".config" / "systemd" / "user"
    unit_dir.mkdir(parents=True, exist_ok=True)
    unit_dir.joinpath("lmlink-swarm-worker.service").write_text(
        "[Unit]\nDescription=LM Link Swarm worker\nAfter=network-online.target\nWants=network-online.target\n\n"
        "[Service]\nType=simple\nWorkingDirectory=%h/.lmlink-swarm\n"
        f"ExecStart={' '.join(systemd_quote(part) for part in command)}\n"
        "Restart=on-failure\nRestartSec=5\n\n[Install]\nWantedBy=default.target\n"
    )
    run_ok(["systemctl", "--user", "daemon-reload"])
    run_ok(["systemctl", "--user", "stop", "lmlink-swarm-worker.service"])  # replace a stale instance
    return run_ok(["systemctl", "--user", "enable", "--now", "lmlink-swarm-worker.service"], **quiet)


def install_launchd(command: list[str]) -> bool:
    label = "com.lmlink.swarm-worker"
    plist = Path.home() / "Library" / "LaunchAgents" / f"{label}.plist"
    plist.parent.mkdir(parents=True, exist_ok=True)
    plist.write_text(json.dumps({
        "Label": label, "ProgramArguments": command, "RunAtLoad": True, "KeepAlive": True,
        "WorkingDirectory": str(INSTALL_DIR), "StandardOutPath": str(LOG_FILE), "StandardErrorPath": str(LOG_FILE),
    }, indent=2))
    run_ok(["launchctl", "unload", str(plist)])
    return run_ok(["launchctl", "load", str(plist)])


def install_scheduled_task(command: list[str]) -> bool:
    # Task Scheduler needs the program and every argument individually quoted.
    quoted = " ".join(f'"{part}"' for part in command)
    return run_ok(["schtasks", "/create", "/tn", "LMLinkSwarmWorker", "/tr", quoted, "/sc", "onlogon", "/f"]) and run_ok(
        ["schtasks", "/run", "/tn", "LMLinkSwarmWorker"]
    )


def install_detached(command: list[str]) -> bool:
    options: dict = {"stdin": subprocess.DEVNULL, "stdout": open(LOG_FILE, "ab"), "stderr": subprocess.STDOUT}
    if os.name == "nt":
        options["creationflags"] = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        options["start_new_session"] = True
    subprocess.Popen(command, **options)  # type: ignore[arg-type]
    return True


def install_service(command: list[str]) -> None:
    system = platform.system()
    if system == "Linux":
        installed, how = install_systemd(command), "systemd user service (lmlink-swarm-worker)"
        if not installed:
            installed, how = install_detached(command), "detached background process"
    elif system == "Darwin":
        installed, how = install_launchd(command), "launchd agent (com.lmlink.swarm-worker)"
    elif system == "Windows":
        installed, how = install_scheduled_task(command), "Scheduled Task (LMLinkSwarmWorker)"
    else:
        installed, how = install_detached(command), "detached background process"
    if not installed:
        fail("could not register the background service; re-run without --install to run in the foreground")
    say(f"worker installed as {how} and will pair with the controller on its own")
    say(f"logs: {LOG_FILE}")


# ---- entry point ----

def parse_args(argv: list[str]) -> tuple[str, bool, int | None, str]:
    token, install, port, name = "", False, None, ""
    takes_value = {"--token", "--port", "--name"}
    i = 0
    while i < len(argv):
        arg, value = argv[i], None
        if "=" in arg and arg.startswith("--"):
            arg, value = arg.split("=", 1)
        elif arg in takes_value:
            i += 1
            if i >= len(argv):
                fail(f"{arg} needs a value")
            value = argv[i]
        if arg == "--token":
            token = value or ""
        elif arg == "--install":
            install = True
        elif arg == "--port":
            if not (value or "").isdigit() or not 1 <= int(value) <= 65535:
                fail(f"invalid port {value!r}")
            port = int(value)
        elif arg == "--name":
            name = value or ""
        elif arg in ("-h", "--help"):
            print(__doc__)
            sys.exit(0)
        else:
            fail(f"unknown argument {argv[i]!r}")
        i += 1
    return token, install, port, name


def main(argv: list[str]) -> int:
    if sys.version_info < (3, 10):
        fail(f"Python 3.10+ is required (found {platform.python_version()})")
    token, install, port, name = parse_args(argv)
    if not token:
        fail("a pairing token is required: pass --token <token> from the controller HUD")
    if not CONTROLLER_URL.startswith("http"):
        fail("this script must be downloaded from the controller; it has no controller address")
    check_controller(CONTROLLER_URL)
    download_worker()
    python = ensure_environment()
    extra = ["--token", token, *(["--port", str(port)] if port else []), *(["--name", name] if name else [])]
    command = [str(python), str(WORKER_FILE), *extra]
    if install:
        install_service(command)
        return 0
    say(f"starting worker in the foreground with {python}")
    if os.name == "nt":
        return subprocess.call(command)
    os.execv(str(python), command)  # replace this process so Ctrl+C reaches the daemon
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
