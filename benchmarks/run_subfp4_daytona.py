"""
Daytona Spot Runner for SubFP4 (`subfp4/`).
Strict Operational Rules:
  - Sandbox name prefix: `sf4-*`
  - `auto_stop_interval=15`, `ephemeral=True`, `auto_delete_interval=0`
  - Mount optional persistent cache volume at `/cache` (via `SUBFP4_DAYTONA_VOLUME`)
  - ALWAYS delete ONLY the sandbox UUID created by this invocation in `finally:`!
  - Uses `nvcr.io/nvidia/pytorch:26.02-py3`, supports `--gpu RTX_5090` or `--gpu B300`.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import tarfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

BENCH_DIR = Path(__file__).resolve().parent
SUBFP4_ROOT = BENCH_DIR.parent
REPO_ROOT = SUBFP4_ROOT.parent
VOLUME_NAME = os.getenv("SUBFP4_DAYTONA_VOLUME", "subfp4-cache")
DEFAULT_IMAGE = "nvcr.io/nvidia/pytorch:26.02-py3"


def _load_env_file(env_file: str | None = None) -> None:
    target = (env_file or os.getenv("SUBFP4_ENV_FILE") or "").strip()
    if target:
        p = Path(target)
        if not p.is_file():
            raise RuntimeError(f"Configured env file not found: {p}")
        load_dotenv(p, override=False)
    elif (Path.cwd() / ".env").is_file():
        load_dotenv(Path.cwd() / ".env", override=False)


def make_client(env_file: str | None = None):
    _load_env_file(env_file)
    from daytona import Daytona, DaytonaConfig

    api_key = os.getenv("DAYTONA_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("DAYTONA_API_KEY missing (set DAYTONA_API_KEY in environment or pass --env-file)")
    kwargs = {"api_key": api_key}
    if os.getenv("DAYTONA_API_URL"):
        kwargs["api_url"] = os.getenv("DAYTONA_API_URL")
    if os.getenv("DAYTONA_TARGET"):
        kwargs["target"] = os.getenv("DAYTONA_TARGET")
    return Daytona(DaytonaConfig(**kwargs))


def pack_subfp4_bundle() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for p in sorted(SUBFP4_ROOT.rglob("*")):
            if p.is_dir():
                continue
            rel = p.relative_to(SUBFP4_ROOT)
            if any(part in ("results", "logs", "__pycache__", ".git", "build", "assets", "*.egg-info") for part in rel.parts):
                continue
            if rel.suffix in (".png", ".so", ".o", ".pyc"):
                continue
            tar.add(p, arcname=rel.as_posix())
        hw_prof = REPO_ROOT / "experiments" / "roofline_ttt" / "hw_profiler.py"
        if hw_prof.exists():
            tar.add(hw_prof, arcname="benchmarks/hw_profiler.py")
    return buf.getvalue()


def exec_sync(sandbox, cmd: str, cwd: str = "/workspace", timeout: int = 1800) -> str:
    print(f"$ {cmd}", flush=True)
    res = sandbox.process.exec(cmd, cwd=cwd, timeout=timeout)
    out = getattr(res, "result", "") or ""
    rc = getattr(res, "exit_code", 0)
    if out:
        print(out.rstrip(), flush=True)
    if rc not in (0, None):
        raise RuntimeError(f"Sandbox command failed (rc={rc}): {cmd}")
    return out


def exec_long(sandbox, cmd: str, cwd: str = "/workspace", timeout: int = 7200, poll_interval: float = 8.0) -> None:
    print(f"$ {cmd} [detached+stream]", flush=True)
    script_body = f"#!/usr/bin/env bash\nset -o pipefail\ncd {cwd}\n{cmd}\necho $? > /tmp/sf4_run.rc\n"
    poll_script = (
        "import os, sys\n"
        "off = int(sys.argv[1])\n"
        "p = '/tmp/sf4_run.log'\n"
        "data = b''\n"
        "if os.path.exists(p):\n"
        "    with open(p, 'rb') as f:\n"
        "        f.seek(off)\n"
        "        data = f.read(65536)\n"
        "rc = open('/tmp/sf4_run.rc').read().strip() if os.path.exists('/tmp/sf4_run.rc') else ''\n"
        "sys.stdout.write(f'__META__={len(data)}:{rc}\\n')\n"
        "sys.stdout.flush()\n"
        "sys.stdout.buffer.write(data)\n"
        "sys.stdout.buffer.flush()\n"
    )
    sandbox.fs.upload_file(script_body.encode("utf-8"), "/tmp/sf4_run.sh")
    sandbox.fs.upload_file(poll_script.encode("utf-8"), "/tmp/sf4_poll.py")
    launcher = (
        "rm -f /tmp/sf4_run.log /tmp/sf4_run.rc && chmod +x /tmp/sf4_run.sh && "
        "python3 -c \"import subprocess; f=open('/tmp/sf4_run.log','wb'); "
        "subprocess.Popen(['/tmp/sf4_run.sh'], stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, "
        "start_new_session=True, close_fds=True)\""
    )
    exec_sync(sandbox, launcher, cwd=cwd, timeout=60)

    deadline = time.monotonic() + timeout
    byte_offset = 0
    consec_errors = 0
    while True:
        time.sleep(poll_interval)
        try:
            res = sandbox.process.exec(f"python3 /tmp/sf4_poll.py {byte_offset}", cwd="/tmp", timeout=60)
            consec_errors = 0
        except Exception as exc:
            consec_errors += 1
            print(f"[Daytona poll retry {consec_errors}/8] {exc}", flush=True)
            if consec_errors >= 8:
                raise
            continue
        raw = getattr(res, "result", "") or ""
        nl = raw.find("\n")
        header = raw[:nl] if nl != -1 else raw
        chunk = raw[nl + 1 :] if nl != -1 else ""
        rc_str = ""
        if header.startswith("__META__="):
            parts = header[len("__META__=") :].split(":", 1)
            if parts[0].isdigit():
                byte_offset += int(parts[0])
            if len(parts) > 1:
                rc_str = parts[1].strip()
        if chunk:
            print(chunk, end="", flush=True)
        if rc_str != "" and (not chunk):
            rc = int(rc_str) if rc_str.lstrip("-").isdigit() else 1
            if rc != 0:
                raise RuntimeError(f"Sandbox long command failed (rc={rc}): {cmd}")
            return
        if time.monotonic() > deadline:
            raise TimeoutError(f"Sandbox long command exceeded {timeout}s")


def audit_sf4_sandboxes() -> dict:
    """List any remaining sf4-* sandboxes across v0 and v2 (NEVER touches other prefixes!)."""
    out = {"v0": [], "v2": []}
    with make_client() as client:
        for ver in ("v0", "v2"):
            api = getattr(client, ver, None)
            if api is None:
                continue
            try:
                res = api.list()
                items = getattr(res, "items", res)
                for sb in items:
                    name = getattr(sb, "name", "") or ""
                    if name.startswith("sf4-"):
                        out[ver].append({
                            "id": getattr(sb, "id", ""),
                            "name": name,
                            "state": str(getattr(sb, "state", "")),
                        })
            except Exception as exc:
                out[ver].append({"error": str(exc)})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="run", help="Short run tag appended after sf4-")
    ap.add_argument("--gpu", default="RTX_5090", choices=["RTX_5090", "B300", "B200"])
    ap.add_argument("--cmd", default="", help="Command to run inside /workspace")
    ap.add_argument("--download", action="append", default=[], help="RemoteFile:LocalRelPath pairs")
    ap.add_argument("--ttl", type=int, default=60)
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--on-demand-fallback", action="store_true")
    ap.add_argument("--env-file", default=None, help="Optional .env file with DAYTONA_API_KEY / HF_TOKEN")
    ap.add_argument("--audit-only", action="store_true")
    args = ap.parse_args()

    if args.audit_only:
        _load_env_file(args.env_file)
        print(json.dumps(audit_sf4_sandboxes(), indent=2))
        return 0

    if not args.cmd:
        raise SystemExit("--cmd is required unless --audit-only is set")

    from daytona import v0

    _load_env_file(args.env_file)
    run_id = f"sf4-{args.tag}-{datetime.now(timezone.utc).strftime('%H%M')}-{uuid.uuid4().hex[:4]}"
    t0 = time.monotonic()

    bundle_bytes = pack_subfp4_bundle()
    print(f"[Bundle] Packed subfp4/: {len(bundle_bytes)/1024:.1f} KB", flush=True)

    with make_client(args.env_file) as client:
        vol = client.v0.volume.get(VOLUME_NAME, create=False)
        print(f"[Daytona] Volume ready: {VOLUME_NAME} ({vol.id})", flush=True)

        env_vars = {
            "PYTHONUNBUFFERED": "1",
            "HF_HOME": "/tmp/hf",
            "PIP_CACHE_DIR": "/tmp/pip",
            "TORCH_EXTENSIONS_DIR": "/tmp/torch_ext",
            "TRITON_CACHE_DIR": "/tmp/triton_cache",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HUB_DISABLE_XET": "1",
        }
        if os.getenv("HF_TOKEN"):
            env_vars["HF_TOKEN"] = os.getenv("HF_TOKEN")

        if args.gpu == "RTX_5090":
            attempts = [("RTX_5090", 1, True), ("RTX_5090", 1, True), ("RTX_5090", 1, False)]
            cpu_n, mem_gb, disk_gb = 12, 64, 120
        elif args.gpu == "B300":
            attempts = [("B300", 1, True), ("B300", 1, True), ("B300", 1, True)]
            if args.on_demand_fallback:
                attempts.append(("B300", 1, False))
            cpu_n, mem_gb, disk_gb = 16, 96, 160
        else:
            attempts = [("B200", 1, True), ("B200", 1, True)]
            if args.on_demand_fallback:
                attempts.append(("B200", 1, False))
            cpu_n, mem_gb, disk_gb = 16, 96, 160

        sandbox = None
        last_exc = None
        for idx, (gt, gc_n, sp) in enumerate(attempts):
            cand_sb = None
            try:
                sb_name = f"{run_id[:28]}-a{idx+1}"
                params = v0.CreateSandboxFromImageParams(
                    image=DEFAULT_IMAGE,
                    name=sb_name,
                    env_vars=env_vars,
                    labels={"project": "subfp4", "run": run_id},
                    resources=v0.Resources(
                        cpu=cpu_n, memory=mem_gb, disk=disk_gb, gpu=gc_n,
                        gpu_type=[getattr(v0.GpuType, gt)],
                    ),
                    volumes=[v0.VolumeMount(volume_id=vol.id, mount_path="/cache")],
                    spot=sp,
                    ephemeral=True,
                    auto_stop_interval=15,
                    auto_delete_interval=0,
                    ttl_minutes=args.ttl,
                )
                print(f"[Daytona] Provisioning {sb_name}: {gc_n}x {gt} spot={sp}...", flush=True)
                cand_sb = client.v0.create(params, timeout=600)
                print(f"[Daytona] Sandbox READY: {cand_sb.id} ({sb_name}, {gc_n}x {gt}, spot={sp})", flush=True)
                sandbox = cand_sb
                break
            except Exception as exc:
                last_exc = exc
                print(f"[Daytona] Provision failed: {exc}", flush=True)
                if cand_sb is not None:
                    try:
                        cand_sb.delete()
                    except Exception:
                        pass
                m_id = re.search(r"Sandbox\s+([0-9a-f-]{36})\s+was created", str(exc))
                if m_id:
                    try:
                        client.v0.get(m_id.group(1)).delete()
                    except Exception:
                        pass
                time.sleep(3)
        if sandbox is None:
            raise last_exc

        results_dir = SUBFP4_ROOT / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        try:
            exec_sync(
                sandbox,
                "mkdir -p /workspace /tmp/hf /tmp/pip /tmp/torch_ext /tmp/triton_cache && "
                "nvidia-smi --query-gpu=index,name,driver_version,memory.total,clocks.max.sm,clocks.max.mem --format=csv",
                cwd="/tmp", timeout=120,
            )
            sandbox.fs.upload_file(bundle_bytes, "/tmp/sf4_bundle.tar.gz")
            exec_sync(sandbox, "tar -xzf /tmp/sf4_bundle.tar.gz -C /workspace", cwd="/workspace", timeout=60)

            exec_long(sandbox, args.cmd, cwd="/workspace", timeout=args.timeout)

            for spec in args.download:
                if ":" in spec:
                    remote_path, local_rel = spec.split(":", 1)
                else:
                    remote_path = spec
                    local_rel = Path(spec).name
                try:
                    raw = sandbox.fs.download_file(remote_path)
                    dst = results_dir / local_rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(raw)
                    print(f"[Daytona] Downloaded {remote_path} -> {dst} ({len(raw):,} bytes)", flush=True)
                except Exception as exc:
                    print(f"[Daytona] Download warning for {remote_path}: {exc}", flush=True)
        finally:
            el = (time.monotonic() - t0) / 60.0
            print(f"[Daytona] Deleting our sandbox {sandbox.id} (elapsed={el:.2f}m)...", flush=True)
            try:
                sandbox.delete()
                print(f"[Daytona] Sandbox {sandbox.id} DELETED cleanly.", flush=True)
            except Exception as exc:
                print(f"[Daytona] Delete warning for {sandbox.id}: {exc}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
