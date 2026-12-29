"""Open a PYNQ overlay, programming the PL only if it is not already running it.

Used by FpgaLowLevelClient and FpgaDeployClient. The PL cannot tell which .xsa
it runs (several of ours even share one .hwh), so every flash made here leaves a
stamp in /run. The flash is skipped only if ALL of these hold:

  * the stamp exists           (/run is cleared on reboot, like the PL)
  * same file CONTENTS         (sha256, so an .xsa rebuilt under the same name
                                is flashed again, and a renamed copy is not)
  * PYNQ's own state file is unchanged since (PYNQ rewrites it on every
    download, so a notebook or script that loaded another overlay is noticed)
  * the FPGA manager reports "operating"

Anything missing or unreadable means: flash. Not detectable: a PL programmed
behind PYNQ's back (Vivado / JTAG); use force_download=True after that.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

STAMP_PATH = Path("/run/rip_pl_bitstream.json")
FPGA_STATE_PATH = Path("/sys/class/fpga_manager/fpga0/state")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _pynq_state() -> dict[str, str]:
    """Raw contents of PYNQ's global state file(s), {} if there are none.

    Read raw on purpose: PYNQ 3.0's load_global_state() recomputes the bitstream
    hash from the file on disk now, not from the one that was downloaded.
    """
    import pynq

    folder = Path(pynq.__file__).parent / "pl_server"
    return {p.name: p.read_text() for p in sorted(folder.glob("global_pl_state*.json"))}


def _reason_to_flash(sha256: str) -> str | None:
    """Why the PL must be programmed; None if it already runs this bitstream."""
    try:
        stamp = json.loads(STAMP_PATH.read_text())
        if stamp["sha256"] != sha256:
            return f"PL runs {stamp['name']}, or an older build of this file"
        if not stamp["pynq_state"] or stamp["pynq_state"] != _pynq_state():
            return "another program has loaded an overlay since"
        state = FPGA_STATE_PATH.read_text().strip()
        if state != "operating":
            return f"FPGA manager state is '{state}'"
    except FileNotFoundError as e:
        return f"no record of a loaded bitstream ({e.filename})"
    except (OSError, ValueError, KeyError, TypeError) as e:
        return f"cannot check the loaded bitstream ({e!r})"
    return None


def _write_stamp(bit_path: Path, sha256: str) -> None:
    """Record the flash. Failing to only costs a flash next time."""
    tmp = STAMP_PATH.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(
            {"name": bit_path.name, "sha256": sha256, "pynq_state": _pynq_state()}))
        os.replace(tmp, STAMP_PATH)
    except OSError as e:
        print(f"  [warn] could not record the loaded bitstream ({e}); "
              "the next start will program the PL again")


def open_overlay(bit_path: Path, download: bool = True, force_download: bool = False):
    """Return (overlay, reused).

    download       : program the PL unless it already runs this bitstream;
                     False never programs it (the caller vouches for the PL)
    force_download : program the PL without checking
    reused         : the check found the bitstream running and skipped the
                     flash, so PL registers, encoder zeros and uploaded weights
                     are those of the previous run
    """
    from pynq import Overlay

    if not download and not force_download:
        print(f"Opening FPGA overlay {bit_path.name} without programming or checking (download=False)")
        return Overlay(str(bit_path), download=False), False

    sha256 = _file_sha256(bit_path)
    reason = "forced" if force_download else _reason_to_flash(sha256)
    if reason is None:
        print(f"FPGA already runs {bit_path.name}; not programming it again")
        return Overlay(str(bit_path), download=False), True

    print(f"Programming FPGA overlay from: {bit_path.name} ({reason})")
    # Drop the old stamp first: a failed or interrupted flash must not match.
    STAMP_PATH.unlink(missing_ok=True)
    ol = Overlay(str(bit_path), download=True)
    _write_stamp(bit_path, sha256)
    return ol, False
