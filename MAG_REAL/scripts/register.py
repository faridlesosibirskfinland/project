"""Fingerprint only exact, operator-provided supplemental source filenames."""

from pathlib import Path
import sys, uuid, datetime, os

sys.path.insert(0, str(Path(__file__).resolve().parent))
from boot import home, verify, sha, now, read, HERE, need


def main():
    root = home()
    (root / "logs").mkdir(exist_ok=True)
    label = (
        "register_"
        + datetime.datetime.now().strftime("%Y%m%d_%H%M%S_")
        + uuid.uuid4().hex[:8]
        + ".log"
    )
    rc = 1
    with (root / "logs" / label).open("x", encoding="utf-8") as fp:

        def say(*vals):
            print(*vals, flush=True)
            print(*vals, file=fp, flush=True)

        say("TASK=REGISTER_INPUTS", "START=" + now(), "LOG=logs/" + label)
        try:
            verify(root)
            sys.path.insert(0, str(root / "MAG_Handoff/app"))
            from mag_lock import lock_nowait

            names = read(HERE / "names.json")
            with (root / "logs/.mag_data.lock").open("a+b") as handle:
                lock_nowait(handle)
                count = 0
                bad = 0
                for p, items in names.items():
                    folder = root / "data/manual" / p
                    folder.mkdir(parents=True, exist_ok=True)
                    paths = [folder / n for n in items if (folder / n).is_file()]
                    if not paths:
                        continue
                    try:
                        need(
                            all(
                                not f.is_symlink() and f.stat().st_size > 0
                                for f in paths
                            ),
                            "BAD_SOURCE",
                        )
                        man = folder / "SHA256SUMS"
                        lines = (
                            man.read_text(encoding="utf-8-sig").splitlines()
                            if man.exists()
                            else []
                        )
                        records = {l[66:]: l[:64] for l in lines if l.strip()}
                        more = []
                        for f in paths:
                            say("HASH", p, f.name)
                            h = sha(f)
                            if f.name in records:
                                need(records[f.name] == h, "CONFLICT " + f.name)
                            else:
                                more.append(h + "  " + f.name)
                        if more:
                            tmp = folder.parent / (".checks_" + uuid.uuid4().hex)
                            with tmp.open("x", encoding="utf-8", newline="\n") as dst:
                                dst.write("\n".join(lines + more) + "\n")
                                dst.flush()
                                os.fsync(dst.fileno())
                            os.replace(tmp, man)
                        count += len(paths)
                        say("REGISTERED", p, len(paths))
                    except Exception as e:
                        bad += 1
                        say(
                            "FAILED",
                            p,
                            type(e).__name__,
                            str(e)[:90] if isinstance(e, RuntimeError) else "",
                        )
                say("TOTAL", count, "ERRORS", bad)
                rc = 0 if count and not bad else 2
        except Exception as e:
            say("FAILED", type(e).__name__, getattr(e, "errno", ""))
        finally:
            say(
                "END=" + now(),
                "STATUS=" + {0: "PASS", 1: "ERROR", 2: "PARTIAL"}[rc],
                "EXIT=" + str(rc),
            )
    return rc


if __name__ == "__main__":
    sys.exit(main())
