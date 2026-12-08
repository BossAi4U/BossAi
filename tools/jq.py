#!/usr/bin/env python3
"""
Minimal JSON reader for the bash scripts, so they need no jq dependency.

  python3 tools/jq.py '<json>' '<expression using d>'
  python3 tools/jq.py --config-hostport

Prints nothing and exits 0 on any error: a status script must never crash
because one field was missing.
Build By Ali Raja
"""
import json
import sys


def main() -> int:
    if len(sys.argv) >= 2 and sys.argv[1] == "--config-hostport":
        try:
            sys.path.insert(0, ".")
            from app.config import load_settings

            s = load_settings()
            print(s.server.host, s.server.port)
        except Exception:
            pass
        return 0

    if len(sys.argv) < 3:
        return 0
    try:
        d = json.loads(sys.argv[1])
        # Everything goes in GLOBALS, not locals. A generator expression gets
        # its own scope that can only see globals, so `... if isinstance(v, bool)`
        # raises NameError when isinstance is passed as a local. That bug makes
        # the expression silently return nothing, which is how a status screen
        # ends up with a mysteriously empty section.
        env = {
            "__builtins__": {},
            "d": d, "len": len, "sorted": sorted, "round": round, "str": str,
            "int": int, "float": float, "bool": bool, "isinstance": isinstance,
            "list": list, "dict": dict, "any": any, "all": all, "sum": sum,
            "max": max, "min": min, "enumerate": enumerate, "zip": zip,
            "repr": repr, "abs": abs, "reversed": reversed,
        }
        out = eval(sys.argv[2], env)  # noqa: S307
        if out is not None:
            print(out)
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
