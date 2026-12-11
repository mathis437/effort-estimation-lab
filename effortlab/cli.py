from __future__ import annotations

import argparse
import json

from . import data, protocol


def main(argv=None):
    p = argparse.ArgumentParser(prog="effortlab")
    s = p.add_subparsers(dest="cmd", required=True)
    for c in ("fetch", "tune", "freeze", "reproduce"):
        s.add_parser(c)
    x = s.add_parser("evaluate-frozen")
    x.add_argument("--allow-repeat", action="store_true")
    a = p.parse_args(argv)
    if a.cmd == "fetch":
        print([str(p) for p in data.fetch()])
    elif a.cmd == "tune":
        print(json.dumps({k: v for k, v in protocol.tune().items() if k != "datasets"}, indent=1))
    elif a.cmd == "freeze":
        print(json.dumps(protocol.freeze(), indent=2))
    elif a.cmd == "evaluate-frozen":
        print(json.dumps(protocol.evaluate_frozen(a.allow_repeat)["decisions"], indent=1))
    elif a.cmd == "reproduce":
        ok = protocol.reproduce()
        print("identical to the committed report" if ok else "MISMATCH with the committed report")
        raise SystemExit(0 if ok else 1)
