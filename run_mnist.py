"""Use the agent's three tools by hand (for testing). Snapshots go to runs/manual/.

  python run_mnist.py eval [--samples 0 17] [--misclassified 2] [--activations]
  python run_mnist.py read all
  python run_mnist.py read fc2.weight --index "3, 0:10"
  python run_mnist.py write --edits '[{"param": "fc2.bias", "index": "0", "values": 0.5}]'
  python run_mnist.py write --restore 0
"""
import argparse
import json
import sys

from mnist_exp.model import ROOT
from mnist_exp.tools import ToolError, Workspace


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--samples", type=int, nargs="*", default=[])
    e.add_argument("--misclassified", type=int, default=0)
    e.add_argument("--activations", action="store_true")
    r = sub.add_parser("read")
    r.add_argument("param")
    r.add_argument("--index")
    w = sub.add_parser("write")
    g = w.add_mutually_exclusive_group(required=True)
    g.add_argument("--edits", help="JSON list of {param, index, values}")
    g.add_argument("--restore", type=int, metavar="VERSION")
    args = p.parse_args()

    ws = Workspace(ROOT / "runs" / "manual")
    try:
        if args.cmd == "eval":
            print(ws.eval(args.samples, args.misclassified, args.activations))
        elif args.cmd == "read":
            print(ws.read(args.param, args.index))
        elif args.restore is not None:
            print(ws.write("restore", version=args.restore))
        else:
            print(ws.write("set", edits=json.loads(args.edits)))
    except ToolError as err:
        sys.exit(f"error: {err}")


if __name__ == "__main__":
    main()
