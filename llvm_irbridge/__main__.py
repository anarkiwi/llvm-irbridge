"""Print a toolchain manifest or run a compiler using its native streams."""

import argparse
import json
import os
import subprocess
import sys

from .passes import inventory
from .tools import Toolchain


def main(argv=None):
    parser = argparse.ArgumentParser(prog="irbridge", description=__doc__)
    parser.add_argument("action", choices=("resolve", "run", "inventory"))
    parser.add_argument("--major", type=int)
    parser.add_argument("--directory")
    parser.add_argument("--tool", action="append", default=[])
    parser.add_argument("--plugin", action="append", default=[])
    parser.add_argument("--plugin-env", action="append", default=[])
    args = list(sys.argv[1:] if argv is None else argv)
    split = args.index("--") if "--" in args else len(args)
    opts = parser.parse_args(args[:split])
    command = args[split + 1 :]
    if bool(command) != (opts.action == "run"):
        parser.error("only run takes a command after --")
    for key in opts.plugin_env:
        if not os.environ.get(key):
            parser.error(f"missing plugin variable {key}")
        opts.plugin.append(os.environ[key])
    tools = opts.tool or command[:1] or ["mlir-opt"]
    try:
        chain = Toolchain.resolve(
            tools, major=opts.major, directory=opts.directory, plugins=opts.plugin
        )
        if opts.action == "inventory":
            print(
                json.dumps(
                    {name: inventory(chain, name) for name in tools}, default=sorted, sort_keys=True
                )
            )
            return 0
        if command:
            if command[0] not in chain.tools:
                parser.error(f"unresolved command {command[0]}")
            return subprocess.call(chain.command(*command))
        print(json.dumps(chain.manifest(), sort_keys=True))
    except subprocess.CalledProcessError as exc:
        parser.error(exc.stderr or str(exc))
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
