import os
import runpy
import sys

from tracka import common

VRAM_FRACTION = float(os.environ.get("TRACKA_VRAM_FRACTION", "0.8"))


def main():
    common.VRAM_FRACTION = VRAM_FRACTION
    module = sys.argv[1]
    sys.argv = [module] + sys.argv[2:]
    runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
