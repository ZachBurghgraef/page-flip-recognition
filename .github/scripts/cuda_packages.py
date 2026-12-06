"""Read uv.lock and list the CUDA-only packages CI swaps for CPU builds.

--exclude    names of every package to skip in `uv sync` (torch family + GPU deps)
--cpu-pins   `name==version` for torch, torchvision and torchaudio, with the
             local `+cu126` tag stripped so they resolve on the CPU index
"""

import re
import sys
import tomllib
from pathlib import Path

TORCH_FAMILY = ("torch", "torchvision", "torchaudio")
GPU_ONLY = re.compile(r"^(triton|nvidia-.*|cuda-.*)$")

lock = tomllib.loads((Path(__file__).parents[2] / "uv.lock").read_text())
packages = {p["name"]: p["version"] for p in lock["package"]}

mode = sys.argv[1] if len(sys.argv) > 1 else ""
if mode == "--exclude":
    names = [n for n in packages if n in TORCH_FAMILY or GPU_ONLY.match(n)]
elif mode == "--cpu-pins":
    names = [f"{n}=={packages[n].split('+')[0]}" for n in TORCH_FAMILY]
else:
    sys.exit(__doc__)
print(" ".join(sorted(names)))
