"""Build an isolated single-GPU NVFP4 Basalt binary from Release build objects."""

import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path

root = Path.cwd()
build = root / "build"
src = root / "src/models/qwen4exp/prefill"
revision = "03718b9a0848be2d71a2899b89dfb80c096b8758"
if subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() != revision:
    raise SystemExit(f"Expected Basalt revision {revision}")
scratch = tempfile.TemporaryDirectory(dir=build)
out = Path(scratch.name)
for path in [*src.glob("*.hpp"), src / "layout.cpp", src / "routing.cpp"]:
    shutil.copyfile(path, out / path.name)


def edit(name, old, new):
    p = out / name
    s = p.read_text()
    if s.count(old) != 1:
        raise ValueError(f"Unexpected source in {name}: {old}")
    p.write_text(s.replace(old, new))


# Dispatch and scratch sizing must change together. Leave the peer threshold alone.
edit("layout.hpp", "FP4_MIN_TOKENS = 1024", "FP4_MIN_TOKENS = 256")
edit(
    "layout.cpp",
    "g_stream_all_min = tokens;",
    "g_stream_all_min = tokens == kStreamAllMinDefault ? 256 : tokens;",
)
flags = (build / "CMakeFiles/model_qwen4exp_prefill.dir/flags.make").read_text()
args = [
    x
    for line in flags.splitlines()
    if line.startswith("CXX_")
    for x in shlex.split(line.split(" = ", 1)[1])
]
# routing.cpp instantiates Experts, layout.cpp owns scratch dimensions and global policy.
objs = []
cxx = shutil.which("c++") or "c++"
for stem in ("layout", "routing"):
    obj = str(out / (stem + ".o"))
    subprocess.run(
        [cxx, *args, "-c", str(out / (stem + ".cpp")), "-o", obj], check=True
    )
    objs.append(obj)
link = shlex.split((build / "CMakeFiles/basalt.dir/link.txt").read_text())
i = link.index("-o")
link[i + 1] = str(root / "bin/basalt-skydrift")
link[i:i] = objs
subprocess.run(link, cwd=build, check=True)
scratch.cleanup()
