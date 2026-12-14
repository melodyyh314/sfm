#!/usr/bin/env python3
"""Build a separate OpenMVG geometric-filter binary with fixed-threshold F-RANSAC."""
from pathlib import Path
import shlex
import subprocess
from logging_utils import install_log

install_log("fixed_filter_build.log")
root = Path(__file__).resolve().parent.parent
build = root / "build/openmvg"
source = root / "third_party/openMVG/src"
overlay = root / "scripts/fixed_filter"
target = build / "software/SfM/CMakeFiles/openMVG_main_GeometricFilter.dir"
out_obj = root / "build/fixed_filter.o"
out_bin = root / "build/fixed_filter"

flags = (target / "flags.make").read_text().splitlines()
args = []
for key in ("CXX_DEFINES", "CXX_INCLUDES", "CXX_FLAGS"):
    args += shlex.split(next(line.split("=", 1)[1] for line in flags if line.startswith(key + " =")))
compile_command = ["g++", f"-I{overlay}", *args, "-c",
                   str(source / "software/SfM/main_GeometricFilter.cpp"), "-o", str(out_obj)]
print("PLAN:", shlex.join(compile_command), flush=True)
subprocess.run(compile_command, check=True)

link_command = shlex.split((target / "link.txt").read_text())
link_command = [str(out_obj) if arg.endswith("main_GeometricFilter.cpp.o") else arg
                for arg in link_command]
link_command[link_command.index("-o") + 1] = str(out_bin)
print("PLAN:", shlex.join(link_command), flush=True)
subprocess.run(link_command, cwd=build / "software/SfM", check=True)
print("BUILT:", out_bin)
