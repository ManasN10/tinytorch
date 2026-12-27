"""Records the computer, compiler and flags that a benchmark ran with."""

import json
import platform
import re
import subprocess
import sys
from pathlib import Path

import tinytorch as tt


def output(*command: str) -> str:
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()


def processor() -> str:
    if platform.system() == "Darwin":
        return output("sysctl", "-n", "machdep.cpu.brand_string")
    found = re.search(r"model name\s*: (.*)", Path("/proc/cpuinfo").read_text())
    return found[1] if found else platform.machine()


def main() -> None:
    commands = json.loads(Path("build/compile_commands.json").read_text())
    simd = next(c for c in commands if c["file"].endswith("matmul/simd.cpp"))
    compiler = simd["command"].split()[0]
    flags = re.findall(r"\s(-O\d|-march=\S+|-std=\S+|-D\w+)", simd["command"])
    context = {
        "processor": processor(),
        "system": f"{platform.system()} {platform.machine()}",
        "compiler": output(compiler, "--version").splitlines()[0],
        "flags": " ".join(flags),
        "threads": tt.get_num_threads(),
        "note": f", {sys.argv[1]}" if len(sys.argv) > 1 else "",
    }
    Path("results/bench_context.json").write_text(json.dumps(context, indent=2) + "\n")
    print(json.dumps(context, indent=2))


if __name__ == "__main__":
    main()
