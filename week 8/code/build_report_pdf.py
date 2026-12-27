"""Export the saved Week 8 LaTeX report without rerunning the experiment."""

import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]


def build(engine):
    bundled = Path("/Applications/ChatGPT.app/Contents/Resources/tectonic/tectonic")
    executable = engine or (str(bundled) if bundled.is_file() else shutil.which("tectonic"))
    if not executable:
        raise SystemExit("Install Tectonic or pass --engine /path/to/tectonic.")
    document = ROOT/"document"
    with tempfile.TemporaryDirectory(prefix="week8-pdf-") as temp:
        subprocess.run([executable, "-X", "compile", "--outdir", temp, "--outfmt", "pdf",
                        "--only-cached", "--untrusted", "main.tex"],
                       cwd=document/"Week8_Main_Report_LaTeX", check=True)
        shutil.copyfile(Path(temp)/"main.pdf", document/"Week8_Main_Report.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine")
    build(parser.parse_args().engine)
