"""Export the Week 10 LaTeX report without rerunning the experiment."""

import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]


def build(engine):
    candidates = [Path.home()/".cache/codex-runtimes/codex-primary-runtime/dependencies/native/tectonic/tectonic",
                  Path("/Applications/ChatGPT.app/Contents/Resources/tectonic/tectonic")]
    bundled = next((str(path) for path in candidates if path.is_file()), None)
    executable = engine or shutil.which("tectonic") or bundled
    if not executable:
        raise SystemExit("Install Tectonic or pass --engine /path/to/tectonic.")
    document = ROOT/"document"
    with tempfile.TemporaryDirectory(prefix="week10-pdf-") as temp:
        subprocess.run([executable, "-X", "compile", "--outdir", temp, "--outfmt", "pdf",
                        "--untrusted", "main.tex"],
                       cwd=document/"Week10_Main_Report_LaTeX", check=True)
        shutil.copyfile(Path(temp)/"main.pdf", document/"Week10_Main_Report.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine")
    build(parser.parse_args().engine)
