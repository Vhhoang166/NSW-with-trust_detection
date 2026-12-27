"""Export the saved Week 7 main.tex; no simulation, inference or source rewrite."""
from pathlib import Path
import argparse
import shutil
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[1]


def build(engine=None,allow_downloads=False):
    bundled=Path('/Applications/ChatGPT.app/Contents/Resources/tectonic/tectonic')
    executable=engine or (str(bundled) if bundled.is_file() else shutil.which('tectonic'))
    if not executable:raise SystemExit('Pass --engine /path/to/tectonic')
    with tempfile.TemporaryDirectory(prefix='week7-pdf-') as folder:
        cmd=[executable,'-X','compile','--outdir',folder,'--outfmt','pdf','--untrusted']
        if not allow_downloads:cmd.append('--only-cached')
        subprocess.run(cmd+['main.tex'],cwd=ROOT/'document/Week7_Main_Report_LaTeX',check=True)
        output=ROOT/'document/Week7_Main_Report.pdf'
        shutil.copy2(Path(folder)/'main.pdf',output)
    print(output)
    return output


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--engine');p.add_argument('--allow-downloads',action='store_true')
    a=p.parse_args();build(a.engine,a.allow_downloads)
