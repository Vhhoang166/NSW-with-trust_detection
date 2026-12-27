"""Export the single Week 6 report from its LaTeX source; no experiment is run.

Uses the app's bundled Tectonic, or tectonic on PATH. The former ReportLab
exporter and PDF are preserved under document/revisions/2026-11-04/before_latex/.
"""
from pathlib import Path
import argparse
import shutil
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT/'document/Week6_Main_Report_LaTeX'
OUTPUT=ROOT/'document/Week6_Meeting_Brief.pdf'


def build(engine=None,allow_downloads=False):
    bundled=Path('/Applications/ChatGPT.app/Contents/Resources/tectonic/tectonic')
    executable=engine or (str(bundled) if bundled.is_file() else shutil.which('tectonic'))
    if not executable:
        raise SystemExit('Tectonic was not found. Pass --engine /path/to/tectonic.')
    with tempfile.TemporaryDirectory(prefix='week6-latex-export-') as folder:
        args=[executable,'-X','compile','--outdir',folder,'--outfmt','pdf','--untrusted']
        if not allow_downloads:args.append('--only-cached')
        args.append('main.tex')
        subprocess.run(args,cwd=PROJECT,check=True)
        shutil.copy2(Path(folder)/'main.pdf',OUTPUT)
    print(OUTPUT)
    return OUTPUT


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--engine',help='optional path to the Tectonic executable')
    p.add_argument('--allow-downloads',action='store_true',help='allow standard TeX resources missing from the local cache')
    a=p.parse_args();build(a.engine,a.allow_downloads)
