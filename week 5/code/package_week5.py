"""Create a self-contained Week 5 ZIP without rerunning an experiment."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def package(root, destination):
    root, destination = Path(root).resolve(), Path(destination).resolve()
    excluded = {'package_manifest.json','visualization/rate_estimation/validation.json'}
    files = [p for p in sorted(root.rglob('*')) if p.is_file()
        and not any(part in {'__pycache__','.venv','.git'} for part in p.relative_to(root).parts)
        and p.name != '.DS_Store' and p.suffix not in {'.zip','.pyc'}
        and p.relative_to(root).as_posix() not in excluded]
    manifest = {'schema':1,'scope':'Week 5 only; no sibling folders required',
        'excluded_regenerable_files':sorted(excluded),
        'integrity_note':'Checksums detect file changes; they do not provide external authentication.',
        'files_sha256':{p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    manifest_path = root/'package_manifest.json'
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    destination.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(destination,'w',zipfile.ZIP_DEFLATED) as archive:
        for p in files+[manifest_path]:
            archive.write(p,'week 5/'+p.relative_to(root).as_posix())
    print(json.dumps({'zip':str(destination),'hashed_files':len(files),'bytes':destination.stat().st_size}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination',type=Path,default=ROOT/'document/Week5_Standalone_Reviewed.zip')
    package(ROOT,parser.parse_args().destination)
