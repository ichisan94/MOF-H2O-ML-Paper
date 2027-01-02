"""Verify the release and copy the study into a separate run directory."""
import argparse, csv, hashlib, shutil
from pathlib import Path

root = Path(__file__).resolve().parents[1]

def verify():
    count = 0
    for line in (root / '04_Analysis_Files/SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
        expected, name = line.split('  ', 1)
        path = root / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise SystemExit('Checksum mismatch for ' + name)
        count += 1
    print('Verified', count, 'files.')

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--verify-only', action='store_true', help='Check the extracted files without copying them.')
    ap.add_argument('--output', type=Path, default=root/'workspace', help='New working directory.')
    args = ap.parse_args()
    verify()
    if args.verify_only:
        return
    if args.output.exists():
        raise SystemExit('Directory already exists. Choose a new path with --output.')
    args.output.mkdir(parents=True)
    with (root/'04_Analysis_Files/MANIFEST.csv').open(encoding='utf8',newline='') as src:
        for row in csv.DictReader(src):
            if not row['run_path']:
                continue
            target = args.output / row['run_path']
            target.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(root / row['package_path'], target)
    print('Ready:',args.output.resolve())
    print('Run the commands in README.md from this working directory.')

if __name__ == '__main__':
    main()
