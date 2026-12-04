#!/usr/bin/env python3
"""Reject stale --test targets in workflows/recipes against Cargo metadata."""

import argparse
import json
from pathlib import Path
import re
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest-path', type=Path, default=Path('Cargo.toml'))
    parser.add_argument('--metadata', type=Path, help='use previously captured Cargo metadata')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    metadata = json.loads(args.metadata.read_text() if args.metadata else subprocess.check_output([
        'cargo', 'metadata', '--locked', '--no-deps', '--format-version', '1',
        '--manifest-path', str(args.manifest_path),
    ], text=True))
    targets = {target['name'] for package in metadata['packages']
               for target in package['targets'] if 'test' in target['kind']}
    files = [*sorted((root / '.github/workflows').glob('*.yml')), root / 'justfile']
    references = 0
    errors = []
    # With autodiscovery disabled, every former top-level source must still
    # belong to exactly one harness or an explicitly registered isolated target.
    encoder = next(package for package in metadata['packages'] if package['name'] == 'jxl-encoder')
    encoder_targets = {target['name']: target for target in encoder['targets']
                       if 'test' in target['kind']}
    harnesses = json.loads((root / 'scripts/ci-test-harnesses.json').read_text())
    for source in sorted((root / 'jxl-encoder/tests').glob('*.rs')):
        if source.stem in harnesses:
            harness = harnesses[source.stem]
            entry = root / 'jxl-encoder/tests' / harness / 'main.rs'
            declaration = f'#[path = "../{source.name}"]\nmod {source.stem};'
            if harness not in encoder_targets or declaration not in entry.read_text():
                errors.append(f'{source.name}: missing module in {harness}')
            if source.stem in encoder_targets:
                errors.append(f'{source.name}: compiled both alone and in {harness}')
        elif source.stem not in encoder_targets:
            errors.append(f'{source.name}: unregistered integration source')
    for path in files:
        for number, line in enumerate(path.read_text().splitlines(), 1):
            for match in re.finditer(r'--test(?:\s+|=)([\w-]+)\b', line):
                references += 1
                if match[1] not in targets:
                    errors.append(f'{path.relative_to(root)}:{number}: unknown --test {match[1]}')
    if errors:
        parser.exit(1, '\n'.join(errors) + '\n')
    print(f'{references} --test references resolve to {len(targets)} workspace integration targets')
    print(f'{len(harnesses)} shared modules and {len(encoder_targets)} encoder targets are registered')


if __name__ == '__main__':
    main()
