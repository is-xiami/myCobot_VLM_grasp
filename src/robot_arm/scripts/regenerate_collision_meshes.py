# Copyright 2026 xiami
# SPDX-License-Identifier: Apache-2.0
"""Regenerate meter-based collision meshes with an explicitly built exporter."""
import argparse
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET


def main():
    """Check source units and export each recorded mesh at the recorded scale."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exporter', type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / 'urdf' / 'meshes'
    records = json.loads((root / 'collision' / 'sources.json').read_text())
    for record in records:
        source = root / record['source']
        unit = ET.parse(source).find('.//{*}asset/{*}unit')
        scale = float(unit.get('meter', '1')) if unit is not None else 1.0
        if scale != record['scale']:
            raise ValueError('Source units changed: ' + str(source))
        subprocess.run([
            str(args.exporter.resolve()), source.as_uri(),
            str(root / record['collision']), str(scale),
        ], check=True)


if __name__ == '__main__':
    main()
