# Copyright 2026 xiami
# SPDX-License-Identifier: Apache-2.0
"""Check an expanded URDF without changing inertial parameters.

Usage: python3 check_inertia.py model.urdf
Requires numpy. Exit 1 means at least one invalid physical inertia.
"""
import json
import sys
import xml.etree.ElementTree as ET

import numpy as np


def main():
    """Report mass and principal inertia validity for every inertial link."""
    robot = ET.parse(sys.argv[1]).getroot()
    records = []
    for link in robot.findall('link'):
        block = link.find('inertial')
        if block is None:
            continue
        inertia = block.find('inertia')
        values = {key: float(value) for key, value in inertia.attrib.items()}
        matrix = np.array([
            [values['ixx'], values['ixy'], values['ixz']],
            [values['ixy'], values['iyy'], values['iyz']],
            [values['ixz'], values['iyz'], values['izz']],
        ])
        mass = float(block.find('mass').get('value'))
        finite = bool(np.isfinite(matrix).all() and np.isfinite(mass))
        principal = np.linalg.eigvalsh(matrix) if finite else np.full(3, np.nan)
        valid = bool(
            finite and mass > 0 and principal[0] > 0
            and principal[2] <= principal[0] + principal[1] + 1e-12
        )
        records.append({
            'link': link.get('name'), 'mass_kg': mass,
            'principal_kg_m2': principal.tolist(), 'valid': valid,
        })
    print(json.dumps(records, indent=2))
    return 0 if all(item['valid'] for item in records) else 1


if __name__ == '__main__':
    sys.exit(main())
