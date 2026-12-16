# Copyright 2026 xiami
# SPDX-License-Identifier: Apache-2.0
"""Write candidate uniform convex-envelope inertias; never modify the URDF.

All supplied masses are assumptions unless measured independently.
The output is a geometry-based approximation, not calibrated CAD inertia.
Requires numpy, trimesh and the geometric_shapes exporter.
"""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
from urllib.parse import unquote, urlparse
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
from trimesh.transformations import euler_matrix


def main():
    """Estimate each supplied link using its collision geometry and mass."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('urdf', type=Path)
    parser.add_argument('exporter', type=Path)
    parser.add_argument('masses', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    masses = json.loads(args.masses.read_text())
    result = {
        'method': 'uniform_convex_envelope',
        'calibrated': False,
        'mass_source': str(args.masses),
        'links': {},
        'missing_mass': [],
    }
    with tempfile.TemporaryDirectory() as temp:
        for link in ET.parse(args.urdf).getroot().findall('link'):
            name = link.get('name')
            collisions = link.findall('collision')
            if not collisions:
                continue
            if name not in masses:
                result['missing_mass'].append(name)
                continue
            pieces = []
            for index, collision in enumerate(collisions):
                element = collision.find('geometry/mesh')
                if element is None:
                    raise ValueError('Only mesh collisions supported: ' + name)
                uri = element.get('filename')
                path = Path(unquote(urlparse(uri).path))
                if not path.is_file():
                    raise ValueError('URDF must resolve mesh paths: ' + uri)
                unit = 1.0
                if path.suffix.lower() == '.dae':
                    asset = ET.parse(path).find('.//{*}asset/{*}unit')
                    if asset is not None:
                        unit = float(asset.get('meter', '1'))
                target = Path(temp) / (name + '_' + str(index) + '.stl')
                subprocess.run([
                    str(args.exporter.resolve()), uri, str(target), str(unit),
                ], check=True)
                mesh = trimesh.load(target, force='mesh')
                mesh.apply_scale([
                    float(v) for v in element.get('scale', '1 1 1').split()
                ])
                origin = collision.find('origin')
                transform = np.eye(4)
                if origin is not None:
                    transform = euler_matrix(*[
                        float(v) for v in origin.get('rpy', '0 0 0').split()
                    ])
                    transform[:3, 3] = [
                        float(v) for v in origin.get('xyz', '0 0 0').split()
                    ]
                mesh.apply_transform(transform)
                pieces.append(mesh)
            hull = trimesh.util.concatenate(pieces).convex_hull
            mass = float(masses[name])
            if mass <= 0 or not hull.is_volume:
                raise ValueError('Invalid mass or convex envelope: ' + name)
            hull.density = mass / hull.volume
            inertia = hull.moment_inertia
            principal = np.linalg.eigvalsh(inertia)
            if principal[0] <= 0 or principal[2] > sum(principal[:2]) + 1e-12:
                raise ValueError('Invalid estimated tensor: ' + name)
            result['links'][name] = {
                'assumed_mass_kg': mass,
                'com_link_m': hull.center_mass.tolist(),
                'inertia_about_com_link_axes_kg_m2': inertia.tolist(),
                'principal_kg_m2': principal.tolist(),
                'envelope_volume_m3': hull.volume,
            }
    args.output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
