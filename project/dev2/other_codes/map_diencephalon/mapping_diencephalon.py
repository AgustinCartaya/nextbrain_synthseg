"""Write the NextBrain labels of the diencephalon (Allen gyral ontology) to
mapping_diencephalon.yaml, split into gray and white matter.

- Diencephalon GM: labels of the `diencephalon_l2` node and all its descendants
  (thalamus, subthalamus, hypothalamus, ...).
- Diencephalon WM: the ontology groups forebrain white matter by fiber type, not by
  region, so the diencephalic tracts are listed by node name in `WM_NODES`.

Usage:
    python mapping_diencephalon.py
"""
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]                                   # .../project/dev2
sys.path.insert(0, str(PROJECT / 'libraries'))
from trees.tree import load_tree  # noqa: E402

TREE_PATH = PROJECT / 'ontology/data/outputs/nextbrain_tree_allen_gyral.json'
OUT_PATH = HERE / 'mapping_diencephalon.yaml'

GM_NODE = 'diencephalon_l2'

# Forebrain fiber tracts that lie within / belong to the diencephalon.
WM_NODES = [
    'habenular_commissure',              # epithalamus
    'stria_medullaris_of_thalamus',      # epithalamus
    'inferior_thalamic_peduncle',        # thalamus
    'mammillothalamic_tract',            # hypothalamus -> thalamus
    'thalamic_fasciculus',               # Forel H1, subthalamus
    'lenticular_fasciculus',             # Forel H2, subthalamus
    'mammillary_peduncle',               # hypothalamus
    'medial_corticohypothalamic_tract',  # hypothalamus
    'supraoptic_dicussation',            # hypothalamus (spelling as in the ontology)
    'optic_chiasm',                      # floor of the hypothalamus
    'optic_tract',                       # runs along the diencephalon to the LGN
]
# Left out on purpose (telencephalic / outside the diencephalon): anterior_commissure, alveus,
# fimbria, fornix, diagonal_band, lateral_olfactory_stria, stria_terminalis, optic_nerve,
# white_matter_of_forebrain.


def subtree_labels(tree, nodes):
    """Sorted labels of `nodes` and all their descendants."""
    names = set()
    for n in nodes:
        if n not in tree.nodes:
            raise KeyError(f'Node {n!r} not found in {TREE_PATH}')
        names.update([n] + tree.descendants(n))
    return sorted({int(lab) for name in names for lab in tree.nodes[name].labels})


def main():
    tree = load_tree(TREE_PATH)
    mapping = {
        'Diencephalon GM': subtree_labels(tree, [GM_NODE]),
        'Diencephalon WM': subtree_labels(tree, WM_NODES),
    }
    with open(OUT_PATH, 'w') as f:
        yaml.safe_dump(mapping, f, default_flow_style=False, sort_keys=False)
    for k, v in mapping.items():
        print(f'{k}: {len(v)} labels')
    print(f'written to {OUT_PATH}')


if __name__ == '__main__':
    main()
