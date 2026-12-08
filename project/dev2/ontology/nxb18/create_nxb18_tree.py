#!/usr/bin/env python3
"""
Create the nxb18 tree: 18 classes + background, built from the nxbsimplified -> nxb18 grouping.

Only the tree is created here (the label maps are not touched).

Inputs
------
  --grouping   nxbsimplified_to_nxb18.yaml (libraries/nxb_mappings/mappings):
                   Combined Structures:
                   - Background: [0, ...]        # new label 0 (must contain label 0)
                   - White Matter: [7, 68, ...]  # new label 1
                   - ...
               New label id = position of the class in the file. A label can be in only one class.
  --weights    GMM_weights.yaml: {"Recipe ... for WM, GM, ...": [{<class>: [[w1, ..., wN]]}, ...]}
               Colour weights of every class (same class names as the grouping). The principal
               colours of the tree are read from the key (WM, GM, WMC, GMC, CA, PU, PA, CSF).

Tree
----
  A flat tree, built only from the grouping and the weights (no input tree):

      root
       |- background                      level 1, labels [0], null
       |- white_matter                    level 1, labels [1], w_mu = GMM weights
       |- ...                             one node per class, labels [new id]

  w_mu    = the GMM weights of the class. Some classes extrapolate beyond the principal colours
            (e.g. Substantia Nigra = 1.5625 WM - 0.5625 GM, darker than WM): negative weights
            are kept in w_mu.
  w_sigma = w_mu when all its weights are >= 0. Otherwise the negative weights are set to 0
            and the rest renormalised (a negative weight could give a negative sigma).
  The description of every node lists the nxbsimplified labels merged into it.

Output
------
  --out   data/outputs/nxb18_tree.json

Usage
-----
    python create_nxb18_tree.py                     # default paths
    python create_nxb18_tree.py --grouping g.yaml --weights w.yaml --out tree.json
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]                                   # .../dev2
sys.path.insert(0, str(PROJECT / 'libraries'))
from trees.tree_allen import AllenLabelTree  # noqa: E402
from nxb_mappings.nxb_label_mapping import load_groups  # noqa: E402

DEFAULT_GROUPING = PROJECT / 'libraries/nxb_mappings/mappings/nxbsimplified_to_nxb18.yaml'
DEFAULT_WEIGHTS = HERE / 'data/inputs/GMM_weights.yaml'
DEFAULT_OUT = HERE / 'data/outputs/nxb18_tree.json'

CONTRASTS = ['T1', 'T2', 'FLAIR', 'PD']


def node_name(cls):
    """'Substantia Nigra and STN' -> 'substantia_nigra_and_stn'."""
    return re.sub(r'[^0-9a-z]+', '_', cls.lower()).strip('_')


def load_grouping(path):
    """{class name: [nxbsimplified labels]} in file order (position = new label id), checked."""
    groups = {name: [int(l) for l in labs] for name, labs in load_groups(path).items()}
    labels = [l for labs in groups.values() for l in labs]
    if len(labels) != len(set(labels)):
        raise ValueError('A label appears in more than one class')
    if 0 not in next(iter(groups.values())):
        raise ValueError('The first class must be the background (label 0)')
    return groups


def load_weights(path):
    """(colors, {class name: weights}). Colors are read from the key: '... for WM, GM, ...'."""
    with open(path) as f:
        (key, rows), = yaml.safe_load(f).items()
    colors = [c.strip() for c in key.split(' for ', 1)[1].rstrip(':').split(',')]
    weights = {}
    for row in rows:
        (name, w), = row.items()
        weights[name] = [float(x) for x in (w[0] if isinstance(w[0], list) else w)]
        if len(weights[name]) != len(colors):
            raise ValueError(f'{name}: {len(weights[name])} weights, expected {len(colors)} {colors}')
    return colors, weights


def build_tree(groups, colors, weights):
    """Flat tree: root -> one level-1 node per class (the first one is the null background)."""
    (bg, bg_labels), *classes = groups.items()
    missing = [cls for cls, _ in classes if cls not in weights]
    if missing:
        raise ValueError(f'No weights for classes {missing}')

    tree = AllenLabelTree.new(
        colors, contrasts=CONTRASTS, version='nextbrain-nxb18-0.2',
        description=f'nxbsimplified labels grouped into {len(classes)} classes + background, '
                    f'colour weights from GMM_weights.yaml. Flat tree built with create_nxb18_tree.py.')
    tree.add_node(node_name(bg), tree.root, labels=[0], null=True,
                  description=f'{bg}. Original labels: {bg_labels}')
    for new_id, (cls, labs) in enumerate(classes, start=1):
        w_mu = weights[cls]
        w_sigma = None                                       # None = same as w_mu
        if min(w_mu) < 0:
            w = np.clip(w_mu, 0, None)
            w_sigma = (w / w.sum()).tolist()
        tree.add_node(node_name(cls), tree.root, labels=[new_id], w_mu=w_mu, w_sigma=w_sigma,
                      description=f'{cls}. Original labels: {labs}')
    tree.validate()
    return tree


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--grouping', type=Path, default=DEFAULT_GROUPING, help='nxbsimplified_to_nxb18.yaml')
    p.add_argument('--weights', type=Path, default=DEFAULT_WEIGHTS, help='GMM_weights.yaml')
    p.add_argument('--out', type=Path, default=DEFAULT_OUT, help='output tree JSON')
    args = p.parse_args()

    groups = load_grouping(args.grouping)
    colors, weights = load_weights(args.weights)
    tree = build_tree(groups, colors, weights)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tree.to_json(args.out)
    for i, (cls, labs) in enumerate(groups.items()):
        print(f'{i:2d} {cls:42s} {len(labs):3d} labels')
    print(f'saved {args.out}')


if __name__ == '__main__':
    main()
