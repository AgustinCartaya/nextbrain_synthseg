#!/usr/bin/env python3
"""
Create the nxbsupersynth-csf-vent tree: one class per SuperSynth label, built from the
nxbsimplified -> SuperSynth mapping that also includes the CSF and the lateral ventricles.

Only the tree is created here (the label maps are not touched).

How the labels are converted (nextbrain_utils.to_supersynth, libraries/nextbrain-utils)
---------------------------------------------------------------------------------------
  get_nextbrain2supersynth_map(side, claustrum) builds a lookup table NextBrain id -> SuperSynth
  id from a YAML {SuperSynth class: [NextBrain labels]} (module variable PATH_MAPPING):
    * lateralised classes (Thalamus, Putamen, ...) get the Left-/Right- id of the given side;
    * claustrum=False maps the Claustrum to Cerebral-White-Matter.
  This script only points PATH_MAPPING to --mapping (the library is not modified), so the tree
  classes are exactly those that the label maps get with the same mapping, side and claustrum
  (libraries/nxb_mappings/nxb_supersynth_label_mapping.py --csf-vent).

Inputs
------
  --mapping    nxbsimplified_to_nxbsupersynth-csf-vent.yaml (libraries/nxb_mappings/mappings)
               = nxbsimplified_to_nxbsupersynth.yaml + CSF: [24] and Lateral-Ventricle: [50]
  --side       side whose label ids are used for ALL the classes (default R), e.g. the whole
               cortex = 42 with R, 3 with L.
  --claustrum  keep the claustrum as a class (default: merged into Cerebral-White-Matter).

Tree
----
  A flat tree, built only from the mapping file (no input tree). The labels of the YAML are
  grouped by the SuperSynth id the library gives them:

      root
       |- background                  level 1, labels [0], null
       |- cerebral_white_matter       level 1, labels [41]     (Right id with --side R)
       |- cerebral_cortex             level 1, labels [42]
       |- lateral_ventricle           level 1, labels [43]     (nxbsimplified label 50)
       |- ...                         one node per class, in increasing order of the left id
       |- brain_stem                  level 1, labels [16]     (not lateralised)
       |- csf                         level 1, labels [24]     (nxbsimplified label 24, not lateralised)
       |- ...

  One principal colour per class (colors = node names; w_mu = one-hot), i.e. the classes are
  sampled independently. The description of every node lists the nxbsimplified labels merged
  into it.

Output
------
  --out   data/outputs/nxbsupersynth-csf-vent_tree.json

Usage
-----
    python create_nxbsupersynth_tree.py                 # default paths, side R
    python create_nxbsupersynth_tree.py --side L        # Left- ids for all the classes
    python create_nxbsupersynth_tree.py --claustrum     # keep the claustrum as a class
"""
import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]                                   # .../dev2
sys.path.insert(0, str(PROJECT / 'libraries'))
sys.path.insert(0, str(PROJECT / 'libraries/nextbrain-utils'))
from nextbrain_utils import to_supersynth as ts  # noqa: E402
from nextbrain_utils.io import load_lut, load_yaml  # noqa: E402
from trees.tree_allen import AllenLabelTree  # noqa: E402

DEFAULT_MAPPING = PROJECT / 'libraries/nxb_mappings/mappings/nxbsimplified_to_nxbsupersynth-csf-vent.yaml'
DEFAULT_OUT = HERE / 'data/outputs/nxbsupersynth-csf-vent_tree.json'

CONTRASTS = ['T1', 'T2', 'FLAIR', 'PD']


def node_name(name):
    """'Left-Cerebral-White-Matter' -> 'cerebral_white_matter'."""
    return re.sub(r'[^0-9a-z]+', '_', re.sub(r'^(Left|Right)-', '', name).lower()).strip('_')


def supersynth_classes(claustrum):
    """
    {(Left id, Right id): [nxbsimplified labels]} for the labels of the mapping YAML, as the
    library maps them, in increasing order of the left id. Background (0) included.
    """
    map_l = ts.get_nextbrain2supersynth_map('L', claustrum)
    map_r = ts.get_nextbrain2supersynth_map('R', claustrum)
    labels = sorted({int(l) for labs in load_yaml(ts.PATH_MAPPING).values() for l in labs or []})
    classes = {(0, 0): [0]}
    for lab in labels:
        classes.setdefault((int(map_l[lab]), int(map_r[lab])), []).append(lab)
    return dict(sorted(classes.items()))


def build_tree(side, claustrum):
    """Flat tree: root -> one level-1 node per SuperSynth class (background = null)."""
    id2name = load_lut(ts.PATH_SUPERSYNTH).label2name()
    classes = supersynth_classes(claustrum)
    ids = {pair: pair[0] if side == 'L' else pair[1] for pair in classes}
    names = {pair: node_name(id2name[i]) for pair, i in ids.items() if pair != (0, 0)}
    colors = list(names.values())

    tree = AllenLabelTree.new(
        colors, contrasts=CONTRASTS, version='nextbrain-nxbsupersynth-csf-vent-0.2',
        description=f'nxbsimplified labels converted to SuperSynth with nextbrain_utils.to_supersynth '
                    f'({Path(ts.PATH_MAPPING).name}), label ids of side {side}. Flat tree, one '
                    f'colour per class. Built with create_nxbsupersynth_tree.py.')
    tree.add_node('background', tree.root, labels=[0], null=True,
                  description=f'{id2name[0]}. Original labels: [0]')
    for pair, name in names.items():
        tree.add_node(name, tree.root, labels=[ids[pair]], w_mu=[float(c == name) for c in colors],
                      description=f'{id2name[ids[pair]]}. Original labels: {classes[pair]}')
    tree.validate()
    return tree, {ids[pair]: (id2name[ids[pair]], labs) for pair, labs in classes.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--mapping', type=Path, default=DEFAULT_MAPPING,
                   help='nxbsimplified -> SuperSynth YAML')
    p.add_argument('--side', choices=['L', 'R'], default='R',
                   help='side whose label ids are used for ALL the classes (default R)')
    p.add_argument('--claustrum', action='store_true',
                   help='keep the claustrum as a class (default: merged into the cerebral WM)')
    p.add_argument('--out', type=Path, default=DEFAULT_OUT, help='output tree JSON')
    args = p.parse_args()

    ts.PATH_MAPPING = str(args.mapping)                      # point the library to our mapping file
    tree, summary = build_tree(args.side, args.claustrum)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tree.to_json(args.out)
    for i, (name, labs) in summary.items():
        print(f'{i:4d} {name:32s} {len(labs):3d} labels')
    print(f'saved {args.out}')


if __name__ == '__main__':
    main()
