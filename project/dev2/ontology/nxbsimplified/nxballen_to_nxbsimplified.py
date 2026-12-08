#!/usr/bin/env python3
"""
NextBrain-Allen tree -> NextBrain-simplified tree.

Simplifies the ontology tree only (the label maps are not touched here).

Input YAML (--labels-to-remove)
-------------------------------
    null:            # these labels are removed: their leaves are pruned
      - 386
      - 401
    3:               # these labels are merged into label 3: their leaves are pruned and
      - 2001         # their lowest common ancestor gets label 3 and becomes a leaf
      - 2002

Algorithm
---------
  1. `null` labels: they are taken out of the nodes that carry them.
  2. Every other group `L: [labels]`:
       - find the lowest common ancestor (LCA) of the nodes carrying `labels`;
       - every label under the LCA must be in the group (or be L itself), otherwise the merge
         would also swallow other structures -> error;
       - all the descendants of the LCA are removed and the LCA gets labels = [L], so it is now
         a leaf.
  3. Pruning: every node left without labels in its whole subtree is removed (bottom-up), so
     parents that only grouped removed labels disappear too. The root is always kept.
  4. The tree is validated (AllenLabelTree checks parents/children/levels/labels).

Usage
-----
    python nxballen_to_nxbsimplified.py                       # default paths
    python nxballen_to_nxbsimplified.py --tree in.json --labels-to-remove x.yaml --out out.json
"""
import argparse
import sys
import warnings
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]                                   # .../dev2
sys.path.insert(0, str(PROJECT / 'libraries'))
from trees.tree_allen import AllenLabelTree  # noqa: E402

DEFAULT_TREE = PROJECT / 'ontology/complete/data/outputs/nextbrain_tree_allen_gyral.json'
DEFAULT_LABELS = PROJECT / 'libraries/nxb_mappings/mappings/labels_to_remove_for_nxbsimplififed.yaml'
DEFAULT_OUT = HERE / 'data/outputs/nxbsimplififed_tree.json'


def load_groups(path):
    """YAML -> {None or int: [int labels]}. `null` = labels to remove."""
    with open(path) as f:
        raw = yaml.safe_load(f)
    return {(None if k is None else int(k)): [int(l) for l in v] for k, v in raw.items()}


def lowest_common_ancestor(tree, names):
    """Deepest node that is `name` or an ancestor of `name` for every name in `names`."""
    paths = [[n] + tree.ancestors(n) for n in names]
    common = set.intersection(*(set(p) for p in paths))
    return next(n for n in paths[0] if n in common)          # first common node going up


def remove_labels(tree, labels):
    """Step 1: take `labels` out of the nodes that carry them."""
    labels = set(labels)
    for node in tree.nodes.values():
        node.labels = [l for l in node.labels if l not in labels]


def merge_labels(tree, new_label, labels):
    """Step 2: prune the leaves of `labels`; their LCA becomes a leaf with label `new_label`."""
    l2n = tree.label_to_node
    lca = lowest_common_ancestor(tree, [l2n[l] for l in labels])

    # every label under the LCA must belong to the group
    below = {l for n in [lca] + tree.descendants(lca) for l in tree.nodes[n].labels}
    extra = sorted(below - set(labels) - {new_label})
    if extra:
        raise ValueError(f'Merging into {new_label}: LCA {lca!r} also holds labels {extra}')
    if new_label in l2n and l2n[new_label] != lca:
        raise ValueError(f'Label {new_label} already used by {l2n[new_label]!r} (LCA is {lca!r})')

    for child in list(tree.nodes[lca].children):
        for n in [child] + tree.descendants(child):
            del tree.nodes[n]
    tree.nodes[lca].children = []
    tree.nodes[lca].labels = [new_label]
    return lca


def prune_empty(tree):
    """Step 3: remove, bottom-up, the nodes without labels and without children."""
    pruned = []
    for name in reversed(tree.order()):                      # children before parents
        node = tree.nodes[name]
        if name == tree.root or node.labels or node.children:
            continue
        tree.nodes[node.parent].children.remove(name)
        del tree.nodes[name]
        pruned.append(name)
    return pruned


def simplify_tree(tree, groups):
    """Apply the whole simplification to `tree` (in place)."""
    missing = sorted({l for labs in groups.values() for l in labs} - set(tree.label_to_node))
    if missing:
        raise ValueError(f'Labels not in the tree: {missing}')

    if None in groups:
        remove_labels(tree, groups[None])
        print(f'removed {len(groups[None])} labels')
    for new_label, labels in groups.items():
        if new_label is not None:
            lca = merge_labels(tree, new_label, labels)
            print(f'merged {len(labels)} labels into {new_label} at node {lca!r}')
    pruned = prune_empty(tree)
    print(f'pruned {len(pruned)} nodes without labels')
    tree.validate()
    return tree


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--tree', type=Path, default=DEFAULT_TREE, help='input AllenLabelTree JSON')
    p.add_argument('--labels-to-remove', type=Path, default=DEFAULT_LABELS, help='YAML {label or null: [labels]}')
    p.add_argument('--out', type=Path, default=DEFAULT_OUT, help='output tree JSON')
    args = p.parse_args()

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')                      # r_max warnings of the input tree
        tree = AllenLabelTree.from_json(args.tree)
    n_nodes, n_labels = len(tree.nodes), len(tree.label_to_node)

    simplify_tree(tree, load_groups(args.labels_to_remove))
    tree.version = f'{tree.version}-nxbsimplified'
    tree.description = f'{tree.description} Simplified with nxballen_to_nxbsimplified.py.'

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tree.to_json(args.out)
    print(f'nodes {n_nodes} -> {len(tree.nodes)}, labels {n_labels} -> {len(tree.label_to_node)}')
    print(f'saved {args.out}')


if __name__ == '__main__':
    main()
