"""
Label levels: the augmented labels merged into coarser label sets.

The generator augments ONE fine label map (morphology + spatial, with the
morphological tree MT). Right after the augmentation (online, on the HR
grid) the fine labels are merged into every *level* of the config, and each
merged map gets its own partial volume -> one ground truth per level. The
principal level is the one the image is synthesised from (with its tree,
the intensity tree IT).

    "merging": {
        "levels": {
            "nxb_all": null,                                   # identity
            "nxb16":   {"mapping": "nxb16",
                        "tree":    ".../nextbrain_tree_nxb16.json"},
            "nxb18":   {"script": ".../nxbsimplified_csf_to_nxb18.py",
                        "tree":   ".../nextbrain_tree_nxb18.json"},
            "nxbsupersynth": {"script": "...", "tree": "...",
                              "options": {"side": "R"}}
        },
        "principal": "nxb16"
    }

A level gives its rule in one of two ways:

* "mapping": the name of a preset of the shared mapping library
  (libraries/nxb_mappings/nxb_label_mapping.py: nxb7, nxb16, nxb18,
  nxbsupersynth, nxbsupersynth-csf-vent). The library's map_segmentation
  is applied to the fine label values, which gives {fine raw label: merged
  raw label} with exactly the rule used offline. The library folder can be
  moved with the environment variable NXGEN_MAPPINGS. No "options".
* "script" (legacy): a merging script that defines `label_mapping(**options)`
  returning {fine raw label: merged raw label}.

The mapping is computed once, when the generator starts; the result is
folded into a lookup table *fine index -> level index* (`Level.lut`), so
the online merge is a single gather on the GPU:

    merged = level.lut[fine_hr_labels]

Every label of the fine label space must be in the mapping, and every
merged value must be in the level tree (errors at start-up, never silent).
"""

import hashlib
import importlib.util
import os
import sys
from dataclasses import dataclass

import numpy as np
import torch

from .label_space import LabelSpace
from .tree import load_tree


@dataclass
class Level:
    """
    One output label level.

    name : str
    tree : LabelTree of the level (MT for an identity level)
    labels : LabelSpace of the level
    lut : (n_fine,) long tensor, fine index -> level index (None = identity)
    """
    name: str
    tree: object
    labels: LabelSpace
    lut: torch.Tensor = None

    def merge(self, fine):
        """Fine index map (int16 tensor) -> level index map (int16)."""
        if self.lut is None:
            return fine
        return self.lut[fine.long()]


def _import(path):
    """Import a Python file from its path (cached per absolute path)."""
    path = os.path.abspath(path)
    name = '_nxgen_merge_' + hashlib.sha1(path.encode()).hexdigest()[:12]
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_script(path):
    """Import a merging script from its path (cached per absolute path)."""
    module = _import(path)
    if not hasattr(module, 'label_mapping'):
        raise ValueError(f'{path}: a merging script must define '
                         f'label_mapping(**options)')
    return module


# shared mapping library: dev2/libraries/nxb_mappings (NXGEN_MAPPINGS overrides)
MAPPINGS_DIR = os.environ.get('NXGEN_MAPPINGS') or os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                 '../../../../libraries/nxb_mappings'))


def load_mapping_library(folder=None):
    """Import nxb_label_mapping.py of the shared mapping library."""
    folder = os.path.abspath(folder or MAPPINGS_DIR)
    path = os.path.join(folder, 'nxb_label_mapping.py')
    if not os.path.isfile(path):
        raise FileNotFoundError(f'Mapping library not found: {path} (set '
                                f'NXGEN_MAPPINGS to the nxb_mappings folder)')
    sys.path.insert(0, folder)          # the library imports its siblings
    try:
        return _import(path)
    finally:
        sys.path.remove(folder)


def library_mapping(name, values, folder=None):
    """
    {fine raw label: merged raw label} of a preset of the mapping library.

    name : preset name (nxb_label_mapping.PRESETS)
    values : fine raw labels (every one must be in the preset, else
        ValueError)
    """
    lib = load_mapping_library(folder)
    if name not in lib.PRESETS:
        raise ValueError(f'Unknown mapping {name!r}; known: '
                         f'{sorted(lib.PRESETS)}')
    values = [int(v) for v in values]
    merged = lib.map_segmentation(np.array(values, dtype=np.int64), name,
                                  unknown='error', simplify_seg=False)
    return dict(zip(values, (int(m) for m in merged)))


def build_level(name, spec, fine_tree, fine_labels, output_labels='templates',
                device=None):
    """
    Level from its config entry.

    Parameters
    ----------
    name : str
    spec : None (identity: the fine labels and MT), dict(mapping, tree)
        or dict(script, tree, options)
    fine_tree : LabelTree (MT)
    fine_labels : LabelSpace of the fine labels (templates)
    output_labels : 'templates' (merged labels the templates can produce)
        or 'tree' (every label of the level tree)
    """
    if spec is None:
        return Level(name, fine_tree, fine_labels, None)
    if spec.get('mapping'):
        source = f'mapping {spec["mapping"]!r}'
        try:
            mapping = library_mapping(spec['mapping'], fine_labels.values)
        except ValueError as e:
            raise ValueError(f'Level {name!r}: {source}: {e}') from None
    else:
        source = f'mapping of {spec["script"]}'
        mapping = load_script(spec['script']).label_mapping(
            **(spec.get('options') or {}))
        mapping = {int(k): int(v) for k, v in mapping.items()}
    missing = [v for v in fine_labels.values if v not in mapping]
    if missing:
        raise ValueError(f'Level {name!r}: labels {missing} are not in the '
                         f'{source}')
    bg = fine_labels.background
    if mapping[bg] != bg:
        raise ValueError(f'Level {name!r}: the background {bg} must map to '
                         f'itself, got {mapping[bg]}')
    tree = load_tree(spec['tree'])
    merged = [mapping[v] for v in fine_labels.values]
    labels = LabelSpace.build(tree, set(merged), bg, output_labels, 'error')
    lut = torch.tensor([labels.index[m] for m in merged], dtype=torch.int16,
                       device=device)
    return Level(name, tree, labels, lut)


def build_levels(cfg, fine_tree, fine_labels, device=None):
    """
    {name: Level} (principal level last) and the principal name.

    Without levels in the config: one identity level 'all' (= the tree
    generator: MT is also the intensity tree).
    """
    m = cfg['merging']
    specs = m['levels'] or {'all': None}
    principal = m['principal'] or next(iter(specs))
    out_labels = cfg['labels']['output_labels']
    levels = {name: build_level(name, spec, fine_tree, fine_labels,
                                out_labels, device)
              for name, spec in specs.items() if name != principal}
    levels[principal] = build_level(principal, specs[principal], fine_tree,
                                    fine_labels, out_labels, device)
    return levels, principal
