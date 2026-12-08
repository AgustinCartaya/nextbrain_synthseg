#!/usr/bin/env python3
"""
run_steps_02_08.py -- run steps 02 to 08 of the gt_labels_5_cases pipeline, in order,
with the commands documented as "USED" in each step's script.

    02_add_ventricles         [segment_real_mri/segment_nextbrain.sh + resample_supersynth.sh, only with --supersynth]
                              step3_add_ventricles.py --jobs 5 --vent-dilate-mm 0 --merge-existing
    03_labels_cleaning        restore_all.py --jobs 5 --remove-isolated-elements --ventricles-filled --overwrite
    04_create_full_brain      run_all.py
    05_fill_gaps              run_all.py
    06_add_csf                run_all.py
    07_labels_simplification  simplifiy_nextbrain.py --jobs 5
    08_labels_merging         nxb16/merge_to_nxb16.py --jobs 5
                              nxb18/merge_to_nxb18.py --jobs 5
                              nxbsupersynth/merge_to_nxbsupersynth.py --jobs 5
                              nxbsupersynth-csv-vent/merge_to_nxbsupersynth.py --jobs 5

At the end the final labels are copied to data/nxbcomplete (06), data/nxbsimplified (07),
data/nxb16, data/nxb18, data/nxbsupersynth and data/nxbsupersynth-csv-vent (08).

Each step reads the outputs of the previous one, so the run stops at the first step that fails.
Every script is run with this interpreter (sys.executable) from its own folder.

Usage
-----
    conda run -n nxb python run_steps_02_08.py                       # steps 02-08
    conda run -n nxb python run_steps_02_08.py --from 04             # steps 04-08
    conda run -n nxb python run_steps_02_08.py --from 03 --to 05     # steps 03-05
    conda run -n nxb python run_steps_02_08.py --supersynth --device cuda:3
        # also re-run the SuperSynth segmentation of the real MRIs (GPU + FreeSurfer) and its resampling
    conda run -n nxb python run_steps_02_08.py --dry-run             # print the commands only
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable


def steps(a):
    """(step id, working directory, list of commands) in pipeline order."""
    seg_dir = HERE / '02_add_ventricles/segment_real_mri'
    step02 = []
    if a.supersynth:
        step02 += [['bash', str(seg_dir / 'segment_nextbrain.sh'), a.device],
                   ['bash', str(seg_dir / 'resample_supersynth.sh')]]
    step02.append([PY, 'step3_add_ventricles.py', '--jobs', str(a.jobs),
                   '--vent-dilate-mm', '0', '--merge-existing'])
    return [
        ('02', HERE / '02_add_ventricles', step02),
        # --overwrite: restore_all.py otherwise skips cases whose output already exists
        ('03', HERE / '03_labels_cleaning',
         [[PY, 'restore_all.py', '--jobs', str(a.jobs), '--remove-isolated-elements', '--ventricles-filled',
           '--overwrite']]),
        ('04', HERE / '04_create_full_brain', [[PY, 'run_all.py']]),
        ('05', HERE / '05_fill_gaps', [[PY, 'run_all.py']]),
        ('06', HERE / '06_add_csf', [[PY, 'run_all.py']]),
        ('07', HERE / 'e07_labels_simplification', [[PY, 'simplifiy_nextbrain.py', '--jobs', str(a.jobs)]]),
        ('08', HERE / 'e08_labels_merging/nxb16', [[PY, 'merge_to_nxb16.py', '--jobs', str(a.jobs)]]),
        ('08', HERE / 'e08_labels_merging/nxb18', [[PY, 'merge_to_nxb18.py', '--jobs', str(a.jobs)]]),
        ('08', HERE / 'e08_labels_merging/nxbsupersynth',
         [[PY, 'merge_to_nxbsupersynth.py', '--jobs', str(a.jobs)]]),
        ('08', HERE / 'e08_labels_merging/nxbsupersynth-csv-vent',
         [[PY, 'merge_to_nxbsupersynth.py', '--jobs', str(a.jobs)]]),
    ]


def main():
    ids = ['02', '03', '04', '05', '06', '07', '08']
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--from', dest='first', default='02', choices=ids, help='first step to run (default 02)')
    ap.add_argument('--to', dest='last', default='08', choices=ids, help='last step to run (default 08)')
    ap.add_argument('--jobs', type=int, default=5, help='parallel cases for steps 02, 03, 07 and 08 (default 5)')
    ap.add_argument('--supersynth', action='store_true',
                    help='step 02: also re-run segment_nextbrain.sh and resample_supersynth.sh')
    ap.add_argument('--device', default='cuda:3', help='GPU for segment_nextbrain.sh (default cuda:3)')
    ap.add_argument('--dry-run', action='store_true', help='print the commands without running them')
    a = ap.parse_args()
    if ids.index(a.first) > ids.index(a.last):
        ap.error(f'--from {a.first} is after --to {a.last}')

    todo = [s for s in steps(a) if a.first <= s[0] <= a.last]
    t0 = time.time()
    for sid, cwd, cmds in todo:
        for cmd in cmds:
            print(f'\n==== step {sid} [{cwd.name}]: {" ".join(cmd)}', flush=True)
            if a.dry_run:
                continue
            t = time.time()
            code = subprocess.run(cmd, cwd=cwd).returncode
            if code:
                sys.exit(f'==== step {sid} FAILED (exit {code}) after {time.time() - t:.0f} s -- stopping')
            print(f'==== step {sid} done in {time.time() - t:.0f} s', flush=True)
    print(f'\nall done: steps {a.first}-{a.last} in {(time.time() - t0) / 60:.1f} min')

    # save a copy of the final labels: full NextBrain (step 06), simplified (step 07),
    # nxb16, nxb18, nxbsupersynth and nxbsupersynth-csv-vent (step 08)
    copies = [('06', HERE / '06_add_csf/data/labels', HERE / 'data/nxbcomplete'),
              ('07', HERE / 'e07_labels_simplification/data/outputs', HERE / 'data/nxbsimplified'),
              ('08', HERE / 'e08_labels_merging/nxb16/data/outputs', HERE / 'data/nxb16'),
              ('08', HERE / 'e08_labels_merging/nxb18/data/outputs', HERE / 'data/nxb18'),
              ('08', HERE / 'e08_labels_merging/nxbsupersynth/data/outputs', HERE / 'data/nxbsupersynth'),
              ('08', HERE / 'e08_labels_merging/nxbsupersynth-csv-vent/data/outputs',
               HERE / 'data/nxbsupersynth-csv-vent')]
    for sid, src, dst in copies:
        if a.last < sid:
            continue
        print(f'copy {src} -> {dst}', flush=True)
        if not a.dry_run:
            shutil.copytree(src, dst, dirs_exist_ok=True)


if __name__ == '__main__':
    main()
