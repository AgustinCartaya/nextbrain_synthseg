import os
import json
import numpy as np
import nibabel as nib


# for i in range(1, 6):
#     # load as .mgz file
#     input_name = f'/home/agustin/phd/synthseg_nextbrain/project/dev2/gt_labels_5_cases/05_fill_gaps/data/labels/case-{i}.nii.gz'
#     img = nib.load(input_name)
#     img_data = img.get_fdata()


#     output_name = f'/home/agustin/phd/synthseg_nextbrain/project/dev2/other_codes/fill_gaps_complete_image/data/wm_mask/case-{i}.nii.gz'

#     img_affine = img.affine
#     img_data[img_data != 7] = 0
#     # save as .nii.gz file

#     new_img = nib.Nifti1Image(img_data, img_affine, img.header)
#     nib.save(new_img, output_name)



output_pat = f'/home/agustin/phd/synthseg_nextbrain/project/dev2/other_codes/fill_gaps_complete_image/data/wm_mask/other'
os.makedirs(output_pat, exist_ok=True)
# load as .mgz file
input_name = f'/home/Data/FOMO-300K/derivatives/PT014_CoRR/nextbrain/sub-0001/ses-01/anat/SuperSynth/segmentation.mgz'
img = nib.load(input_name)
img_data = img.get_fdata()


output_name = f'{output_pat}/pt14_corr_sub0001_ses001_supersynth.nii.gz'

img_affine = img.affine
# img_data[img_data != 7] = 0
# save as .nii.gz file

new_img = nib.Nifti1Image(img_data, img_affine, img.header)
nib.save(new_img, output_name)
