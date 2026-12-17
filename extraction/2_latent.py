from PIL import Image
import os
# config = {}
# global config
import os
import json
import descriptor_PQ
import descriptor_DR
import descriptor
import minutiae_AEC
import enhancement_AEC
import descriptor_DR
import os
import sys
import torch
from torch.autograd import Variable
import random
import models
import datasets
import numpy as np
import template_2 as template
import argparse
import json
import descriptor_PQ
import struct
def get_common_minutiae(minutiae_sets, thr=3):

    nrof_minutiae_sets = len(minutiae_sets)

    init_ind = 3
    if len(minutiae_sets[init_ind]) == 0:
        return []
    mnt = list(minutiae_sets[init_ind][:, :4])
    count = list(np.ones(len(mnt),))
    for i in range(0, nrof_minutiae_sets):
        if i == init_ind:
            continue
        for j in range(len(minutiae_sets[i])):
            x2 = minutiae_sets[i][j, 0]
            y2 = minutiae_sets[i][j, 1]
            ori2 = minutiae_sets[i][j, 2]
            found = False
            for k in range(len(mnt)):
                x1 = mnt[k][0]
                y1 = mnt[k][1]
                ori1 = mnt[k][2]
                dist = math.sqrt((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1))

                ori_dist = math.fabs(ori1 - ori2)
                if ori_dist > math.pi / 2:
                    ori_dist = math.pi - ori_dist
                if dist <= 10 and ori_dist < math.pi / 6:
                    count[k] += 1
                    found = True
                    break
            if not found:
                mnt.append([x2, y2, ori2, 1])
                count.append(1)
    count = np.asarray(count)
    ind = np.where(count >= thr)[0]
    mnt = np.asarray(mnt)
    mnt = mnt[ind, :]
    mnt[:, 3] = 1
    return mnt

# dir_path = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
# print(dir_path + r'\afis.config')
import afis_cfg
config = afis_cfg.load()
print("config_file",config)
des_model_dirs = []
patch_types = []
model_dir = config['DescriptorModelPatch2']
des_model_dirs.append(model_dir)
patch_types.append(2)
model_dir = config['DescriptorModelPatch8']
des_model_dirs.append(model_dir)
patch_types.append(8)
model_dir = config['DescriptorModelPatch11']
des_model_dirs.append(model_dir)
patch_types.append(11)
# minutiae extraction model
# print("minu_model_dirs",minu_model_dirs)
# enhancement model
enhancement_model_dir = config['EnhancementModel']
if enhancement_model_dir is not None:
    print("Loading enhancement model: " + enhancement_model_dir)
    enhancement_model = enhancement_AEC.ImportGraph(enhancement_model_dir)
print("Finished loading models.")
if des_model_dirs is not None:
    des_models = []
    for i, model_dir in enumerate(des_model_dirs):
        print("Loading descriptor model (" + str(i+1) + " of " + str(len(des_model_dirs)) + "): " + model_dir)
        des_models.append(descriptor.ImportGraph(model_dir, input_name="inputs:0",
                                                      output_name='embedding:0'))
if enhancement_model_dir is not None:
    print("Loading enhancement model: " + enhancement_model_dir)
    enhancement_model = enhancement_AEC.ImportGraph(enhancement_model_dir)
print("Finished loading models.")


minu_model_dirs = []
minu_model_dirs.append(config['MinutiaeExtractionModelLatentSTFT'])
minu_model_dirs.append(config['MinutiaeExtractionModel'])
if minu_model_dirs is not None:
    minu_model = []
    for i, minu_model_dir in enumerate(minu_model_dirs):
        print("minu_model_dir",minu_model_dir)
        print("Loading minutiae model (" + str(i+1) + " of " + str(len(minu_model_dirs)) + "): " + minu_model_dir)
        minu_model.append(minutiae_AEC.ImportGraph(minu_model_dir))

                
import matplotlib.pylab as plt
import scipy.ndimage
from skimage.filters import gabor_kernel
import math
import numpy as np
def remove_spurious_minutiae(mnt, mask):

        minu_num = len(mnt)
        if minu_num <= 0:
            return mnt
        flag = np.ones((minu_num,), np.uint8)
        h, w = mask.shape[:2]
        R = 10
        for i in range(minu_num):
            x = mnt[i, 0]
            y = mnt[i, 1]
            x = int(x)
            y = int(y)
            if x < R or y < R or x > w - R - 1 or y > h - R - 1:
                flag[i] = 0
            elif (mask[y - R, x - R] == 0 or mask[y - R, x + R] == 0 or mask[y + R, x - R] == 0 or
                  mask[y + R, x + R] == 0):
                flag[i] = 0
        mnt = mnt[flag > 0, :]
        return mnt

import preprocessing

import cv2
import argparse
def parse_arguments(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument('--i',help='path_list image',default=None)
    parser.add_argument('--outdir',help='path target',default='galeryvantay/')
    return parser.parse_args(argv)
import sys
from skimage import io
from timeit import default_timer as timer
import get_maps
import cv2
import numpy as np
from skimage.morphology import binary_opening, binary_closing
if __name__ == '__main__':
    args = parse_arguments(sys.argv[1:])
    img_file=args.i
    outdir_path=args.outdir+"/"
    block = False
    output_dir=None
    ppi=500
    show_processes=False
    show_minutiae=False
    minu_file=None
    block_size = 16
    img0 = np.asarray(Image.open(img_file).convert('L'))  # / 255.0
    img = img0.copy()
    if ppi != 500:
        img = cv2.resize(img, (0, 0), fx=500.0 / ppi, fy=500.0 / ppi)
        
    img = preprocessing.adjust_image_size(img, block_size)
    name = os.path.basename(img_file)
    start = timer()
    h, w = img.shape
    if minu_file is not None:
        manu_minu = np.loadtxt(minu_file)
        # #     # remove low quality minutiae points
        input_minu = np.array(manu_minu)
        input_minu[:, 2] = input_minu[:, 2] / 180.0 * np.pi
    else:
        input_minu = []
    descriptor_imgs = []
    texture_img = preprocessing.FastCartoonTexture(img, sigma=2.5, show=False)
    STFT_texture_img = preprocessing.STFT(texture_img)

    contrast_img_guassian = preprocessing.local_constrast_enhancement_gaussian(img)
    STFT_img = preprocessing.STFT(img)
    constrast_STFT_img = preprocessing.STFT(contrast_img_guassian)
    AEC_img = enhancement_model.run_whole_image(STFT_texture_img)
    dict1, spacing, dict_all, dict_ori, dict_spacing = get_maps.construct_dictionary(ori_num=60)
    quality_map_AEC, dir_map_AEC, fre_map_AEC = get_maps.get_quality_map_dict(AEC_img, dict_all, dict_ori,
                                                                            dict_spacing, R=500.0)
    blkmask_AEC = quality_map_AEC > 0.45
    blkmask_AEC = binary_closing(blkmask_AEC, np.ones((3, 3))).astype(int)
    blkmask_AEC = binary_opening(blkmask_AEC, np.ones((3, 3))).astype(int)
    blkmask_SSIM = get_maps.SSIM(STFT_texture_img, AEC_img, thr=0.2)
    blkmask = blkmask_SSIM * blkmask_AEC
    blkH, blkW = blkmask.shape
    mask = cv2.resize(blkmask.astype(float), (block_size * blkW, block_size * blkH), interpolation=cv2.INTER_LINEAR)
    mask[mask > 0] = 1

    minutiae_sets = []

    mnt_STFT = minu_model[0].run_whole_image(STFT_img, minu_thr=0.05)
    output_dir=""
    minutiae_sets.append(mnt_STFT)
    import show
    if True:
        fname = output_dir + os.path.splitext(name)[0] + '_STFT_img.jpeg'
        show.show_minutiae_sets(STFT_img, [input_minu, mnt_STFT], mask=None, block=block, fname=fname)


    mnt_STFT = minu_model[0].run_whole_image(constrast_STFT_img, minu_thr=0.1)

    minutiae_sets.append(mnt_STFT)
    mnt_AEC = minu_model[1].run_whole_image(AEC_img, minu_thr=0.25)
    mnt_AEC = remove_spurious_minutiae(mnt_AEC, mask)

    show_minutiae=True
    minutiae_sets.append(mnt_AEC)
    if show_minutiae:
        fname = output_dir + os.path.splitext(name)[0] + '_AEC_img.jpeg'
        show.show_minutiae_sets(AEC_img, [input_minu, mnt_AEC], mask=mask, block=block, fname=fname)

        # AEC_img_List.append(AEC_img) 
    import filtering
    enh_contrast_img = filtering.gabor_filtering_pixel3(contrast_img_guassian, dir_map_AEC + math.pi / 2,
                                                            fre_map_AEC, mask=np.ones((h, w)), block_size=16,
                                                            angle_inc=3)
    mnt_contrast = minu_model[1].run_whole_image(enh_contrast_img, minu_thr=0.25)
    mnt_contrast = remove_spurious_minutiae(mnt_contrast, mask)
    minutiae_sets.append(mnt_contrast)

    enh_texture_img = filtering.gabor_filtering_pixel3(texture_img, dir_map_AEC + math.pi / 2,
                                                    fre_map_AEC,
                                                    mask=np.ones((h, w)), block_size=16, angle_inc=3)

    mnt_texture = minu_model[1].run_whole_image(enh_texture_img, minu_thr=0.25)
    mnt_texture = remove_spurious_minutiae(mnt_texture, mask)
    minutiae_sets.append(mnt_texture)
    h, w = img.shape
    import show
    import template
    latent_template = template.Template()
    # template set 1: no ROI and enhancement are required
    # texture image is used for coase segmentation
    descriptor_imgs = []

    descriptor_imgs.append(STFT_img)
    descriptor_imgs.append(texture_img)
    descriptor_imgs.append(enh_texture_img)
    descriptor_imgs.append(enh_contrast_img)

    mnt2 = get_common_minutiae(minutiae_sets, thr=2)

    mnt3 = get_common_minutiae(minutiae_sets, thr=3)

    minutiae_sets.append(mnt3)
    minutiae_sets.append(mnt2)
    if show_minutiae:
        fname =  os.path.splitext(name)[0] + '_common_2.jpeg'
        show.show_minutiae_sets(img, [input_minu, mnt2], mask=mask, block=block, fname=fname)
    end = timer()
    patchSize = 160
    oriNum = 64
    patchIndexV = descriptor.get_patch_index(patchSize, patchSize, oriNum, isMinu=1)
    print('Time for minutiae extraction: %f' % (end - start))

    start = timer()
    print(minutiae_sets)
    for mnt in minutiae_sets:
        for des_img in descriptor_imgs:
            des = descriptor.minutiae_descriptor_extraction(des_img, mnt, patch_types, des_models,
                                                            patchIndexV, batch_size=128)
            minu_template = template.MinuTemplate(h=h, w=w, blkH=blkH, blkW=blkW, minutiae=mnt,
                                                des=des, oimg=dir_map_AEC, mask=mask)
            latent_template.add_minu_template(minu_template)
    end = timer()

    print('Time for minutiae descriptor generation: %f' % (end - start))

    start = timer()
    # texture templates
    stride = 16
    x = np.arange(24, w - 24, stride)
    y = np.arange(24, h - 24, stride)

    virtual_minutiae = []
    distFromBg = scipy.ndimage.distance_transform_edt(mask)
    for y_i in y:
        for x_i in x:
            if (distFromBg[y_i][x_i] <= 16):
                continue
            ofY = int(y_i / 16)
            ofX = int(x_i / 16)

            ori = -dir_map_AEC[ofY][ofX]
            virtual_minutiae.append([x_i, y_i, ori])
            virtual_minutiae.append([x_i, y_i, math.pi + ori])
    virtual_minutiae = np.asarray(virtual_minutiae)

    texture_template = []
    if len(virtual_minutiae) > 3:
        virtual_des = descriptor.minutiae_descriptor_extraction(enh_contrast_img, virtual_minutiae,
                                                                patch_types, des_models, patchIndexV,
                                                                batch_size=128, patch_size=96)

        texture_template = template.TextureTemplate(h=h, w=w, minutiae=virtual_minutiae, des=virtual_des, mask=None)
        latent_template.add_texture_template(texture_template)

    end = timer()
    import template

    fname = os.path.splitext(os.path.basename(img_file))[0] + '.dat'
    template.Template2Bin_Byte_TF_C(fname, latent_template, isLatent=True)
    template_fname=fname
    template_dir=outdir_path
    template_fname=fname

    descriptor_DR.template_compression_single(input_file=template_fname, output_dir=template_dir,
                                            model_path=config['DimensionalityReductionModel'],
                                            isLatent=True, config=None)
    print("Finished dimensionality reduction. Starting product quantization...")

    template_fname=os.path.join(template_dir,fname)
    template_dir=outdir_path
    descriptor_PQ.encode_PQ_single(input_file=template_fname, output_dir=template_dir, fprint_type='latent')
