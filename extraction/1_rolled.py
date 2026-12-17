from PIL import Image
import os
from skimage.color import rgb2gray
from skimage import io
import numpy as np
import glob
import sys
import timeit
import argparse
import scipy
import cv2
import get_maps
import preprocessing
import descriptor
import os
import template
import minutiae_AEC_modified as minutiae_AEC
import json
import descriptor_PQ
import descriptor_DR
import math

import json
import afis_cfg
config = afis_cfg.load()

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
import math
minu_model_dir = config['MinutiaeExtractionModel']
print("Loading models, this may take some time...")
if minu_model_dir is not None:
    print("Loading minutiae model: " + minu_model_dir)
    minu_model = (minutiae_AEC.ImportGraph(minu_model_dir))

dict, spacing, dict_all, dict_ori, dict_spacing = get_maps.construct_dictionary(
    ori_num=24)
patchSize = 160
oriNum = 64
if des_model_dirs is not None and len(des_model_dirs) > 0:
    patchIndexV = descriptor.get_patch_index(patchSize, patchSize, oriNum, isMinu=1)

if des_model_dirs is not None:
    des_models = []
    for i, model_dir in enumerate(des_model_dirs):
        print("Loading descriptor model (" + str(i+1) + " of " + str(len(des_model_dirs)) + "): " + model_dir)
        des_models.append(descriptor.ImportGraph(model_dir, input_name="inputs:0",
                                                      output_name='embedding:0'))
    patch_size = 96
import os 
import argparse
def parse_arguments(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument('--idir',help='path_list image',default=None)
    parser.add_argument('--outdir',help='path target',default='galeryvantay/')
    return parser.parse_args(argv)
import sys
if __name__ == '__main__':
    args = parse_arguments(sys.argv[1:])
    path_list_image=args.idir
    galeryvantay= args.outdir
    list_dir=os.listdir(path_list_image)
    img_file_list=[]
    for i in list_dir:
        if "dat" not in i:
            img_file_list.append(os.path.join(path_list_image,i))
    print(img_file_list)
    for img_file in img_file_list:
        block_size = 16
        ppi=500
        # img = io.imread(img_file, as_gray=True)
        img = np.asarray(Image.open(img_file).convert('L'))
        print(img.shape)
        if ppi != 500:
            img = cv2.resize(img, (0, 0), fx=500.0/ppi, fy=500.0/ppi)

        img = preprocessing.adjust_image_size(img, block_size)
        if len(img.shape) > 2:
            img = rgb2gray(img)
        h, w = img.shape
        start = timeit.default_timer()
        mask = get_maps.get_quality_map_intensity(img)
        stop = timeit.default_timer()
        print('time for cropping : %f' % (stop - start))
        start = timeit.default_timer()
        contrast_img = preprocessing.local_constrast_enhancement(img)
        texture_img = preprocessing.FastCartoonTexture(img, sigma=2.5, show=False)
        mnt = minu_model.run_whole_image(texture_img, minu_thr=0.15)
        if True:
            print(contrast_img.shape)
            # cv2.imshow("texture_img",contrast_img)
            # cv2.waitKey(0)
            # fname =   '_STFT_img.jpeg'
            # show.show_minutiae_sets(texture_img, [input_minu, mnt], mask=None, block=block, fname=fname)

        stop = timeit.default_timer()
        print('time for minutiae : %f' % (stop - start))

        start = timeit.default_timer()
        des = descriptor.minutiae_descriptor_extraction(img, mnt, patch_types, des_models, patchIndexV,
                                                        batch_size=256, patch_size=patch_size)
        stop = timeit.default_timer()
        print('time for descriptor : %f' % (stop - start))

        dir_map, _ = get_maps.get_maps_STFT(img, patch_size=64, block_size=block_size, preprocess=True)

        blkH = h // block_size
        blkW = w // block_size

        minu_template = template.MinuTemplate(h=h, w=w, blkH=blkH, blkW=blkW, minutiae=mnt, des=des, oimg=dir_map,
                                            mask=mask)



        rolled_template = template.Template()
        rolled_template.add_minu_template(minu_template)

        start = timeit.default_timer()
        # texture templates
        stride = 16
        x = np.arange(24, w - 24, stride)
        y = np.arange(24, h - 24, stride)
        virtual_minutiae = []
        distFromBg = scipy.ndimage.distance_transform_edt(mask)

        for y_i in y:
            for x_i in x:
                if (distFromBg[y_i][x_i] <= 24):
                    continue
                ofY = int(y_i / 16)
                ofX = int(x_i / 16)

                ori = -dir_map[ofY][ofX]
                virtual_minutiae.append([x_i, y_i, ori])
        virtual_minutiae = np.asarray(virtual_minutiae)

        if len(virtual_minutiae) > 1000:
            virtual_minutiae = virtual_minutiae[:1000]
        print("virtual_minutiae",len(virtual_minutiae))
        if len(virtual_minutiae) > 3:
            virtual_des = descriptor.minutiae_descriptor_extraction(contrast_img, virtual_minutiae, patch_types,
                                                                    des_models,
                                                                    patchIndexV,
                                                                    batch_size=128)
            texture_template = template.TextureTemplate(h=h, w=w, minutiae=virtual_minutiae, des=virtual_des,
                                                        mask=mask)
            rolled_template.add_texture_template(texture_template)
        stop = timeit.default_timer()
        print('time for texture : %f' % (stop - start))
        fname =  os.path.splitext(img_file)[0] + '.dat'

        if rolled_template is not None:
            template.Template2Bin_Byte_TF_C(fname, rolled_template, isLatent=True, save_mask=False)
            print(fname)
            print(stop - start)
        print("fname",fname)
        template_dir=fname
        template_dir_out=galeryvantay
        descriptor_DR.template_compression_single(input_file=template_dir, output_dir=template_dir_out,
                                        model_path=config['DimensionalityReductionModel'],
                                        isLatent=False, config=None)

    template_dir_out=galeryvantay+"/"
    print(template_dir_out)
    descriptor_PQ.encode_PQ(input_dir=template_dir_out, output_dir=template_dir_out, fprint_type='rolled')