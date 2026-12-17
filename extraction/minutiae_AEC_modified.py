# Python 3.12 / onnxruntime port of minutiae_AEC_modified.py (inference part only; training code removed).
import os
import numpy as np
import scipy
import scipy.spatial
import cv2
import prepare_data
import preprocessing as LP
import ort_graph


class opt:
    SHAPE = 64
    BATCH = 128


class ImportGraph():
    def __init__(self, model_dir):
        self.weight = get_weights(128, 128, 12, sigma=None)
        self.sess = ort_graph.Session(ort_graph.onnx_path_for(model_dir))
        self.images_placeholder = 'input'
        self.minutiae_cylinder_placeholder = 'output'

    def run(self, img, minu_thr=0.2):
        h, w = img.shape
        weight = get_weights(opt.SHAPE, opt.SHAPE, 12)
        nrof_samples = len(range(0, h, opt.SHAPE // 2)) * len(range(0, w, opt.SHAPE // 2))
        patches = np.zeros((nrof_samples, opt.SHAPE, opt.SHAPE, 1))
        n = 0
        x = []
        y = []
        for i in range(0, h - opt.SHAPE + 1, opt.SHAPE // 2):

            for j in range(0, w - opt.SHAPE + 1, opt.SHAPE // 2):
                patch = img[i:i + opt.SHAPE, j:j + opt.SHAPE, np.newaxis]
                x.append(j)
                y.append(i)
                patches[n, :, :, :] = patch
                n = n + 1
        feed_dict = {self.images_placeholder: patches}
        minutiae_cylinder_array = self.sess.run(self.minutiae_cylinder_placeholder, feed_dict=feed_dict)
        minutiae_cylinder = np.zeros((h, w, 12))
        minutiae_cylinder_array[:, -10:, :, :] = 0
        minutiae_cylinder_array[:, :10, :, :] = 0
        minutiae_cylinder_array[:, :, -10:, :] = 0
        minutiae_cylinder_array[:, :, 10, :] = 0

        for i in range(n):
            minutiae_cylinder[y[i]:y[i] + opt.SHAPE, x[i]:x[i] + opt.SHAPE, :] = minutiae_cylinder[
                y[i]:y[i] + opt.SHAPE,
                x[i]:x[i] + opt.SHAPE, :] + \
                minutiae_cylinder_array[i] * weight
        minutiae = prepare_data.get_minutiae_from_cylinder(minutiae_cylinder, thr=minu_thr)

        minutiae = prepare_data.refine_minutiae(minutiae, dist_thr=10, ori_dist=np.pi / 4)

        minutiae = self.remove_crowded_minutiae(minutiae)
        minutiae = np.asarray(minutiae)
        return minutiae

    def run_whole_image(self, img, minu_thr=0.2, return_cylinder=False):
        img = img / 128.0 - 1
        img = np.expand_dims(img, axis=2)
        img = np.expand_dims(img, axis=0)
        feed_dict = {self.images_placeholder: img}
        minutiae_cylinder = self.sess.run(self.minutiae_cylinder_placeholder, feed_dict=feed_dict)

        minutiae_cylinder = np.squeeze(minutiae_cylinder, axis=0)
        minutiae = prepare_data.get_minutiae_from_cylinder2(minutiae_cylinder, thr=minu_thr)

        minutiae = prepare_data.refine_minutiae(minutiae, dist_thr=10, ori_dist=np.pi / 4)

        minutiae = self.remove_crowded_minutiae(minutiae)
        if return_cylinder:
            return minutiae, minutiae_cylinder
        else:
            return minutiae

    def remove_crowded_minutiae(self, rawMinu):
        if rawMinu is None or len(rawMinu) == 0:
            return []

        if type(rawMinu) == 'list':
            rawMinu = np.asarray(rawMinu)
        dists = scipy.spatial.distance.cdist(rawMinu[:, :2], rawMinu[:, :2], 'euclidean')
        minu_num = rawMinu.shape[0]

        flag = np.ones((minu_num,), bool)
        neighor_num = 3
        neighor_thr = 12

        neighor_num2 = 5
        neighor_thr2 = 25
        if minu_num < neighor_num:
            return rawMinu
        for i in range(minu_num):
            # if two points are too close, both are removed
            ind = np.argsort(dists[i, :])
            if dists[i, ind[1]] < 5:
                flag[i] = False
                flag[ind[1]] = False
                continue
            if np.mean(dists[i, ind[1:neighor_num + 1]]) < neighor_thr:
                flag[i] = False
            if minu_num > neighor_num2 and np.mean(dists[i, ind[1:neighor_num2 + 1]]) < neighor_thr2:
                flag[i] = False
        rawMinu = rawMinu[flag, :]
        return rawMinu


def get_weights(h, w, c, sigma=None):
    Y, X = np.mgrid[0:h, 0:w]
    x0 = w // 2
    y0 = h // 2
    if sigma is None:
        sigma = (np.max([h, w]) * 1. / 3)**2
    weight = np.exp(-((X - x0) * (X - x0) + (Y - y0) * (Y - y0)) / sigma)
    weight = np.stack((weight,) * c, axis=2)
    return weight


