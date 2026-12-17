# Python 3.12 / onnxruntime port of enhancement_AEC.py (inference part only; training code removed).
import os
import numpy as np
import ort_graph


class opt:
    SHAPE = 128
    BATCH = 128


class ImportGraph():
    def __init__(self, model_dir):
        self.weight = get_weights(opt.SHAPE, opt.SHAPE, 1, sigma=None)
        self.sess = ort_graph.Session(ort_graph.onnx_path_for(model_dir))
        self.images_placeholder = 'input'
        self.minutiae_cylinder_placeholder = 'output'

    def run(self, img, minu_thr=0.2):
        h, w = img.shape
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

        minutiae_cylinder = np.zeros((h, w, 1))
        for i in range(n):
            minutiae_cylinder[y[i]:y[i] + opt.SHAPE, x[i]:x[i] + opt.SHAPE, :] = minutiae_cylinder[y[i]
                :y[i] + opt.SHAPE, x[i]:x[i] + opt.SHAPE, :] + minutiae_cylinder_array[i] * self.weight

        minutiae_cylinder = minutiae_cylinder[:, :, 0]
        minV = np.min(minutiae_cylinder)
        maxV = np.max(minutiae_cylinder)
        minutiae_cylinder = (minutiae_cylinder - minV) / (maxV - minV) * 255

        return minutiae_cylinder

    def run_whole_image(self, img, minu_thr=0.2):
        img = np.asarray(img)
        img = img / 128.0 - 1
        h, w = img.shape
        img = np.expand_dims(img, axis=2)
        img = np.expand_dims(img, axis=0)
        feed_dict = {self.images_placeholder: img}
        minutiae_cylinder = self.sess.run(self.minutiae_cylinder_placeholder, feed_dict=feed_dict)

        minutiae_cylinder = np.squeeze(minutiae_cylinder, axis=0)
        minutiae_cylinder = np.squeeze(minutiae_cylinder, axis=2)
        minutiae_cylinder = minutiae_cylinder[:h, :w]
        minV = np.min(minutiae_cylinder)
        maxV = np.max(minutiae_cylinder)
        minutiae_cylinder = (minutiae_cylinder - minV) / (maxV - minV) * 255

        return minutiae_cylinder


def get_weights(h, w, c, sigma=None):
    Y, X = np.mgrid[0:h, 0:w]
    x0 = w // 2
    y0 = h // 2
    if sigma is None:
        sigma = (np.max([h, w]) * 1. / 3)**2
    weight = np.exp(-((X - x0) * (X - x0) + (Y - y0) * (Y - y0)) / sigma)
    weight = np.stack((weight,) * c, axis=2)
    return weight


