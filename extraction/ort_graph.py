# onnxruntime replacement for the TF1 sessions used by MSU-LatentAFIS.
# The models were frozen from the original TF1.3 checkpoints and converted to ONNX (see convert_tf1_onnx.py).
import os
import numpy as np
import onnxruntime as ort

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ONNX_DIR = os.environ.get('MSU_ONNX_DIR', os.path.join(_ROOT, 'models_onnx'))
_MAP = {
    'Enhancement_AEC_128_depth_4_STFT': 'enhancement',
    'minutiae_AEC_64_fcn_2_Latent_STFT': 'minu_latent',
    'minutiae_AEC_64_fcn_2': 'minu',
    'embeddingsize_64_patchtype_2': 'des_patch2',
    'embeddingsize_64_patchtype_8': 'des_patch8',
    'embeddingsize_64_patchtype_11': 'des_patch11',
}


def onnx_path_for(model_dir):
    for part in reversed(os.path.normpath(os.path.expanduser(model_dir)).split(os.sep)):
        if part in _MAP:
            return os.path.join(ONNX_DIR, _MAP[part] + '.onnx')
    raise ValueError('No ONNX model known for model dir: %s' % model_dir)


class Session(object):
    """Minimal stand-in for tf.Session: run(fetch, feed_dict) with placeholder names 'input'/'output'."""

    def __init__(self, path):
        so = ort.SessionOptions()
        n = int(os.environ.get('MSU_ORT_THREADS', '0'))
        if n > 0:
            so.intra_op_num_threads = n
            so.inter_op_num_threads = 1
        self.path = path
        self.s = ort.InferenceSession(path, so, providers=['CPUExecutionProvider'])
        self.inp = self.s.get_inputs()[0].name
        self.out = self.s.get_outputs()[0].name

    def run(self, fetches, feed_dict=None, **kw):
        x = feed_dict['input']
        return self.s.run([self.out], {self.inp: np.asarray(x, dtype=np.float32)})[0]
