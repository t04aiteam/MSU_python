# Chay 1_rolled.py / 2_latent.py (ban Python 3.12 + ONNX). <recdir> != '-' thi ghi lai dau vao/ra cua mo hinh de kiem chung.
# usage: python chay.py latent <image> <outdir> <recdir|-> | python chay.py rolled <imgdir> <outdir> <recdir|->
import os, sys, runpy, time
import numpy as np
EX = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'extraction')
sys.path.insert(0, EX)
kind, src, outdir, recdir = sys.argv[1:5]
src, outdir = os.path.abspath(src), os.path.abspath(outdir)
os.makedirs(outdir, exist_ok=True)
REC = None if recdir == '-' else os.path.abspath(recdir)
if REC:
    os.makedirs(REC, exist_ok=True)
COUNT = {}
LIMIT = {'des': 2}


class Rec:
    def __init__(self, sess, tag):
        self.sess, self.tag = sess, tag

    def run(self, fetches, feed_dict=None, **kw):
        out = self.sess.run(fetches, feed_dict=feed_dict, **kw)
        n = COUNT.get(self.tag, 0)
        COUNT[self.tag] = n + 1
        if REC and n < LIMIT.get(self.tag.split('_')[0], 99):
            d = {'in_' + str(k): np.asarray(v) for k, v in (feed_dict or {}).items()}
            np.savez_compressed(os.path.join(REC, '%s_%02d.npz' % (self.tag, n)), out=np.asarray(out), **d)
        return out

    def __getattr__(self, a):
        return getattr(self.sess, a)


def wrap(mod, tagfun):
    cls = mod.ImportGraph
    orig = cls.__init__

    def init(self, model_dir, *a, **k):
        orig(self, model_dir, *a, **k)
        self.sess = Rec(self.sess, tagfun(model_dir))
    cls.__init__ = init


import minutiae_AEC, minutiae_AEC_modified, enhancement_AEC, descriptor
def mtag(d):
    return 'minuLatent' if 'Latent_STFT' in d else 'minu'
def dtag(d):
    return 'des_p' + d.split('patchtype_')[1].split('/')[0]
wrap(minutiae_AEC, lambda d: mtag(d) + 'A')
wrap(minutiae_AEC_modified, lambda d: mtag(d) + 'M')
wrap(enhancement_AEC, lambda d: 'enh')
wrap(descriptor, dtag)

t = time.time()
cwd = os.path.join(outdir, '_cwd')
os.makedirs(cwd, exist_ok=True)
os.chdir(cwd)
if kind == 'latent':
    sys.argv = [EX + '/2_latent.py', '--i', src, '--outdir', outdir]
    runpy.run_path(EX + '/2_latent.py', run_name='__main__')
else:
    sys.argv = [EX + '/1_rolled.py', '--idir', src, '--outdir', outdir]
    runpy.run_path(EX + '/1_rolled.py', run_name='__main__')
print('DONE', kind, os.path.basename(src), round(time.time() - t, 1), 's', COUNT, flush=True)
