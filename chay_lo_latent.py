# Run the ported 2_latent.py on many images (one line per image: <image>\t<outdir>).
# Each image runs in its own child process (chay.py), so memory is returned to the system after every image
# (re-running 2_latent in one process kept growing to >10 GB). Failed images are logged and skipped; finished ones
# are skipped on restart.
import os, resource, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
lst = sys.argv[1]
for line in open(lst):
    img, out = line.rstrip('\n').split('\t')
    name = os.path.splitext(os.path.basename(img))[0]
    if os.path.exists(os.path.join(out, name + '.dat')):
        continue
    t = time.time()
    try:
        r = subprocess.run([sys.executable, os.path.join(HERE, 'chay.py'), 'latent', img, out, '-'],
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=900)
        err = r.stderr.decode(errors='replace').strip().splitlines()
        ok = r.returncode == 0 and os.path.exists(os.path.join(out, name + '.dat'))
    except subprocess.TimeoutExpired:
        ok, err = False, ['timeout']
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1048576
    if ok:
        print('XONG', out, name, round(time.time() - t, 1), 's', f'peak {peak:.1f}G', flush=True)
    else:
        print('LOI', out, name, (err[-1] if err else '')[:200], flush=True)
