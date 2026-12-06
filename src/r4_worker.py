"""Restart-safe job worker. Jobs are claimed with an O_EXCL lock file (runs/<tag>.lock holding the
pid); finished jobs have runs/<tag>.npz. Jobs whose dependencies are not finished are revisited.
Usage: python r4_worker.py --gpu 1 --jobs jobs_phase1.txt [--clear-stale]"""
import argparse, os, sys, time, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from r4_train import Job, deps, site_tensors, tag_of
from r4common import get_site, run_path

p = argparse.ArgumentParser(); p.add_argument('--gpu', type=int, required=True); p.add_argument('--jobs', required=True)
p.add_argument('--clear-stale', action='store_true')
a = p.parse_args()
device = torch.device(f'cuda:{a.gpu}')
if os.environ.get('PFN_NO_CUDNN') == '1':
    torch.backends.cudnn.enabled = False


def pid_alive(pid):
    try:
        os.kill(pid, 0); return True
    except OSError:
        return False


def clear_stale():
    for f in os.listdir(os.path.dirname(run_path('x'))):
        if f.endswith('.lock'):
            fp = run_path(f)
            try:
                pid = int(open(fp).read().split()[0])
            except Exception:
                pid = -1
            if not pid_alive(pid) and not os.path.exists(fp[:-5] + '.npz'):
                os.remove(fp); print('removed stale lock', f, flush=True)


if a.clear_stale:
    clear_stale()
jobs = [l.split() for l in open(a.jobs) if l.strip() and not l.startswith('#')]
jobs = [(n, int(s), int(sd)) for n, s, sd in jobs]
cache = {}
while True:
    pending, ran = 0, False
    for name, site, seed in jobs:
        tag = tag_of(name, site, seed)
        if os.path.exists(run_path(tag + '.npz')) or os.path.exists(run_path(tag + '.failed')): continue
        pending += 1
        if any(not os.path.exists(run_path(t + '.npz')) for t in deps(name, site, seed)): continue
        try:
            fd = os.open(run_path(tag + '.lock'), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue
        os.write(fd, f'{os.getpid()} gpu{a.gpu}'.encode()); os.close(fd)
        try:
            key = (site, name.endswith('@x'))
            if key not in cache:
                cache.clear(); torch.cuda.empty_cache()
                d = get_site(site, exante=key[1]); cache[key] = (d, site_tensors(d, device))
            d, T = cache[key]
            print(Job(name, site, seed, device).run(d, T), flush=True); ran = True
        except Exception:
            print('FAILED', tag, flush=True); traceback.print_exc(); sys.stdout.flush()
            open(run_path(tag + '.failed'), 'w').write(traceback.format_exc())
        finally:
            if os.path.exists(run_path(tag + '.lock')): os.remove(run_path(tag + '.lock'))
    if pending == 0:
        print('ALL JOBS DONE', flush=True); break
    if not ran:
        # everything left is locked by other workers, waiting on dependencies, or failed
        left = [tag_of(n, s, sd) for n, s, sd in jobs if not os.path.exists(run_path(tag_of(n, s, sd) + '.npz'))]
        if all(os.path.exists(run_path(t + '.failed')) for t in left):
            print('only failed jobs left', flush=True); break
        time.sleep(30)
