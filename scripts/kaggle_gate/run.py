# Condición del issue #4 (ver EXPERIMENTOS.md), en Kaggle (2 x T4).
# GPU 0: el modelo original. GPU 1: entrenado con SciQ (y después con ARC-Easy).
import glob, os, shutil, subprocess, time

REPO = "/kaggle/working/repo"


def find(pattern):
    hits = glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)
    if hits:
        return hits[0]
    for z in glob.glob("/kaggle/input/**/*.zip", recursive=True):
        dest = "/kaggle/working/unz/" + os.path.basename(z)[:-4]
        if not os.path.exists(dest):
            shutil.unpack_archive(z, dest)
    return glob.glob(f"/kaggle/working/unz/**/{pattern}", recursive=True)[0]


shutil.copytree(os.path.dirname(os.path.dirname(find("src/aciertos.py"))), REPO)
os.symlink(os.path.dirname(find("data/h3_50m/arxiv_train.npy")), f"{REPO}/data/h3_50m")
os.chdir(REPO)
print(subprocess.run("nvidia-smi --query-gpu=name --format=csv; ls data/gate data/h3_50m", shell=True,
                     capture_output=True, text=True).stdout, flush=True)

G = "python scripts/gate.py"
CFG = "--lr 1e-5 --accum 8 --warmup-tokens 200000 --epochs 3 --seed 0"


def launch(gpu, cmd):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONUNBUFFERED": "1"}
    return subprocess.Popen(cmd, shell=True, env=env, stdout=open(f"/kaggle/working/gpu{gpu}.log", "w"),
                            stderr=subprocess.STDOUT)


jobs = [launch(0, f"{G} --original --gsm8k"),
        launch(1, f"{G} --task sciq {CFG} --gsm8k --save-weights /kaggle/working/pesos && "
                  f"{G} --task arc_easy {CFG}")]
t0 = time.time()
while any(j.poll() is None for j in jobs):
    time.sleep(120)
    for g in (0, 1):
        lines = open(f"/kaggle/working/gpu{g}.log").read().splitlines()
        print(f"[{(time.time() - t0) / 60:.0f} min] gpu{g}: {lines[-1] if lines else ''}", flush=True)
for g in (0, 1):
    print(f"===== gpu{g} (código {jobs[g].returncode})\n" + open(f"/kaggle/working/gpu{g}.log").read()[-5000:])
subprocess.run(f"{G} --analizar", shell=True)
if os.path.exists("results/gate"):
    shutil.copytree("results/gate", "/kaggle/working/results_gate")
os.unlink(f"{REPO}/data/h3_50m")
shutil.rmtree(REPO)
