# Corre un experimento de configs/ en Kaggle (2 x T4) con el comando único:
#   python -m tp_research run <CONFIG> [--no-cache] --etapas ...
# El repo llega como dataset (ver README: "Correr en Kaggle"). Si el experimento usa el
# texto de los subdominios, se agrega también el dataset con data/h3_50m.
# Las etapas de GPU se reparten en las dos GPUs según GPU0 y GPU1; después corre el resto.
import glob, os, shutil, subprocess

CONFIG = "configs/h3t_410m.yaml"
NO_CACHE = False
GPU0 = ["flechas", "original", "sciq_s0", "sciq_s1", "pubmedqa_s0", "pubmedqa_s1", "medmcqa_s0", "medmcqa_s1", "c_sciq_lr1e-06"]
GPU1 = ["gsm8k_s0", "gsm8k_s1", "aqua_rat_s0", "aqua_rat_s1", "hellaswag_s0", "hellaswag_s1", "c_original", "c_sciq_lr1e-07", "c_gsm8k_lr1e-07", "c_gsm8k_lr1e-06"]

REPO = "/kaggle/working/repo"


def find(pattern):
    hits = glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)
    if hits:
        return hits[0]
    for z in glob.glob("/kaggle/input/**/*.zip", recursive=True):
        dest = "/kaggle/working/unz/" + os.path.basename(z)[:-4]
        if not os.path.exists(dest):
            shutil.unpack_archive(z, dest)
    hits = glob.glob(f"/kaggle/working/unz/**/{pattern}", recursive=True)
    return hits[0] if hits else None


shutil.copytree(os.path.dirname(os.path.dirname(find("tp_research/__main__.py"))), REPO)
h3 = find("data/h3_50m/arxiv_train.npy")
if h3 and not os.path.exists(f"{REPO}/data/h3_50m"):
    os.makedirs(f"{REPO}/data", exist_ok=True)
    os.symlink(os.path.dirname(h3), f"{REPO}/data/h3_50m")
os.chdir(REPO)
subprocess.run("pip install -q pyyaml; pip list 2>/dev/null | grep -iE '^(torch|transformers) '", shell=True)
base = f"python -m tp_research run {CONFIG}" + (" --no-cache" if NO_CACHE else "")
# 1) etapas previas sin GPU (las que no están en GPU0/GPU1), en orden, hasta la primera de GPU
import yaml
st = yaml.safe_load(open(CONFIG))["etapas"]
pre = [s["nombre"] for s in st[:next(i for i, s in enumerate(st) if s.get("gpu"))]]
if pre:
    subprocess.run(f"{base} --etapas {' '.join(pre)}", shell=True, check=True)
# 2) etapas de GPU en paralelo
env = lambda g: {**os.environ, "CUDA_VISIBLE_DEVICES": str(g), "PYTHONUNBUFFERED": "1"}
jobs = [subprocess.Popen(f"{base} --etapas {' '.join(e)}", shell=True, env=env(g),
                         stdout=open(f"/kaggle/working/gpu{g}.log", "w"), stderr=subprocess.STDOUT)
        for g, e in ((0, GPU0), (1, GPU1)) if e]
for j in jobs:
    j.wait()
for g in (0, 1):
    if os.path.exists(f"/kaggle/working/gpu{g}.log"):
        print(f"===== gpu{g}\n" + open(f"/kaggle/working/gpu{g}.log").read()[-6000:])
# 3) etapas finales sin GPU
post = [s["nombre"] for s in st if s["nombre"] not in pre + GPU0 + GPU1]
if post:
    subprocess.run(f"{base} --etapas {' '.join(post)}", shell=True)
shutil.copytree("results", "/kaggle/working/results", ignore=shutil.ignore_patterns("*.npy"))
if os.path.islink(f"{REPO}/data/h3_50m"):
    os.unlink(f"{REPO}/data/h3_50m")
shutil.rmtree(REPO)
