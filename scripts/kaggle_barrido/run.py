# Barrido de la configuración de entrenamiento (ver EXPERIMENTOS.md), en Kaggle (2 x T4).
# Código: dataset tp-nlp-barrido-code. Datos: data/h3_50m del dataset tp-nlp-h3-50m-data.
# Primero un piloto corto; si anda, las 16 configuraciones repartidas en las 2 GPUs.
import glob, os, shutil, subprocess, time

REPO = "/kaggle/working/repo"


def find(pattern):
    hits = glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)
    if hits:
        return hits[0]
    for z in glob.glob("/kaggle/input/**/*.zip", recursive=True):  # dataset sin descomprimir
        dest = "/kaggle/working/unz/" + os.path.basename(z)[:-4]
        if not os.path.exists(dest):
            shutil.unpack_archive(z, dest)
    return glob.glob(f"/kaggle/working/unz/**/{pattern}", recursive=True)[0]


code = os.path.dirname(os.path.dirname(find("src/entrenamiento.py")))
shutil.copytree(code, REPO)
data = os.path.dirname(find("data/h3_50m/arxiv_train.npy"))
os.makedirs(f"{REPO}/data", exist_ok=True)
os.symlink(data, f"{REPO}/data/h3_50m")
os.chdir(REPO)
print(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv; ls data/h3_50m",
                     shell=True, capture_output=True, text=True).stdout, flush=True)

S = "python scripts/barrido_entrenamiento.py"
p = subprocess.run(f"{S} --pilot", shell=True, capture_output=True, text=True)
print(p.stdout[-3000:], p.stderr[-3000:], flush=True)
if p.returncode == 0:
    def launch(gpu):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONUNBUFFERED": "1"}
        return subprocess.Popen(f"{S} --part {gpu} --parts 2", shell=True, env=env,
                                stdout=open(f"/kaggle/working/gpu{gpu}.log", "w"), stderr=subprocess.STDOUT)
    jobs, t0 = [launch(0), launch(1)], time.time()
    while any(j.poll() is None for j in jobs):
        time.sleep(300)
        for g in (0, 1):
            lines = open(f"/kaggle/working/gpu{g}.log").read().splitlines()
            print(f"[{(time.time() - t0) / 60:.0f} min] gpu{g}: {lines[-1] if lines else ''}", flush=True)
    for g in (0, 1):
        print(f"===== gpu{g} (código {jobs[g].returncode})\n" + open(f"/kaggle/working/gpu{g}.log").read()[-5000:])
    subprocess.run(f"{S} --analizar", shell=True)
if os.path.exists("results/barrido"):
    shutil.copytree("results/barrido", "/kaggle/working/results_barrido")
os.unlink(f"{REPO}/data/h3_50m")
shutil.rmtree(REPO)
