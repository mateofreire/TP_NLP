# Corre el segundo experimento de H3 en Kaggle (2 x T4). Ver EXPERIMENTOS.md.
#   MODE = "pilot": 60 pasos en cada GPU para medir velocidad y probar el código.
#   MODE = "train": las 18 corridas repartidas en las 2 GPUs (+ el modelo sin entrenar).
#   MODE = "geom":  sketches de los 5 subdominios y las 10 tareas, y predicción (GPU 0).
# El código y los datos vienen del dataset privado tp-nlp-h3-segundo-data.
import glob, os, shutil, subprocess, sys, time
MODE = "train"

REPO = "/kaggle/working/repo"
hits = glob.glob("/kaggle/input/**/src/h3_segundo.py", recursive=True)
if hits:
    shutil.copytree(os.path.dirname(os.path.dirname(hits[0])), REPO)
else:  # el dataset quedó como zip sin descomprimir
    print(subprocess.run("find /kaggle/input -maxdepth 4 | head -50", shell=True, capture_output=True, text=True).stdout)
    z = glob.glob("/kaggle/input/**/*.zip", recursive=True)[0]
    shutil.unpack_archive(z, "/kaggle/working/unz")
    hit = glob.glob("/kaggle/working/unz/**/src/h3_segundo.py", recursive=True)[0]
    shutil.move(os.path.dirname(os.path.dirname(hit)), REPO)
os.chdir(REPO)
print(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv; pip list 2>/dev/null | grep -iE '^(torch|transformers) '",
                     shell=True, capture_output=True, text=True).stdout, flush=True)

def launch(gpu, cmds, log):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONUNBUFFERED": "1"}
    return subprocess.Popen(" && ".join(cmds), shell=True, env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT)

T = "python scripts/train_h3_segundo.py"
if MODE == "pilot":
    jobs = [launch(0, [f"{T} --pilot"], "/kaggle/working/gpu0.log"),
            launch(1, [f"{T} --pilot"], "/kaggle/working/gpu1.log")]
elif MODE == "train":
    jobs = [launch(0, [f"{T} --pretrained --conditions base arxiv pubmed"], "/kaggle/working/gpu0.log"),
            launch(1, [f"{T} --conditions math python arxiv_visto"], "/kaggle/working/gpu1.log")]
else:
    jobs = [launch(0, ["python scripts/compute_sketches.py --domains arxiv pubmed math python arxiv_visto",
                       "python scripts/compute_task_sketches.py",
                       "python scripts/geom_h3_segundo.py"], "/kaggle/working/gpu0.log"),
            launch(1, ["echo sin uso"], "/kaggle/working/gpu1.log")]

t0 = time.time()
while any(j.poll() is None for j in jobs):
    time.sleep(300)
    for g in (0, 1):
        lines = open(f"/kaggle/working/gpu{g}.log").read().splitlines()
        print(f"[{(time.time() - t0) / 60:.0f} min] gpu{g}: {lines[-1] if lines else ''}", flush=True)
for g in (0, 1):
    print(f"===== gpu{g} (código {jobs[g].returncode})\n" + open(f"/kaggle/working/gpu{g}.log").read()[-6000:])

out = "/kaggle/working/results_h3_segundo"
if os.path.exists("results/h3_segundo"):
    shutil.copytree("results/h3_segundo", out)
shutil.rmtree(REPO)
