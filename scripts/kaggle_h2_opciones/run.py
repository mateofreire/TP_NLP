# H2 sin ejemplos y con pérdida restringida a las opciones (exploratorio). Ver
# scripts/exploratorio_h2_opciones.py. Una GPU: sketches de los 4 subdominios, de las
# 10 tareas (few-shot, referencia) y de las variantes; después el análisis.
import glob, os, shutil, subprocess

REPO = "/kaggle/working/repo"
hits = glob.glob("/kaggle/input/**/src/h2.py", recursive=True)
if hits:
    shutil.copytree(os.path.dirname(os.path.dirname(hits[0])), REPO)
else:
    z = glob.glob("/kaggle/input/**/*.zip", recursive=True)[0]
    shutil.unpack_archive(z, "/kaggle/working/unz")
    hit = glob.glob("/kaggle/working/unz/**/src/h2.py", recursive=True)[0]
    shutil.move(os.path.dirname(os.path.dirname(hit)), REPO)
os.chdir(REPO)
cmd = " && ".join(["nvidia-smi --query-gpu=name --format=csv",
                   "python scripts/compute_sketches.py --domains arxiv pubmed math python",
                   "python scripts/compute_task_sketches.py",
                   "python scripts/exploratorio_h2_opciones.py --grande 2000"])
r = subprocess.run(cmd, shell=True, env={**os.environ, "PYTHONUNBUFFERED": "1"},
                   stdout=open("/kaggle/working/log.txt", "w"), stderr=subprocess.STDOUT)
print(open("/kaggle/working/log.txt").read()[-15000:])
print("código de salida:", r.returncode)
if os.path.exists("results/h2_opciones"):
    shutil.copytree("results/h2_opciones", "/kaggle/working/results_h2_opciones")
shutil.rmtree(REPO)
