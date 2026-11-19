# ¿Mostrar las opciones empeora al modelo? Original y modelo entrenado con SciQ (salida del kernel tp-nlp-gate).
import glob, os, shutil, subprocess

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


shutil.copytree(os.path.dirname(os.path.dirname(find("scripts/comparar_opciones.py"))), REPO)
pesos = os.path.dirname(find("pesos/*/model.safetensors"))
os.chdir(REPO)
p = subprocess.run(f"python scripts/comparar_opciones.py --pesos {pesos}", shell=True, capture_output=True, text=True)
print(p.stdout[-6000:], p.stderr[-4000:], flush=True)
if os.path.exists("results/comparar_opciones"):
    shutil.copytree("results/comparar_opciones", "/kaggle/working/results_comparar_opciones")
shutil.rmtree(REPO)
