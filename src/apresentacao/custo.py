"""Custo computacional (fase F10 do PLANO.md): tempo, memória e tamanho em disco de cada etapa.

O enunciado pede o tempo de treino e de inferência e a memória e, se houver modelos de linguagem ou
serviços externos, os tokens e o custo. Aqui não há serviços pagos: o custo em euros é 0, e a
comparação com um LLM (F12) acrescenta os tokens quando existir.

Cada medição corre num processo à parte (`--tarefa`), para o pico de memória de uma não contaminar
o da seguinte. O pico mede-se com a biblioteca padrão (Windows: PeakWorkingSetSize; Linux:
ru_maxrss). A tarefa "base" só carrega os dados do dev: o que cada modelo acrescenta é a diferença
para ela. Os tempos medem-se no dev; o teste não se lê:
- classificadores: treino em todo o dev (15 312) com os hiperparâmetros escolhidos e previsão de 1 000
  documentos do dev;
- extração de informação: as regras v2 em 1 000 documentos do dev, fora dos reservados;
- tópicos: UMAP + KMeans do modelo final.
Os tempos do spaCy e dos embeddings vêm das caches do dev e da avaliação final (results/teste/info.json).

Uso (a partir da raiz do repositório):
    python -m src.apresentacao.custo        # ~6 min -> results/custo/
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

OUT = Path("results/custo")
N_PREVISAO = 1000


def _config():
    """Lê e devolve o config.yaml como dicionário.
    Usada pelo main()."""
    return yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- memória e máquina
def pico_memoria_mb():
    """Devolve o pico de memória deste processo em MB, só com a biblioteca padrão (Windows: PeakWorkingSetSize;
    Linux e macOS: ru_maxrss). Usada pelo tarefa, no fim de cada medição."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Contadores(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        c = Contadores()
        c.cb = ctypes.sizeof(c)
        k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Contadores), wintypes.DWORD]
        psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return c.PeakWorkingSetSize / 2 ** 20
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2 ** 20 if sys.platform == "darwin" else r / 2 ** 10      # macOS em bytes, Linux em KB


def ram_total_gb():
    """Devolve a memória RAM total da máquina em GB, só com a biblioteca padrão.
    Usada pelo maquina, para registar a máquina onde se mediu o custo."""
    if sys.platform == "win32":
        import ctypes

        class Estado(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        e = Estado()
        e.dwLength = ctypes.sizeof(e)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(e))
        return e.ullTotalPhys / 2 ** 30
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30


def maquina():
    """Descreve a máquina e as versões usadas (sistema, processador, CPUs, RAM, Python, scikit-learn, torch).
    Usada pelo main(), para o results/custo/info.json."""
    import sklearn
    import torch
    # No Windows 11, platform.release() dá "10": a build (>= 22000 no 11) desfaz a dúvida.
    return {"sistema": f"{platform.system()} {platform.release()} (versão {platform.version()})",
            "processador": platform.processor(),
            "cpus_logicos": os.cpu_count(), "ram_gb": round(ram_total_gb(), 1), "gpu": "nenhuma (só CPU)",
            "python": platform.python_version(), "scikit_learn": sklearn.__version__,
            "torch": torch.__version__, "threads_torch": torch.get_num_threads()}


# ----------------------------------------------------------------------------- tarefas (um processo cada)
def tarefa(nome, cfg):
    """Corre uma medição e devolve um dicionário com os tempos, o tamanho em disco e o pico de memória: 'base'
    (só carrega o dev), um classificador da F6, 'ie' ou 'topicos'. Chamada pelo main() com --tarefa, num
    processo à parte para cada uma."""
    from src.classificacao.classify import modelos, representacoes
    t0 = time.perf_counter()
    dev, Xs = representacoes(cfg)
    carregar_s = time.perf_counter() - t0
    out = {"tarefa": nome, "carregar_dados_s": round(carregar_s, 1)}

    if nome not in ("base", "ie", "topicos"):               # um classificador da F6
        import joblib
        from src.classificacao.classify import _linhas
        pipe, _, rep = modelos(cfg, None)[nome]
        pipe.set_params(**cfg["classificacao"]["escolhidos"].get(nome, {}))
        y = dev["escola"].to_numpy()
        t0 = time.perf_counter()
        pipe.fit(Xs[rep], y)
        t1 = time.perf_counter()
        pipe.predict(_linhas(Xs[rep], np.arange(N_PREVISAO)))
        t2 = time.perf_counter()
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "modelo.joblib"
            joblib.dump(pipe, f)
            tamanho = f.stat().st_size / 2 ** 20
        out |= {"treino_s": round(t1 - t0, 2), "inferencia_s_por_1000_docs": round(1000 * (t2 - t1) / N_PREVISAO, 3),
                "tamanho_em_disco_mb": round(tamanho, 2)}

    if nome == "ie":                                         # regras v2, fora dos 100 reservados
        from src.extracao.extract import carregar_extrator, extrair, ler_ids
        livres = dev[~dev["id"].isin(set(ler_ids(cfg, "avaliacao")))]
        textos = livres["resumo_pt"].iloc[:N_PREVISAO].tolist()
        nlp, matchers = carregar_extrator()                 # o carregamento do modelo não conta
        t0 = time.perf_counter()
        [extrair(d, matchers) for d in nlp.pipe(textos, batch_size=64)]
        out["inferencia_s_por_1000_docs"] = round(1000 * (time.perf_counter() - t0) / len(textos), 1)

    if nome == "topicos":                                    # o ajuste do modelo final (UMAP + KMeans)
        from sklearn.cluster import KMeans
        from src.topicos.topics import umap_reduce
        t0 = time.perf_counter()
        r = umap_reduce(Xs["embeddings"], cfg)
        KMeans(n_clusters=cfg["topicos"]["escolha"]["k"], n_init=10, random_state=cfg["seed"]).fit(r)
        out["treino_s"] = round(time.perf_counter() - t0, 1)

    out["pico_memoria_mb"] = round(pico_memoria_mb())
    return out


# ----------------------------------------------------------------------------- principal
def _registos_guardados(cfg):
    """Lê os tempos já medidos noutras etapas: o spaCy e os embeddings, nas caches do dev e na avaliação final
    (results/teste/info.json). Usada pelo main(), para o custo_representacoes.csv."""
    pre = json.loads(Path("data/interim/preprocess_dev.json").read_text(encoding="utf-8"))
    emb = json.loads(Path(cfg["representacoes"]["embeddings"]["cache"]).with_suffix(".json")
                     .read_text(encoding="utf-8"))["calculo"]
    teste = json.loads(Path("results/teste/info.json").read_text(encoding="utf-8"))["preparacao_do_teste_s_por_1000_docs"]
    n = emb["documentos"]
    return [
        {"etapa": "pré-processamento (spaCy pt_core_news_lg)", "inferencia_s_por_1000_docs_dev": round(1000 * pre["tempo_s"] / n, 1),
         "inferencia_s_por_1000_docs_teste": teste["termos_s"], "nota": "inclui os títulos e as palavras-chave no dev"},
        {"etapa": f"embeddings ({emb['modelo'].split('/')[-1]})", "inferencia_s_por_1000_docs_dev": round(1000 * emb["segundos"] / n, 1),
         "inferencia_s_por_1000_docs_teste": teste["embeddings_s"],
         "nota": f"{emb['blocos_por_doc']} blocos de 128 tokens por resumo; {emb['threads_torch']} threads"},
    ]


def main():
    """Ponto de entrada (python -m src.apresentacao.custo): corre cada tarefa num processo à parte, para os picos
    de memória não se misturarem, e grava em results/custo/ o custo.csv, o custo_representacoes.csv e o
    info.json. Mede só no dev; o teste não se lê."""
    ap = argparse.ArgumentParser(description="Custo computacional (F10)")
    ap.add_argument("--tarefa", help="uso interno: corre uma medição neste processo")
    args = ap.parse_args()
    cfg = _config()
    if args.tarefa:
        print(json.dumps(tarefa(args.tarefa, cfg), ensure_ascii=False))
        return

    from src.classificacao.classify import modelos
    tarefas = ["base"] + list(modelos(cfg, None)) + ["ie", "topicos"]
    linhas = []
    for t in tarefas:
        print(f"a medir: {t}…", flush=True)
        r = subprocess.run([sys.executable, "-m", "src.apresentacao.custo", "--tarefa", t], capture_output=True, text=True,
                           encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        if r.returncode:
            raise RuntimeError(f"a tarefa {t} falhou:\n{r.stderr[-2000:]}")
        linhas.append(json.loads(r.stdout.strip().splitlines()[-1]))
    df = pd.DataFrame(linhas)
    base = df.loc[df["tarefa"] == "base", "pico_memoria_mb"].iloc[0]
    df["memoria_acima_da_base_mb"] = df["pico_memoria_mb"] - base
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "custo.csv", index=False)
    pd.DataFrame(_registos_guardados(cfg)).to_csv(OUT / "custo_representacoes.csv", index=False)
    info = {"maquina": maquina(), "custo_em_euros": 0, "servicos_externos": "nenhum",
            "documentos_para_inferencia": N_PREVISAO,
            "nota": "tempos no dev; a memória acima da base é o que o modelo acrescenta aos dados carregados"}
    (OUT / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.set_option("display.width", 200)
    print(df.to_string(index=False))
    print(pd.DataFrame(_registos_guardados(cfg)).to_string(index=False))
    print(json.dumps(info["maquina"], ensure_ascii=False))


if __name__ == "__main__":
    main()
