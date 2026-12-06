"""Gera o ficheiro da entrega TM-GRUPO[G]-OPCAO7.zip (enunciado, secção "Entrega e Avaliação").

    python -m src.apresentacao.zip_entrega             # -> entrega/TM-GRUPO1-OPCAO7.zip (grupo 1, opção 7)
    python -m src.apresentacao.zip_entrega --ensaio    # só lista o que entraria; não escreve o zip

O enunciado pede o artigo (PDF + fontes LaTeX) e o código num único ficheiro, **sem os dados em bruto
nem os modelos de grande dimensão**: em vez deles, vão os scripts que os obtêm ou reconstroem.

O que entra:
- os ficheiros que estão no git (`git ls-files`), por isso nunca entram o .venv, as caches do Python,
  os checkpoints dos notebooks nem ficheiros soltos que não foram para o repositório;
- o artigo, na pasta `--artigo` (por omissão `artigo/`): o PDF e as fontes (.tex, .bib, .cls, .sty,
  figuras), mesmo que ainda não estejam no git.

O que não entra, mesmo estando no git:
- `data/raw/`, `data/processed/` e `data/interim/`: os dados (com os resumos, incluindo os do teste, e,
  nos XML da recolha, nomes de pessoas). Ficam os scripts que os reconstroem
  (`src/dados/harvest.py`, `src/dados/build_corpus.py`) e a lista de handles (`data_manifest/handles.txt`);
- `models/` e qualquer ficheiro acima de `--max-mb`.

`data/splits/` entra: são só os IDs da divisão congelada, e o `reproduce.py` precisa deles.
Sem o PDF do artigo, o script recusa (a não ser com `--ensaio`).
"""
import argparse
import subprocess
import zipfile
from pathlib import Path

EXCLUIR = ("data/raw/", "data/processed/", "data/interim/", "models/", "entrega/")
FONTES_ARTIGO = {".pdf", ".tex", ".bib", ".cls", ".sty", ".bst", ".png", ".jpg", ".eps"}


def ficheiros_do_git():
    """Devolve a lista dos ficheiros que estão no git (git ls-files).
    Usada pelo escolher."""
    saida = subprocess.run(["git", "ls-files", "-z"], capture_output=True, check=True).stdout
    return [Path(p) for p in saida.decode("utf-8").split("\0") if p]


def escolher(max_mb, pasta_artigo):
    """Escolhe o que entra no zip: os ficheiros do git sem os dados, os modelos e os ficheiros grandes, mais o
    artigo (PDF e fontes), mesmo que ainda não esteja no git. Usada pelo main(); devolve (entram, fora, artigo)."""
    entram, fora = [], []
    for f in ficheiros_do_git():
        caminho = f.as_posix()
        if caminho.startswith(EXCLUIR):
            fora.append((caminho, "dados/modelos"))
        elif not f.exists():
            fora.append((caminho, "apagado na cópia de trabalho"))
        elif f.stat().st_size > max_mb * 1e6:
            fora.append((caminho, f"> {max_mb} MB"))
        else:
            entram.append(f)
    # O artigo pode ainda não estar no git: junta o que estiver na pasta.
    artigo = [f for f in pasta_artigo.rglob("*") if f.is_file() and f.suffix.lower() in FONTES_ARTIGO] \
        if pasta_artigo.exists() else []
    entram = sorted(set(entram) | set(artigo))
    return entram, fora, artigo


def main():
    """Ponto de entrada (python -m src.apresentacao.zip_entrega [--ensaio]): mostra o que entra e, sem --ensaio,
    escreve entrega/TM-GRUPO1-OPCAO7.zip; recusa sem o PDF do artigo."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grupo", default="1", help="número do grupo (o [G] do nome do ficheiro); somos o grupo 1")
    ap.add_argument("--artigo", default="artigo", help="pasta com o PDF e as fontes LaTeX do artigo")
    ap.add_argument("--max-mb", type=float, default=20, help="ficheiros maiores do que isto ficam de fora")
    ap.add_argument("--ensaio", action="store_true", help="só lista; não escreve o zip")
    args = ap.parse_args()

    assert Path("config.yaml").exists(), "correr a partir da raiz do repositório"
    nome = f"TM-GRUPO{args.grupo}-OPCAO7"
    entram, fora, artigo = escolher(args.max_mb, Path(args.artigo))
    assert not any(f.as_posix().startswith(EXCLUIR) for f in entram)

    pdfs = [f for f in artigo if f.suffix.lower() == ".pdf"]
    total_mb = sum(f.stat().st_size for f in entram) / 1e6
    print(f"{nome}.zip: {len(entram)} ficheiros, {total_mb:.1f} MB antes de comprimir")
    print(f"  artigo ({args.artigo}/): {len(artigo)} ficheiros, dos quais {len(pdfs)} PDF")
    por_pasta = {}
    for f in entram:
        pasta = f.parts[0] if len(f.parts) > 1 else "(raiz)"
        por_pasta[pasta] = por_pasta.get(pasta, 0) + 1
    for pasta, n in sorted(por_pasta.items()):
        print(f"  {pasta:<16} {n}")
    motivos = {}
    for _, motivo in fora:
        motivos[motivo] = motivos.get(motivo, 0) + 1
    print("  de fora:", ", ".join(f"{n} ({m})" for m, n in motivos.items()) or "nada")

    if args.ensaio:
        print("--ensaio: o zip não foi escrito.")
        return
    if not pdfs:
        raise SystemExit(f"Falta o PDF do artigo em {args.artigo}/. O enunciado pede o artigo em PDF.")

    destino = Path("entrega") / f"{nome}.zip"
    destino.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(destino, "w", zipfile.ZIP_DEFLATED) as z:
        for f in entram:
            z.write(f, Path(nome) / f)   # tudo dentro de uma pasta com o nome da entrega
    print(f"-> {destino} ({destino.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
