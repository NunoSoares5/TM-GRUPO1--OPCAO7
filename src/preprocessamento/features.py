"""Representações dos documentos (fase F5 do PLANO.md).

1. TF-IDF sobre os termos da F4 (src/preprocessamento/preprocess.py). O vectorizer é usado sempre dentro de um
   sklearn.Pipeline, para ser ajustado só no fold de treino: o vocabulário, o IDF e o
   max_df (as stopwords de domínio) nunca veem a validação nem o teste.
2. Embeddings de frases (paraphrase-multilingual-MiniLM-L12-v2, revisão fixada no config.yaml).
   - O modelo só lê 128 tokens e quase todos os resumos são maiores. Cada resumo é dividido em blocos
     de frases seguidas que caibam no limite, e o vetor do documento é a média dos blocos, pesada
     pelo nº de tokens.
   - O texto entra só com as normalizações sem estado (preprocess.texto_corrido).
   - Sem fine-tuning, não se usam rótulos, por isso os embeddings podem ser calculados antes da CV.
   - A cache do dev tem uma assinatura (ids, textos, lista AO90, modelos). Se o corpus mudar, a
     cache deixa de valer e os carregadores recusam-na.
   - O teste só se calcula no script da avaliação final, com embed_texts(...).

Uso (a partir da raiz do repositório):
    python -m src.preprocessamento.features    # embeddings do dev (em cache) e verificação das duas representações
"""
import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import spacy
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer

from src.preprocessamento.preprocess import AO90_TSV, MODELO, cache_dev, carregar_spacy, termos, texto_corrido
from src.dados.split import load_dev

OUT = Path("results/representacoes")


def _config():
    """Lê e devolve o config.yaml como dicionário.
    Usada pelo embeddings_dev (quando não lhe passam a configuração) e pelo main()."""
    return yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- TF-IDF
def textos_dev(campo="resumo_pt", forma="lema", ao90=True, stopwords=True):
    """Devolve (dev, textos): os documentos do dev e o texto pré-processado de cada um (termos da F4), pela
    mesma ordem. Usada pela classificação (representacoes), pelo teste temporal e pelo main()."""
    dev, cache, _ = cache_dev()
    assert cache["id"].tolist() == dev["id"].tolist()
    return dev, termos(cache, campo=campo, ao90_on=ao90, stopwords=stopwords, forma=forma)


def tfidf(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_df=1.0):
    """Cria o TfidfVectorizer para os termos da F4, que já vêm em minúsculas e separados por espaços.
    Usada pelos modelos da classificação, sempre dentro de um Pipeline (ajustado só no treino), e pelo main().
    sublinear_tf: usa 1 + log(tf), para um termo repetido 10 vezes não pesar 10 vezes mais."""
    return TfidfVectorizer(token_pattern=r"\S+", lowercase=False, ngram_range=tuple(ngram_range),
                           sublinear_tf=sublinear_tf, min_df=min_df, max_df=max_df, dtype=np.float32)


# ----------------------------------------------------------------------------- embeddings
RE_FRASE = re.compile(r"(?<=[.!?;])\s+")


def carregar_codificador(e):
    """Carrega o modelo de embeddings (sentence-transformers) com a revisão fixada no config.yaml, em CPU.
    Usada pelo calcular_embeddings_dev, pela avaliação final (embeddings do teste) e pela demo."""
    from sentence_transformers import SentenceTransformer   # import lento: só quando é preciso
    return SentenceTransformer(e["modelo"], revision=e["revisao"], device="cpu")


def blocos(texto, tokenizer, max_tokens):
    """Divide um texto em blocos de frases seguidas com <= max_tokens tokens (contando os 2 especiais), porque o
    modelo só lê 128 tokens; uma frase maior do que o limite é cortada por palavras. Usada pelo embed_texts;
    devolve [(bloco, nº de tokens)]."""
    limite = max_tokens - 2
    conta = lambda s: len(tokenizer(s, add_special_tokens=False)["input_ids"])  # noqa: E731
    pedacos = []
    for frase in RE_FRASE.split(texto):
        if conta(frase) <= limite:
            pedacos.append(frase)
            continue
        atual = []
        for palavra in frase.split():
            if atual and conta(" ".join(atual + [palavra])) > limite:
                pedacos.append(" ".join(atual))
                atual = []
            atual.append(palavra)
        if atual:
            pedacos.append(" ".join(atual))
    out, atual = [], ""
    for p in pedacos:
        candidato = f"{atual} {p}".strip()
        if atual and conta(candidato) > limite:
            out.append(atual)
            atual = p
        else:
            atual = candidato
    if atual:
        out.append(atual)
    return [(b, conta(b)) for b in out]


def embed_texts(textos, codificador, max_tokens, batch_size=32, progresso=False):
    """Calcula um embedding por texto: codifica os blocos de cada texto e faz a média pesada pelo nº de tokens,
    com norma 1. Usada pelo calcular_embeddings_dev e pela avaliação final (teste); devolve (vetores, blocos
    por texto, tokens por texto)."""
    todos, dono, peso = [], [], []
    for i, t in enumerate(textos):
        for b, n in blocos(t, codificador.tokenizer, max_tokens):
            todos.append(b)
            dono.append(i)
            peso.append(n)
    vecs = codificador.encode(todos, batch_size=batch_size, normalize_embeddings=True,
                              show_progress_bar=progresso, convert_to_numpy=True)
    out = np.zeros((len(textos), vecs.shape[1]), dtype=np.float32)
    np.add.at(out, np.array(dono), vecs * np.array(peso, dtype=np.float32)[:, None])
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    return out, np.bincount(dono, minlength=len(textos)), np.bincount(dono, weights=peso, minlength=len(textos))


def _assinatura_embeddings(dev, e):
    """Calcula a assinatura da cache dos embeddings: modelo, revisão, tamanho dos blocos, versão do spaCy e um
    hash dos ids, dos resumos e da lista AO90. Usada pelo calcular_embeddings_dev (para a gravar) e pelo
    embeddings_dev (para recusar uma cache de outro corpus)."""
    h = hashlib.sha1()
    for i, t in zip(dev["id"], dev["resumo_pt"]):
        h.update(f"{i}\x00{t}\x00".encode("utf-8"))
    # Fins de linha normalizados: no Windows, o git (core.autocrlf) reescreve o ficheiro com CRLF sem
    # mudar o conteúdo, e a cache válida era recusada (docs/registo_ia.md, 26 nov).
    h.update(AO90_TSV.read_bytes().replace(b"\r\n", b"\n"))
    return {"modelo": e["modelo"], "revisao": e["revisao"], "max_tokens_bloco": e["max_tokens_bloco"],
            "spacy": f"{MODELO} {spacy.util.get_package_version(MODELO)}", "textos_sha1": h.hexdigest()}


def _info_path(e):
    """Devolve o caminho do .json que acompanha a cache dos embeddings (assinatura e estatísticas).
    Usada pelo embeddings_dev, pelo calcular_embeddings_dev e pelo main()."""
    return Path(e["cache"]).with_suffix(".json")


def embeddings_dev(cfg=None):
    """Devolve (dev, E): os documentos do dev e os seus embeddings, pela mesma ordem, lidos da cache.
    Usada pela classificação, pelos tópicos, pela silhueta, pela reprodução e pelo main(); recusa uma cache
    feita com outro corpus ou outro modelo."""
    e = (cfg or _config())["representacoes"]["embeddings"]
    dev = load_dev()
    info_path = _info_path(e)
    if not info_path.exists():
        raise RuntimeError("faltam os embeddings do dev: correr python -m src.preprocessamento.features")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if info["assinatura"] != _assinatura_embeddings(dev, e) or info["ids"] != dev["id"].tolist():
        raise RuntimeError("os embeddings em cache foram calculados com outro corpus ou outro modelo: "
                           "correr python -m src.preprocessamento.features")
    return dev, np.load(e["cache"])


def calcular_embeddings_dev(cfg):
    """Calcula os embeddings do dev (texto_corrido + embed_texts) e guarda-os em cache, com a assinatura.
    Chamada pelo main() e pelo reproduce.py quando a cache falta ou não vale; devolve as estatísticas do cálculo."""
    import torch
    e = cfg["representacoes"]["embeddings"]
    dev = load_dev()
    vocab = carregar_spacy().vocab
    textos = [texto_corrido(t, vocab) for t in dev["resumo_pt"]]
    codificador = carregar_codificador(e)
    t0 = time.time()
    E, n_blocos, n_tokens = embed_texts(textos, codificador, e["max_tokens_bloco"], e["batch_size"], progresso=True)
    segundos = time.time() - t0
    path = Path(e["cache"])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, E)
    stats = {"modelo": e["modelo"], "revisao": e["revisao"], "dimensao": int(E.shape[1]),
             "documentos": len(dev), "blocos": int(n_blocos.sum()), "blocos_por_doc": round(float(n_blocos.mean()), 2),
             "resumos_com_mais_de_um_bloco_%": round(100 * float((n_blocos > 1).mean()), 1),
             "tokens_por_resumo_mediana": int(np.median(n_tokens)),
             "tokens_por_resumo_p90": int(np.percentile(n_tokens, 90)),
             "segundos": round(segundos), "docs_por_segundo": round(len(dev) / segundos, 1),
             "threads_torch": torch.get_num_threads(), "cpus_logicos": os.cpu_count()}
    info = {"assinatura": _assinatura_embeddings(dev, e), "ids": dev["id"].tolist(), "calculo": stats}
    _info_path(e).write_text(json.dumps(info, ensure_ascii=False) + "\n", encoding="utf-8")
    return stats


# ----------------------------------------------------------------------------- verificação
def vizinho_mesma_escola(X, y, amostra, seed):
    """Mede a fração dos documentos cujo vizinho mais próximo (exceto ele próprio) é da mesma escola, numa
    amostra. Chamada pelo main() para verificar as duas representações; as linhas de X têm norma 1, por isso
    o produto interno é o cosseno."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(X.shape[0], size=min(amostra, X.shape[0]), replace=False)
    sims = X[idx] @ X.T
    sims = sims.toarray() if hasattr(sims, "toarray") else np.asarray(sims)
    sims[np.arange(len(idx)), idx] = -np.inf
    return float((y[sims.argmax(axis=1)] == y[idx]).mean())


def main():
    """Ponto de entrada (python -m src.preprocessamento.features): valida ou calcula os embeddings do dev e
    verifica as duas representações (tamanho do TF-IDF e vizinho da mesma escola) em results/representacoes/."""
    cfg = _config()
    e = cfg["representacoes"]["embeddings"]
    try:
        dev, E = embeddings_dev(cfg)
        calculo = json.loads(_info_path(e).read_text(encoding="utf-8"))["calculo"]
        print("embeddings do dev já em cache e válidos")
    except RuntimeError:
        print("a calcular os embeddings do dev (demora)")
        calculo = calcular_embeddings_dev(cfg)
        dev, E = embeddings_dev(cfg)

    # TF-IDF com os parâmetros do modelo principal, ajustado ao dev inteiro só para descrever o
    # tamanho da matriz. Nos modelos, o ajuste faz-se em cada fold.
    dev_t, X_txt = textos_dev(**cfg["classificacao"]["texto"])
    assert dev_t["id"].tolist() == dev["id"].tolist()
    params = {**cfg["classificacao"]["tfidf"],
              "max_df": cfg["classificacao"]["escolhidos"][cfg["classificacao"]["modelo_analises"]]["tfidf__max_df"]}
    t0 = time.time()
    X = tfidf(**params).fit_transform(X_txt)
    info = {"documentos_dev": len(dev),
            "tfidf": {"parametros": params, "colunas": X.shape[1], "nao_zeros_por_doc": round(X.nnz / X.shape[0], 1),
                      "segundos": round(time.time() - t0, 1)},
            "embeddings": calculo}

    # O vizinho mais próximo é da mesma escola mais vezes do que o acaso?
    y = dev["escola"].to_numpy()
    p = dev["escola"].value_counts(normalize=True)
    info["vizinho_mesma_escola"] = {"amostra": 3000, "acaso": round(float((p ** 2).sum()), 3),
                                    "tfidf": round(vizinho_mesma_escola(X, y, 3000, cfg["seed"]), 3),
                                    "embeddings": round(vizinho_mesma_escola(E, y, 3000, cfg["seed"]), 3)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "resumo.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
