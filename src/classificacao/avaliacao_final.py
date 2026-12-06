"""Avaliação final da classificação no conjunto de teste (PLANO.md §5 e F9).

Corre UMA vez, com --final e a pedido de um membro do grupo, depois de congelados os modelos:
1. treina em todo o dev cada modelo da F6, com os hiperparâmetros escolhidos na CV
   (config.yaml → classificacao.escolhidos), e avalia-o no teste;
2. por modelo: F1-macro, accuracy e F1 de cada escola, com IC95% por bootstrap (semente do
   config.yaml), e a matriz de confusão, que é o que o enunciado pede. O F1-macro também só nas
   teses, só nos relatórios de estágio e sem as classes pequenas;
3. compara o modelo principal (classificacao.modelo_analises) com cada um dos outros, por bootstrap
   emparelhado;
4. mede quantos autores têm documentos no dev e no teste (o mesmo autor no mestrado e no
   doutoramento; opção (b) do PLANO.md §8). O nome é lido dos dados em bruto e só existe em memória,
   como hash: só saem contagens. O F1-macro do modelo principal é recalculado sem os
   documentos do teste desses autores;
5. sorteia documentos do teste mal classificados pelo modelo principal para a análise de falhas
   (F9). O texto vai para data/interim/ (fora do git); a folha que o grupo preenche vai para
   annotations/falhas.csv. A leitura e a categorização são do grupo.

O teste é processado como o dev (src/preprocessamento/preprocess.py, src/preprocessamento/features.py), sem nada ajustado a ele: o
TF-IDF e os classificadores só veem o dev.

--ensaio corre o mesmo código só com o dev, sem ler o teste. O fold 1 da CV faz de teste, e uma
amostra dele é processada de raiz, como o teste vai ser. Verifica também que os termos e os
embeddings calculados de raiz são iguais aos da cache do dev. Os resultados vão para data/interim/.

O reproduce.py usa a mesma função (`executar(cfg, "reproducao")`) para voltar a gerar a tabela em
results/reproducao/, sem tocar nos resultados oficiais nem na folha da F9.

Uso (a partir da raiz do repositório):
    python -m src.classificacao.avaliacao_final --ensaio    # ensaio só no dev; pode repetir-se
    python -m src.classificacao.avaliacao_final --final     # avaliação final, uma vez -> results/teste/
"""
import argparse
import collections
import datetime as dt
import hashlib
import json
import subprocess
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.dados.build_corpus import read_records
from src.classificacao.classify import _linhas, folds, juntar_representacoes, modelos, representacoes
from src.classificacao.evaluate import bootstrap_ci, confusion, paired_bootstrap
from src.preprocessamento.features import carregar_codificador, embed_texts
from src.preprocessamento.preprocess import carregar_spacy, processar, termos, texto_corrido
from src.dados.split import SEM_LIMPEZA, load_test

OUT_FINAL = Path("results/teste")
FALHAS_FINAL = Path("annotations/falhas.csv")
TEXTO_FALHAS_FINAL = Path("data/interim/falhas_teste.md")
OUT_ENSAIO = Path("data/interim/ensaio_avaliacao_final")


# ----------------------------------------------------------------------------- representações
def preparar(df, cfg, nlp, codificador):
    """Processa documentos fora da cache do dev (o teste, ou a amostra do ensaio) exatamente como o dev: termos
    da F4 e embeddings da F5. Usada pelo executar e pela demo; devolve ({representação: X}, segundos de cada
    parte)."""
    c, e = cfg["classificacao"]["texto"], cfg["representacoes"]["embeddings"]
    t0 = time.perf_counter()
    cache = processar(df, nlp, campos=[c["campo"]])
    textos = termos(cache, campo=c["campo"], ao90_on=c["ao90"], stopwords=c["stopwords"], forma=c["forma"])
    t1 = time.perf_counter()
    E, _, _ = embed_texts([texto_corrido(t, nlp.vocab) for t in df["resumo_pt"]], codificador,
                          e["max_tokens_bloco"], e["batch_size"])
    return juntar_representacoes(textos, E), {"termos_s": t1 - t0, "embeddings_s": time.perf_counter() - t1}


# ----------------------------------------------------------------------------- métricas
def _com_ic(nome, r):
    """Formata um valor e o seu IC95% em três colunas: nome, nome_ic95_inf e nome_ic95_sup (4 casas decimais).
    Usada pelo avaliar_modelos e pelo executar, para montar as linhas das tabelas."""
    return {nome: round(float(r["valor"]), 4), f"{nome}_ic95_inf": round(float(r["ic_inf"]), 4),
            f"{nome}_ic95_sup": round(float(r["ic_sup"]), 4)}


def avaliar_modelos(cfg, X_tr, y_tr, X_te, y_te, mask_teses, escolas, grandes):
    """Treina cada um dos 7 modelos em todo o treino, com os hiperparâmetros da CV, e avalia-o no teste com IC95%
    (F1-macro, accuracy, subconjuntos e F1 por escola). Chamada pelo executar; devolve (tabela, F1 por escola,
    previsões)."""
    c, seed = cfg["classificacao"], cfg["seed"]
    n_boot = c["final"]["n_bootstrap"]
    linhas, por_escola, previsoes = [], [], {}
    for nome, (pipe, _, rep) in modelos(cfg, None).items():
        parametros = c["escolhidos"].get(nome, {})          # as baselines não têm hiperparâmetros
        pipe.set_params(**parametros)
        t0 = time.perf_counter()
        pipe.fit(X_tr[rep], y_tr)
        t1 = time.perf_counter()
        pred = pipe.predict(X_te[rep])
        t2 = time.perf_counter()
        previsoes[nome] = pred

        ci = bootstrap_ci(y_te, pred, escolas, seed, n_boot)
        linha = {"modelo": nome, "representacao": rep, "parametros": json.dumps(parametros),
                 **_com_ic("f1_macro", ci.loc["f1_macro"]), **_com_ic("accuracy", ci.loc["accuracy"])}
        todos = np.ones(len(y_te), dtype=bool)
        for sufixo, m, labels in (("so_teses", mask_teses, escolas), ("so_relatorios", ~mask_teses, escolas),
                                  ("sem_pequenas", todos, grandes)):
            linha |= _com_ic(f"f1_macro_{sufixo}", bootstrap_ci(y_te[m], pred[m], labels, seed, n_boot).loc["f1_macro"])
        linha |= {"tempo_treino_s": round(t1 - t0, 2),
                  "tempo_previsao_s_por_1000_docs": round(1000 * (t2 - t1) / len(y_te), 3)}
        linhas.append(linha)
        for e in escolas:
            r = ci.loc[f"f1:{e}"]
            por_escola.append({"modelo": nome, "escola": e, "documentos_teste": int((y_te == e).sum()),
                               "f1": round(r["valor"], 4), "ic95_inf": round(r["ic_inf"], 4),
                               "ic95_sup": round(r["ic_sup"], 4)})
        print(f"{nome:<32} F1-macro {linha['f1_macro']:.3f} [{linha['f1_macro_ic95_inf']:.3f}–"
              f"{linha['f1_macro_ic95_sup']:.3f}]  accuracy {linha['accuracy']:.3f}  ({t1 - t0:.0f} s de treino)",
              flush=True)
    return pd.DataFrame(linhas), pd.DataFrame(por_escola), previsoes


# ----------------------------------------------------------------------------- mesmo autor
def _nome(n):
    """Normaliza um nome de autor para comparar ('Silva, João P.' -> 'silva joao p'); só existe em memória.
    Usada pelo mesmo_autor, antes de o transformar num hash."""
    n = "".join(ch for ch in unicodedata.normalize("NFKD", n.lower()) if not unicodedata.combining(ch))
    return " ".join("".join(ch if ch.isalpha() else " " for ch in n).split())


def mesmo_autor(cfg, ids_treino, ids_teste):
    """Conta os autores com documentos no treino e no teste (opção (b) do PLANO.md §8); o nome vem dos dados em
    bruto e só existe em memória, como hash. Chamada pelo executar; devolve as contagens e os IDs do teste
    afetados, que não se guardam."""
    lado = {i: "treino" for i in ids_treino} | {i: "teste" for i in ids_teste}
    autor = {}
    for ident, _, _, f in read_records(cfg["harvest"]["raw_dir"], cfg["harvest"]["sets"]):
        if ident in lado and f.get("dc.contributor.author"):
            autor[ident] = hashlib.sha256(_nome(f["dc.contributor.author"][0]).encode("utf-8")).hexdigest()
    lados = collections.defaultdict(set)
    for i, h in autor.items():
        lados[h].add(lado[i])
    comuns = {h for h, s in lados.items() if len(s) == 2}
    afetados = {i for i in ids_teste if autor.get(i) in comuns}
    por_autor = collections.Counter(autor.values())
    return {"documentos_sem_autor": len(lado) - len(autor), "autores": len(por_autor),
            "autores_com_mais_de_um_documento": sum(n > 1 for n in por_autor.values()),
            "autores_no_treino_e_no_teste": len(comuns),
            "documentos_do_teste_com_autor_no_treino": len(afetados)}, afetados


# ----------------------------------------------------------------------------- análise de falhas
def folha_falhas(cfg, teste, y, pred, destino_texto, destino_folha):
    """Sorteia documentos do teste mal classificados pelo modelo principal para a análise de falhas (F9): o texto
    vai para data/interim/ (fora do git) e a folha que o grupo preenche para annotations/. Chamada pelo executar."""
    erros = np.flatnonzero(y != pred)
    n = min(cfg["classificacao"]["final"]["n_falhas"], len(erros))
    idx = np.sort(np.random.default_rng(cfg["seed"]).choice(erros, size=n, replace=False))
    md = ["# Análise de falhas (F9): documentos do teste mal classificados pelo modelo principal", "",
          "Fora do git: tem texto dos resumos. Sorteados com a semente do config.yaml entre todos os erros.",
          f"A leitura e a categorização são do grupo: preencher a coluna 'categoria' de "
          f"{destino_folha}.", ""]
    folha = []
    for k, i in enumerate(idx, 1):
        r = teste.iloc[i]
        tipo = f"{r['tipo']}{', relatório de estágio' if r['relatorio_estagio'] else ''}, {r['ano']}"
        md += [f"## {k}. {r['id']}", "", f"- **verdadeira:** {y[i]}", f"- **prevista:** {pred[i]}",
               f"- **tipo:** {tipo}", "", f"**Título:** {r['titulo']}", "", str(r["resumo_pt"]), ""]
        folha.append({"n": k, "doc_id": r["id"], "escola_verdadeira": y[i], "escola_prevista": pred[i],
                      "categoria": "", "nota": ""})
    destino_texto.parent.mkdir(parents=True, exist_ok=True)
    destino_texto.write_text("\n".join(md) + "\n", encoding="utf-8")
    pd.DataFrame(folha).to_csv(destino_folha, index=False)
    return len(erros), n


# ----------------------------------------------------------------------------- principal
def _git(*args):
    """Corre um comando git e devolve o que ele escreve (por exemplo, o commit atual).
    Usada pelo executar, para ligar os resultados a um commit e recusar correr com alterações por fazer commit."""
    return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()


OUT_REPRODUCAO = Path("results/reproducao")


def executar(cfg, modo):
    """Corre a avaliação no modo pedido e devolve (pasta, tabela): treina no dev, processa e avalia o teste,
    compara os modelos, conta o mesmo autor e sorteia as falhas. Chamada pelo main() ('final' ou 'ensaio') e
    pelo reproduce.py ('reproducao'); o modo 'final' só corre uma vez."""
    # Modos:
    # - 'final': uma vez, a pedido de um membro (results/teste/ e a folha da F9);
    # - 'ensaio': só com o dev, sem ler o teste (data/interim/);
    # - 'reproducao': a mesma avaliação, outra vez, para o reproduce.py verificar que se reproduz
    #   (results/reproducao/). Os modelos são os mesmos; o resultado oficial continua a ser o do 'final'.
    assert modo in ("final", "ensaio", "reproducao")
    seed, n_boot = cfg["seed"], cfg["classificacao"]["final"]["n_bootstrap"]
    t_inicio = time.time()
    if modo == "final":
        out, folha, texto_falhas = OUT_FINAL, FALHAS_FINAL, TEXTO_FALHAS_FINAL
        if (out / "tabela_principal.csv").exists() or folha.exists():
            raise SystemExit("a avaliação final no teste já foi feita: só se faz uma vez")
        if _git("status", "--porcelain", "--untracked-files=no"):
            raise SystemExit("há alterações por fazer commit: a avaliação tem de ficar ligada a um commit")
    elif modo == "ensaio":
        out = OUT_ENSAIO
        folha, texto_falhas = out / "falhas.csv", out / "falhas_teste.md"
    else:
        out, folha, texto_falhas = OUT_REPRODUCAO, None, None
    commit = _git("rev-parse", "HEAD")

    dev, Xs_dev = representacoes(cfg)
    assert SEM_LIMPEZA not in dev.columns, "o texto sem limpeza nunca entra nos modelos"
    assert dev["escola"].notna().all(), "documento do dev sem rótulo"
    escolas = dev["escola"].value_counts().index.tolist()
    grandes = [e for e in escolas if e not in cfg["classificacao"]["classes_pequenas"]]
    y_dev = dev["escola"].to_numpy()

    if modo != "ensaio":
        teste = load_test(final=True)
        assert not set(teste["id"]) & set(dev["id"]), "documentos no dev e no teste"
        X_tr, y_tr, ids_tr = Xs_dev, y_dev, dev["id"].tolist()
    else:
        tr, va = folds(dev, cfg["cv"]["n_folds"], seed)[0]
        va = np.sort(np.random.default_rng(seed).choice(va, size=min(cfg["classificacao"]["final"]["n_ensaio"],
                                                                      len(va)), replace=False))
        teste = dev.iloc[va].reset_index(drop=True)
        X_tr, y_tr, ids_tr = {k: _linhas(v, tr) for k, v in Xs_dev.items()}, y_dev[tr], dev["id"].iloc[tr].tolist()
    assert SEM_LIMPEZA not in teste.columns, "o texto sem limpeza nunca entra nos modelos"
    assert teste["escola"].notna().all() and set(teste["escola"]) <= set(escolas), "rótulo em falta ou desconhecido"
    origem = " (ensaio, do dev)" if modo == "ensaio" else ""
    print(f"treino: {len(y_tr)} documentos; teste{origem}: {len(teste)}")

    print("a processar o teste (spaCy e embeddings)…", flush=True)
    X_te, tempos = preparar(teste, cfg, carregar_spacy(), carregar_codificador(cfg["representacoes"]["embeddings"]))
    assert list(X_te["tfidf_embeddings"].columns) == list(Xs_dev["tfidf_embeddings"].columns), "atributo inesperado"
    if modo == "ensaio":   # o processamento de raiz tem de dar o mesmo que a cache do dev
        iguais = sum(a == b for a, b in zip(X_te["texto"], _linhas(Xs_dev["texto"], va)))
        cos = (X_te["embeddings"] * Xs_dev["embeddings"][va]).sum(axis=1)
        print(f"verificação: termos iguais à cache em {iguais}/{len(va)}; cosseno com a cache: mín {cos.min():.6f}")
        assert iguais == len(va), "os termos calculados de raiz diferem da cache do dev"
        assert cos.min() > 0.999, "os embeddings calculados de raiz diferem da cache do dev"

    y_te, mask_teses = teste["escola"].to_numpy(), ~teste["relatorio_estagio"].to_numpy()
    tabela, por_escola, prev = avaliar_modelos(cfg, X_tr, y_tr, X_te, y_te, mask_teses, escolas, grandes)
    principal = cfg["classificacao"]["modelo_analises"]
    comparacoes = pd.DataFrame([{"modelo_a": principal, "modelo_b": b,
                                 **paired_bootstrap(y_te, prev[principal], prev[b], escolas, seed, n_boot)}
                                for b in prev if b != principal]).round(4)

    autores = sem_autor = None
    if Path(cfg["harvest"]["raw_dir"]).exists():   # sem os dados em bruto (corpus copiado), salta-se
        print("a medir o mesmo autor nos dois lados (dados em bruto)…", flush=True)
        autores, afetados = mesmo_autor(cfg, ids_tr, teste["id"].tolist())
        m = ~teste["id"].isin(afetados).to_numpy()
        sem_autor = _com_ic("f1_macro", bootstrap_ci(y_te[m], prev[principal][m], escolas, seed, n_boot).loc["f1_macro"])

    out.mkdir(parents=True, exist_ok=True)
    tabela.to_csv(out / "tabela_principal.csv", index=False)
    por_escola.to_csv(out / "f1_por_escola.csv", index=False)
    comparacoes.to_csv(out / "comparacoes.csv", index=False)
    for nome, pred in prev.items():
        confusion(y_te, pred, escolas, normalize=None).to_csv(out / f"confusao_{nome}.csv")
    confusion(y_te, prev[principal], escolas).round(3).to_csv(out / f"confusao_{principal}_normalizada.csv")
    n_erros, n_falhas = int((y_te != prev[principal]).sum()), 0
    if folha is not None:
        n_erros, n_falhas = folha_falhas(cfg, teste, y_te, prev[principal], texto_falhas, folha)

    n_te = len(teste)
    notas = {"final": "teste usado uma vez; mudar os modelos depois disto invalida o teste",
             "ensaio": "ensaio só no dev (o fold 1 faz de teste); estes números não contam",
             "reproducao": "reprodução da avaliação final com os mesmos modelos; o oficial está em results/teste/"}
    info = {"data": dt.datetime.now().isoformat(timespec="seconds"), "commit": commit, "modo": modo, "seed": seed,
            "n_bootstrap": n_boot, "documentos_treino": len(y_tr), "documentos_teste": n_te,
            "modelo_principal": principal, "texto": cfg["classificacao"]["texto"],
            "embeddings": cfg["representacoes"]["embeddings"]["modelo"],
            "preparacao_do_teste_s_por_1000_docs": {k: round(1000 * v / n_te, 1) for k, v in tempos.items()},
            "mesmo_autor": autores, "f1_macro_principal_sem_autores_no_treino": sem_autor,
            "analise_de_falhas": {"erros_do_principal": n_erros, "sorteados": n_falhas, "folha": str(folha)},
            "duracao_min": round((time.time() - t_inicio) / 60, 1), "nota": notas[modo]}
    (out / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"\n{comparacoes.to_string(index=False)}")
    print(f"\nmesmo autor: {autores}\nF1-macro de {principal} sem esses documentos do teste: {sem_autor}")
    if folha is not None:
        print(f"análise de falhas: {n_falhas} de {n_erros} erros sorteados -> {folha} (texto em {texto_falhas})")
    if tabela["f1_macro"].max() > 0.95:
        print("\nALARME: F1-macro > 0,95. Procurar a fuga antes de aceitar o resultado.")
    print(f"\nresultados em {out}/ ({info['duracao_min']} min)")
    return out, tabela


def main():
    """Ponto de entrada (python -m src.classificacao.avaliacao_final --final | --ensaio): lê o config.yaml e chama
    o executar. O --final só corre a pedido de um membro do grupo, uma única vez; o --ensaio não lê o teste."""
    ap = argparse.ArgumentParser(description="Avaliação final da classificação no teste")
    modo = ap.add_mutually_exclusive_group(required=True)
    modo.add_argument("--final", action="store_true", help="avaliação no teste (uma vez, a pedido de um membro)")
    modo.add_argument("--ensaio", action="store_true", help="o mesmo código só com o dev, sem ler o teste")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    executar(cfg, "final" if args.final else "ensaio")


if __name__ == "__main__":
    main()
