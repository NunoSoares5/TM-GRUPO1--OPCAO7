"""Números do texto do artigo como macros LaTeX, lidos só de results/ e annotations/.

    python -m src.apresentacao.numeros        # -> results/tabelas/numeros.tex

Nenhum número é copiado à mão para o artigo. O texto usa estas macros (por exemplo,
\\fTesteSVC) em vez dos valores; se um resultado mudar, basta correr outra vez este script.
Vírgula decimal e espaço fino nos milhares, como nas outras tabelas. Nunca lê o corpus nem o teste.
"""
import json
from pathlib import Path

import pandas as pd

R = Path("results")
SAIDA = R / "tabelas" / "numeros.tex"


def dec(x, casas=3):
    """Escreve um número com vírgula decimal em LaTeX e `casas` casas: 0.845 -> '0{,}845'.
    Usada pelo main() em quase todas as macros e pelo delta e pelo ic."""
    return f"{float(x):.{casas}f}".replace(".", "{,}")


def inteiro(x):
    r"""Escreve um inteiro com espaço fino nos milhares, em LaTeX: 15312 -> '15\,312'.
    Usada pelo main(), nas contagens de documentos."""
    return f"{int(round(float(x))):,}".replace(",", "\\,")


def delta(x, casas=3):
    """Escreve uma diferença com sinal (+ ou $-$) e vírgula decimal, em LaTeX.
    Usada pelo main(), nas diferenças da ablação, do teste temporal e da silhueta."""
    s = dec(abs(x), casas)
    return ("+" if x >= 0 else "$-$") + s


def ler_json(caminho):
    """Lê um ficheiro JSON de results/ (caminho relativo a results/).
    Usada pelo main(), para os resumos de cada etapa."""
    return json.loads((R / caminho).read_text(encoding="utf-8"))


def ic(inf, sup, casas=3):
    """Escreve um intervalo de confiança como '[inf; sup]', com vírgula decimal em LaTeX.
    Usada pelo main(), nos IC95% do teste, da IE e da concordância."""
    return f"[{dec(inf, casas)}; {dec(sup, casas)}]"


def main():
    """Ponto de entrada (python -m src.apresentacao.numeros): lê os números do texto do artigo de results/ e
    annotations/ e escreve-os como macros LaTeX em results/tabelas/numeros.tex, para nenhum número ser copiado
    à mão. Nunca lê o corpus nem o teste."""
    m = {}

    # ---------------------------------------------------------------- dados (caracterização)
    funil = pd.read_csv(R / "caracterizacao/funil.csv").set_index("passo")["documentos"]
    m["nRecolhidos"] = inteiro(funil["registos recolhidos"])
    m["nComResumoPt"] = inteiro(funil["com resumo em português"])
    m["nResumoMin"] = inteiro(funil["resumo com >= 50 palavras"])
    m["nAcessoAberto"] = inteiro(funil["acesso em ['openAccess']"])
    m["nSemAcessoAberto"] = inteiro(funil["resumo com >= 50 palavras"] - funil["acesso em ['openAccess']"])
    m["nPeriodo"] = inteiro(funil["ano em 2012–2025"])
    m["nCorpus"] = inteiro(funil["com escola"])

    esc = pd.read_csv(R / "caracterizacao/escolas.csv").set_index("escola")
    m["nEscolas"] = str(len(esc) - 1)
    m["nDoutoramento"] = inteiro(esc.loc["total", "doutoramento"])
    m["nMestrado"] = inteiro(esc.loc["total", "mestrado"])
    m["pctEngenharia"] = dec(esc.loc["Escola de Engenharia", "% do total"], 1)
    m["nEnfermagem"] = inteiro(esc.loc["Escola Superior de Enfermagem", "total"])
    m["pctEnfermagem"] = dec(esc.loc["Escola Superior de Enfermagem", "% do total"], 1)
    m["nIIIBs"] = inteiro(esc.loc["Instituto de Investigação I3Bs", "total"])
    m["pctIIIBs"] = dec(esc.loc["Instituto de Investigação I3Bs", "% do total"], 1)

    ano = pd.read_csv(R / "caracterizacao/docs_por_ano.csv").set_index("ano")["total"]
    m["nAnoInicio"] = inteiro(ano.iloc[0])
    m["nAnoMax"] = inteiro(ano.max())
    m["anoMax"] = str(ano.idxmax())

    lic = pd.read_csv(R / "caracterizacao/licencas.csv").set_index("licenca")["%"]
    m["pctSemLicenca"] = dec(lic["não indicada"], 1)

    comp = pd.read_csv(R / "caracterizacao/comprimento_por_escola.csv").set_index("escola")["50%"]
    m["medianaPalavrasMin"] = inteiro(comp.min())
    m["medianaPalavrasMax"] = inteiro(comp.max())

    zipf = ler_json("caracterizacao/zipf.json")
    m["zipfTokens"] = inteiro(zipf["tokens"])
    m["zipfVocabulario"] = inteiro(zipf["vocabulario"])
    m["zipfDeclive"] = "$-$" + dec(abs(zipf["declive"]), 2)
    m["zipfRquad"] = dec(zipf["r2"], 3)
    m["zipfPctHapax"] = dec(zipf["hapax_%_vocabulario"], 1)

    ao = pd.read_csv(R / "caracterizacao/ortografia_ao90.csv")
    col = ao.columns[1]
    m["pctPreAOinicio"] = dec(ao[col].iloc[0], 1)
    m["pctPreAOfim"] = dec(ao[col].iloc[-1], 1)

    var = ler_json("caracterizacao/variante.json")
    m["pctBRmin"] = dec(var["margem_2"]["%"]["PT-BR"], 1)
    m["pctBRmax"] = dec(var["maioria"]["%"]["PT-BR"], 1)
    m["pctBRdoutMin"] = dec(var["margem_2"]["%_PT-BR_por_tipo"]["doutoramento"], 1)
    m["pctBRdoutMax"] = dec(var["maioria"]["%_PT-BR_por_tipo"]["doutoramento"], 1)

    dup = ler_json("caracterizacao/duplicados.json")
    m["nGruposDuplicados"] = str(dup["grupos_com_mais_de_um_documento"])

    ruido = ler_json("caracterizacao/ruido.json")
    m["nMojibake"] = inteiro(ruido["resumos_com_mojibake"])
    m["nHifen"] = inteiro(ruido["resumos_com_hifen_partido_possivel"])
    m["nMencoes"] = inteiro(ruido["documentos_selecionados_com_mencoes_removidas"])
    m["nSoIngles"] = inteiro(ruido["registos_so_com_resumo_en"])

    # ---------------------------------------------------------------- pré-processamento e representações
    pre = ler_json("preprocessamento/preprocessamento.json")
    m["nDev"] = inteiro(pre["documentos_dev"])
    m["nParesAO"] = inteiro(pre["ao90"]["pares_na_lista"])
    m["pctResumosAO"] = dec(pre["ao90"]["resumos_com_substituicoes_%"], 1)
    m["nStopwords"] = inteiro(pre["stopwords_nltk"])

    voc = pd.read_csv(R / "preprocessamento/vocabulario_por_etapa.csv")
    v = voc.set_index("etapa")["vocabulario"]
    m["vocBruto"] = inteiro(v.iloc[0])
    m["vocTokens"] = inteiro(v.iloc[1])
    m["vocStopwords"] = inteiro(v.iloc[3])
    m["vocStem"] = inteiro(v.iloc[4])
    m["vocLema"] = inteiro(v.iloc[5])
    m["pctVocTokens"] = dec(abs(voc["vocabulario_vs_anterior_%"].iloc[1]), 1)
    m["pctVocStem"] = dec(abs(voc["vocabulario_vs_anterior_%"].iloc[4]), 1)
    m["pctVocLema"] = dec(abs(voc["vocabulario_vs_anterior_%"].iloc[5]), 1)

    rep = ler_json("representacoes/resumo.json")
    m["nColunasTfidf"] = inteiro(rep["tfidf"]["colunas"])
    m["dimEmb"] = str(rep["embeddings"]["dimensao"])
    m["blocosPorDoc"] = dec(rep["embeddings"]["blocos_por_doc"], 2)
    m["tokensMediana"] = inteiro(rep["embeddings"]["tokens_por_resumo_mediana"])
    m["pctMaisDeUmBloco"] = dec(rep["embeddings"]["resumos_com_mais_de_um_bloco_%"], 1)
    m["vizTfidf"] = dec(100 * rep["vizinho_mesma_escola"]["tfidf"], 1)
    m["vizEmb"] = dec(100 * rep["vizinho_mesma_escola"]["embeddings"], 1)
    m["vizAcaso"] = dec(100 * rep["vizinho_mesma_escola"]["acaso"], 1)

    # ---------------------------------------------------------------- classificação: CV, ablação, temporal
    cv = pd.read_csv(R / "classificacao/cv.csv").set_index("modelo")
    nomes = {"baseline_maioritaria": "Maj", "baseline_estratificada": "Estr", "complement_nb": "NB",
             "regressao_logistica": "RL", "linear_svc": "SVC", "regressao_logistica_embeddings": "RLEmb",
             "linear_svc_tfidf_embeddings": "SVCEmb"}
    for k, n in nomes.items():
        m[f"fCV{n}"] = f"{dec(cv.loc[k, 'f1_macro_mean'])} $\\pm$ {dec(cv.loc[k, 'f1_macro_std'])}"

    abl = pd.read_csv(R / "classificacao/ablacao.csv")
    d = dict(zip(abl["variante"], zip(abl["delta_vs_completo_mean"], abl["delta_vs_completo_std"],
                                      abl["folds_acima_do_completo"])))

    def ab(chave, nome):
        """Escreve as duas macros de uma variante da ablação: a diferença para o modelo completo (média ± dp) e o
        nº de folds acima dele. Usada só dentro do main(), uma vez por variante."""
        mu, sd, acima = next(v for k, v in d.items() if k.startswith(chave))
        m[f"abl{nome}"] = f"{delta(mu)} $\\pm$ {dec(sd)}"
        m[f"abl{nome}Folds"] = str(int(acima))

    ab("resumo + título", "Titulo")
    ab("sem stemming nem lemas", "Tokens")
    ab("sem stopwords", "Stopwords")
    ab("SEM remoção das menções", "Mencoes")
    ab("treino e validação só com teses", "Teses")
    ab("sem normalização AO90", "AO")
    ab("stemming RSLP", "Stem")

    tmp = ler_json("classificacao/temporal_info.json")
    m["fTemporal"] = dec(tmp["f1_temporal"])
    m["fAleatoria"] = f"{dec(tmp['f1_aleatoria_media'])} $\\pm$ {dec(tmp['f1_aleatoria_dp'])}"
    m["fAleatoriaMin"] = dec(tmp["f1_aleatoria_min_max"][0])
    tpe = pd.read_csv(R / "classificacao/temporal_por_escola.csv", index_col=0)
    m["perdaMedicina"] = delta(tpe.loc["Escola de Medicina", "temporal_menos_aleatoria"])
    pct = tpe["% validação temporal"]
    m["pctEcoTreino"] = dec(100 * tpe.loc["Escola de Economia, Gestão e Ciência Política", "% treino temporal"], 1)
    m["pctEcoVal"] = dec(100 * pct["Escola de Economia, Gestão e Ciência Política"], 1)

    # ---------------------------------------------------------------- teste
    tab = pd.read_csv(R / "teste/tabela_principal.csv").set_index("modelo")
    for k, n in nomes.items():
        r = tab.loc[k]
        m[f"fTeste{n}"] = dec(r["f1_macro"])
        m[f"icTeste{n}"] = ic(r["f1_macro_ic95_inf"], r["f1_macro_ic95_sup"])
    # hiperparâmetros escolhidos na CV (coluna parametros da tabela principal)
    for k, n in nomes.items():
        p = json.loads(tab.loc[k, "parametros"])
        partes = []
        for chave, valor in p.items():
            nome = chave.split("__")[-1]
            nome = {"alpha": "$\\alpha$", "C": "$C$", "max_df": "\\texttt{max\\_df}"}.get(nome, nome)
            partes.append(f"{nome}~=~{f'{float(valor):g}'.replace('.', '{,}')}")
        m[f"hp{n}"] = ", ".join(partes) if partes else "sem hiperparâmetros"
    m["accTesteSVC"] = dec(tab.loc["linear_svc", "accuracy"])
    m["fTesteSVCteses"] = dec(tab.loc["linear_svc", "f1_macro_so_teses"])
    m["fTesteSVCrelatorios"] = dec(tab.loc["linear_svc", "f1_macro_so_relatorios"])
    m["fTesteSVCsemPequenas"] = dec(tab.loc["linear_svc", "f1_macro_sem_pequenas"])

    comp = pd.read_csv(R / "teste/comparacoes.csv").set_index("modelo_b")
    for k, n in [("regressao_logistica", "RL"), ("linear_svc_tfidf_embeddings", "SVCEmb"),
                 ("complement_nb", "NB"), ("regressao_logistica_embeddings", "RLEmb")]:
        r = comp.loc[k]
        sinal = lambda x: ("$-$" if x < 0 else "") + dec(abs(x))  # noqa: E731
        m[f"difSVC{n}"] = f"{delta(r['diferenca'])} [{sinal(r['ic_inf'])}; {sinal(r['ic_sup'])}]"

    f1e = pd.read_csv(R / "teste/f1_por_escola.csv")
    f1e = f1e[f1e["modelo"] == "linear_svc"].set_index("escola")
    grandes = f1e.drop(index="Instituto de Investigação I3Bs")
    m["fEscolaMin"] = dec(grandes["f1"].min())
    m["escolaMin"] = grandes["f1"].idxmin()
    m["fEscolaMax"] = dec(grandes["f1"].max())
    m["escolaMax"] = grandes["f1"].idxmax()
    i3 = f1e.loc["Instituto de Investigação I3Bs"]
    m["fIIIBs"] = f"{dec(i3['f1'])} {ic(i3['ic95_inf'], i3['ic95_sup'])}"
    m["nIIIBsTeste"] = inteiro(i3["documentos_teste"])

    info = ler_json("teste/info.json")
    m["nTreino"] = inteiro(info["documentos_treino"])
    m["nTeste"] = inteiro(info["documentos_teste"])
    m["dataTeste"] = info["data"][:10]
    m["commitTeste"] = info["commit"][:7]
    m["nBootstrap"] = inteiro(info["n_bootstrap"])
    m["nMesmoAutor"] = inteiro(info["mesmo_autor"]["documentos_do_teste_com_autor_no_treino"])
    sa = info["f1_macro_principal_sem_autores_no_treino"]
    m["fSemMesmoAutor"] = f"{dec(sa['f1_macro'])} {ic(sa['f1_macro_ic95_inf'], sa['f1_macro_ic95_sup'])}"
    m["nErrosSVC"] = inteiro(info["analise_de_falhas"]["erros_do_principal"])
    m["nFalhasLidas"] = inteiro(info["analise_de_falhas"]["sorteados"])

    rp = pd.read_csv(R / "reproducao/tabela_principal.csv").set_index("modelo")
    dif = (rp["f1_macro"] - tab["f1_macro"]).abs()
    m["nModelosIguais"] = str(int((dif < 5e-4).sum()))
    m["nModelos"] = str(len(dif))
    m["fReproRLEmb"] = dec(rp.loc["regressao_logistica_embeddings", "f1_macro"])

    # ---------------------------------------------------------------- tópicos
    sel = pd.read_csv(R / "topicos/selecao_k.csv")
    bt = sel[sel["modelo"].str.startswith("BERTopic")]
    lda = sel[sel["modelo"] == "LDA"]
    m["cvBTmin"], m["cvBTmax"] = dec(bt["c_v"].min()), dec(bt["c_v"].max())
    m["cvLDAmin"], m["cvLDAmax"] = dec(lda["c_v"].min()), dec(lda["c_v"].max())
    m["kMaxCV"] = str(int(bt.loc[bt["c_v"].idxmax(), "k"]))
    assert int(lda.loc[lda["c_v"].idxmax(), "k"]) == int(m["kMaxCV"])
    m["npmiBTk"] = dec(bt.set_index("k").loc[15, "c_npmi"])
    m["silMin"], m["silMax"] = dec(bt["silhueta"].min()), dec(bt["silhueta"].max())
    m["kMin"], m["kMax"] = str(int(sel["k"].min())), str(int(sel["k"].max()))

    res = ler_json("topicos/final_bertopic_k15/resumo.json")
    m["kTopicos"] = str(res["k"])
    m["cvFinal"] = dec(res["coerencia_cv_media"])
    m["nmiFinal"] = dec(res["nmi_escola"], 2)
    m["ariFinal"] = dec(res["ari_escola"], 2)
    m["nTendFDR"] = str(res["tendencias_significativas"])
    m["nTendFDRsemRel"] = str(res["tendencias_significativas_sem_relatorios"])

    top = pd.read_csv(R / "topicos/final_bertopic_k15/topicos.csv")
    m["nTopicoMin"], m["nTopicoMax"] = inteiro(top["n_docs"].min()), inteiro(top["n_docs"].max())

    tend = pd.read_csv(R / "topicos/final_bertopic_k15/tendencias.csv")
    m["nTendP"] = str(int((tend["p"] < 0.05).sum()))
    m["nTendPsemRel"] = str(int((tend["p_sem_relatorios"] < 0.05).sum()))
    t0 = tend.set_index("topico").loc[0]
    m["tZeroInicio"] = dec(t0["proporcao_inicio_%"], 1)
    m["tZeroFim"] = dec(t0["proporcao_fim_%"], 1)
    m["tZeroQ"] = dec(t0["q_fdr"])
    m["tZeroQsemRel"] = dec(t0["q_fdr_sem_relatorios"])

    sil = ler_json("topicos/silhueta/resumo.json")
    m["silFinal"] = dec(sil["silhueta_original_cosseno"]["todos"])
    m["silNeg"] = dec(sil["silhueta_original_cosseno"]["pct_documentos_negativos"], 1)
    m["silUMAP"] = dec(sil["silhueta_umap_euclidiana"]["todos"])
    m["cosMedio"] = dec(sil["similaridade_cosseno_media_entre_pares"], 2)
    spt = pd.read_csv(R / "topicos/silhueta/silhueta_por_topico.csv")
    m["silTopMax"] = dec(spt["silhueta_original_media"].max(), 2)
    m["silTopMin"] = delta(spt["silhueta_original_media"].min(), 2)

    rot = pd.read_csv("annotations/topicos_rotulos_final.csv")
    conc = rot["concordancia"].value_counts()
    m["nRotSim"], m["nRotParcial"] = str(conc.get("sim", 0)), str(conc.get("parcial", 0))
    m["nRotNao"] = str(len(rot) - conc.get("sim", 0) - conc.get("parcial", 0))
    m["pctRotEstrita"] = dec(100 * conc.get("sim", 0) / len(rot), 0)
    m["pctRotParcial"] = dec(100 * (conc.get("sim", 0) + conc.get("parcial", 0)) / len(rot), 0)

    # ---------------------------------------------------------------- extração de informação
    ie = pd.read_csv(R / "ie/avaliacao.csv")
    for corr, c in [("exata", "Ex"), ("parcial", "Par")]:
        sub = ie[ie["correspondencia"] == corr].set_index("tipo")
        for tipo in ["ORG", "LOC", "METODO", "AMOSTRA", "total"]:
            nome = {"METODO": "MET", "AMOSTRA": "AMO", "total": "Tot"}.get(tipo, tipo)
            m[f"ie{c}{nome}"] = dec(sub.loc[tipo, "F1"])
        lo, hi = sub.loc["total", "F1_ic95"].split("–")
        m[f"ieIC{c}"] = ic(lo, hi)
    tot = ie[(ie["correspondencia"] == "exata") & (ie["tipo"] == "total")].iloc[0]
    m["iePrecTot"], m["ieRecTot"] = dec(tot["P"]), dec(tot["R"])
    m["nOuro"] = inteiro(tot["ouro"])
    loc = ie[(ie["correspondencia"] == "exata") & (ie["tipo"] == "LOC")].iloc[0]
    m["iePrecLOC"], m["ieRecLOC"], m["ieLOCprev"] = dec(loc["P"]), dec(loc["R"]), inteiro(loc["previstas"])
    m["ieLOCouro"] = inteiro(loc["ouro"])

    dv = pd.read_csv(R / "ie/desenvolvimento_v2.csv").set_index(["correspondencia", "tipo"])
    m["ieDevEx"] = dec(dv.loc[("exata", "total"), "F1"])
    m["ieDevPar"] = dec(dv.loc[("parcial", "total"), "F1"])
    m["ieDevPrec"] = dec(dv.loc[("exata", "total"), "P"])
    dv1 = pd.read_csv(R / "ie/desenvolvimento_v1.csv").set_index(["correspondencia", "tipo"])
    m["ieDevVumEx"] = dec(dv1.loc[("exata", "total"), "F1"])

    cc = pd.read_csv(R / "ie/concordancia.csv")
    for corr, c in [("exata", "Ex"), ("parcial", "Par")]:
        sub = cc[cc["correspondencia"] == corr].set_index("tipo")
        m[f"conc{c}"] = dec(sub.loc["total", "F1"])
        lo, hi = sub.loc["total", "F1_ic95"].split("–")
        m[f"concIC{c}"] = ic(lo, hi)
    sub = cc[cc["correspondencia"] == "exata"].set_index("tipo")
    m["concMET"] = dec(sub.loc["METODO", "F1"])
    m["concORG"] = dec(sub.loc["ORG", "F1"])

    pr = ler_json("ie/prototipo.json")
    for tipo, nome in [("ORG", "ORG"), ("LOC", "LOC"), ("METODO", "MET"), ("AMOSTRA", "AMO")]:
        m[f"proto{nome}"] = dec(pr["%_documentos_com_pelo_menos_uma"][tipo], 1)

    # ---------------------------------------------------------------- custo
    cu = pd.read_csv(R / "custo/custo.csv").set_index("tarefa")
    m["treinoSVC"] = dec(cu.loc["linear_svc", "treino_s"], 1)
    m["treinoRL"] = dec(cu.loc["regressao_logistica", "treino_s"], 0)
    m["memRL"] = inteiro(cu.loc["regressao_logistica", "memoria_acima_da_base_mb"])
    m["memSVC"] = inteiro(cu.loc["linear_svc", "memoria_acima_da_base_mb"])
    m["ieSegPorMil"] = dec(cu.loc["ie", "inferencia_s_por_1000_docs"], 0)
    m["picoMemGB"] = dec(cu["pico_memoria_mb"].max() / 1024, 1)
    m["embSegPorMil"] = dec(info["preparacao_do_teste_s_por_1000_docs"]["embeddings_s"], 0)
    m["spacySegPorMil"] = dec(info["preparacao_do_teste_s_por_1000_docs"]["termos_s"], 0)
    cinfo = ler_json("custo/info.json")
    m["cpusCusto"] = str(cinfo["maquina"]["cpus_logicos"])
    m["ramCusto"] = dec(cinfo["maquina"]["ram_gb"], 0)

    # ---------------------------------------------------------------- análise de falhas
    fa = pd.read_csv(R / "falhas/categorias.csv").set_index("categoria")
    m["nFalhasInter"] = str(int(fa.loc["interdisciplinaridade", "casos"]))
    m["pctFalhasInter"] = dec(fa.loc["interdisciplinaridade", "%"], 1)
    m["nFalhasTema"] = str(int(fa.loc["tema típico da escola prevista", "casos"]))
    m["nFalhasVocab"] = str(int(fa.loc["vocabulário técnico partilhado", "casos"]))
    m["nFalhasRelat"] = str(int(fa.loc["relatório de estágio / projeto", "casos"]))
    m["nFalhasCurto"] = str(int(fa.loc["resumo curto ou genérico", "casos"]))
    m["nFalhasIIIBs"] = str(int(fa.loc["unidade transversal (I3Bs)", "casos"]))

    # ---------------------------------------------------------------- escrita
    for nome in m:
        assert nome.isalpha(), f"nome de macro inválido: {nome}"
    linhas = ["% Gerado por python -m src.apresentacao.numeros a partir de results/. Não editar à mão.",
              "\\providecommand{\\xspace}{}"]
    linhas += [f"\\newcommand{{\\{k}}}{{{v}\\xspace}}" for k, v in m.items()]
    SAIDA.write_text("\n".join(linhas) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(m)} macros -> {SAIDA}")


if __name__ == "__main__":
    main()
