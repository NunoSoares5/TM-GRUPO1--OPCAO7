"""Constrói o corpus a partir do XML bruto do RepositóriUM (fase F2 do PLANO.md).

Uma linha por tese ou dissertação, com o resumo em português, a escola normalizada e colunas
para os filtros da secção 8 do plano (tipo, ano, acesso, relatório de estágio). Os nomes de
autores e orientadores e a nota final nunca são lidos.

A escola vem de sdum.uoei; quando falta, vem da comunidade de escola a que o registo pertence
(nomes em data/raw/sets.json). As designações são normalizadas com corpus.escolas do config.yaml.

Do resumo, do título e das palavras-chave são removidas as menções que revelam o rótulo: nomes de
escolas, departamentos e centros, e nomes de cursos ("Mestrado em …", especialização, siglas). A
coluna resumo_pt_sem_limpeza guarda o resumo antes desta remoção, só para medir a fuga na ablação;
o src.dados.split só a devolve quando é pedida explicitamente.

Uso (a partir da raiz do repositório):
    python -m src.dados.build_corpus --listar-escolas   # designações encontradas, para o mapeamento
    python -m src.dados.build_corpus                    # constrói data/processed/corpus.parquet
"""
import argparse
import collections
import html
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from langdetect import DetectorFactory, detect_langs
from langdetect.lang_detect_exception import LangDetectException
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer

from src.dados.harvest import read_manifest

OAI = "{http://www.openarchives.org/OAI/2.0/}"
DIM = "{http://www.dspace.org/xmlns/dspace/dim}"

DetectorFactory.seed = 0  # sem isto o langdetect dá resultados diferentes entre execuções

# Nomes de cursos ("Mestrado em Ensino de Inglês …") revelam o curso e, logo, a escola.
# Antes apagava-se tudo até à pontuação seguinte, o que levava conteúdo ("… e teve como objetivo
# estudar …") e parava no ponto de "1.º" (docs/registo_ia.md, 6 nov). Agora apaga-se:
#   1. um nome de curso conhecido (tirado de thesis.degree.name), mais as palavras com maiúscula que
#      se lhe sigam;
#   2. senão, só a sequência de palavras com maiúscula a seguir a "Mestrado em";
#   3. a especialização ("área de especialização em …", "ramo de …") e as siglas de curso (MIEGI).
PREFIXO_CURSO = (r"(?i:\b(?:mestrado|doutoramento|programa\s+doutoral|doctoral\s+program(?:me)?)"
                 r"(?:\s+integrado)?\s+(?:em|de|in)\s+)")
PREFIXO_ESPEC = r"(?i:(?:na\s+)?(?:área\s+de\s+)?especializa[çc][ãa]o\s+(?:em|de|in)\s+|ramo\s+(?:de|em)\s+)"
PREFIXO_AREA_ESPEC = r"(?i:(?:na\s+)?área\s+de\s+especializa[çc][ãa]o\s+(?:em|de)\s+)"
PALAVRA = r"(?:[A-ZÁÉÍÓÚÂÊÔÃÕÇ][\w’'-]*|\d+\s?\.?\s?[ºª°]|[IVX]+)"   # "Ensino", "1.º", "II"
LIGACAO = r"(?:de|do|da|dos|das|e|em|no|na|nos|nas|para|à|ao|of|and|in|the|for)"
MAIS_PALAVRAS = rf"(?:\s+(?:{LIGACAO}\s+)*{PALAVRA})*"               # " do Ensino Básico e de Português"
NOME_PROPRIO = PALAVRA + MAIS_PALAVRAS
RE_SIGLA_CURSO = re.compile(r"\bMI[Ee][A-Z][A-Za-z]{0,6}\b|\bMAP-[a-z]{1,6}\b")   # MIEGI, MIEC, MAP-i
# Em thesis.degree.name: "Dissertação de mestrado em X (área de especialização em Y)"
RE_GRAU_CURSO = re.compile(r"(?i)(?:mestrado(?:\s+integrado)?|doutoramento|programa\s+doutoral|"
                           r"doctoral\s+program(?:me)?)\s+(?:em|in|de)\s+([^()]+)")
RE_GRAU_ESPEC = re.compile(r"(?i)(?:especializa[çc][ãa]o|specialization\s+area)\s+(?:em|in)\s+([^()]+)")


def clean_set_name(name):
    """Limpa o nome de um set: tira o prefixo '<a)>' e a parte em inglês depois de ' | '.
    Usada pelo build, pelo list_schools e pelo unit_names, para comparar os nomes com o mapeamento das escolas.
    Exemplo: '<a)>Escola de Economia e Gestão | School of ...' -> 'Escola de Economia e Gestão'."""
    return re.sub(r"^<\w\)>", "", name.split(" | ")[0]).strip()


RE_UNIDADE = re.compile(r"(Departamento|Departmento|Centro|Instituto de Investigação|Laboratório)\b")


def unit_names(set_names):
    """Devolve os nomes dos departamentos, centros e laboratórios da UMinho, tirados das comunidades.
    Usada pelo build (e pela demo) para os juntar à regex das escolas: indicam a escola tal como o nome
    dela, por isso também são removidos do texto."""
    names = set()
    for spec, name in set_names.items():
        name = clean_set_name(name).replace("\u200b", "")  # espaço de largura zero num nome
        if not (spec.startswith("com_") and RE_UNIDADE.match(name)):
            continue
        for part in re.split(r" / | & ", name):  # 'Centro de Física & Departamento de Física'
            # Os resumos não usam a sigla nem o sufixo: '(MEtRICs)', '- UMinho', 'da Universidade do Minho'
            part = re.sub(r"\s*\([^)]*\)$|\s*[-–]\s*(?:UMinho|LIP Minho)$|\s+da Universidade do Minho$",
                          "", part.strip())
            names |= {part, part.replace("Electr", "Eletr")}  # grafia AO90 nos resumos
    return names


def read_records(raw_dir, sets):
    """Percorre as páginas XML guardadas e devolve, um a um, (identificador, tipo, setSpecs, campos) dos
    registos não apagados; os campos ficam num dicionário 'mdschema.element.qualifier' -> lista de valores.
    Usada pelo build, pelo list_schools, pela demo e pela avaliação final (contagem do mesmo autor)."""
    for set_spec, tipo in sets.items():
        for page in sorted((Path(raw_dir) / set_spec).glob("page_*.xml")):
            for rec in ET.parse(page).getroot().iter(f"{OAI}record"):
                header = rec.find(f"{OAI}header")
                if header.get("status") == "deleted":
                    continue
                fields = collections.defaultdict(list)
                for f in rec.iter(f"{DIM}field"):
                    if f.text and f.text.strip():
                        key = ".".join(p for p in (f.get("mdschema"), f.get("element"), f.get("qualifier")) if p)
                        fields[key].append(f.text.strip())
                sets_rec = [s.text for s in header.findall(f"{OAI}setSpec")]
                yield header.findtext(f"{OAI}identifier"), tipo, sets_rec, fields


def first(fields, key):
    """Devolve o primeiro valor de um campo do registo, ou None se o campo não existir.
    Usada pelo build e pelo list_schools, porque cada campo é uma lista (pode repetir-se)."""
    values = fields.get(key)
    return values[0] if values else None


def detect_lang(text):
    """Deteta a língua de um resumo e devolve (língua mais provável, probabilidade de 'pt').
    Usada pelo build para escolher o resumo em português, porque o atributo lang do XML não é fiável.
    Só olha para os primeiros 1000 caracteres, que chegam e é bem mais rápido."""
    try:
        langs = detect_langs(text[:1000])
    except LangDetectException:  # texto sem letras
        return None, 0.0
    if not langs:
        return "unknown", 0.0
    return langs[0].lang, next((l.prob for l in langs if l.lang == "pt"), 0.0)


def year(date):
    """Extrai o ano (os primeiros 4 dígitos) de uma data como '2015-07-21'; devolve None se não houver.
    Usada pelo build para a coluna 'ano'; o intervalo 2012–2025 aplica-se depois, no funil."""
    m = re.match(r"\d{4}", date or "")
    return int(m.group()) if m else None


def clean_text(text):
    """Converte as entidades HTML ('&apos;' aparece no texto original) e junta as quebras de linha do PDF num espaço.
    Usada pelo build (resumos, título, palavras-chave) e pela demo. Tem de vir antes do strip_label_mentions:
    'Mestrado em Estudos\\r\\nInterculturais' partia a regex."""
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def degree_names(graus):
    """Tira os nomes de curso e de especialização do campo thesis.degree.name de todos os registos.
    Usada pelo build (e pela demo) para construir as regex de remoção; devolve-os do mais longo para o mais
    curto, porque a alternativa mais longa tem de ser tentada primeiro."""
    names = set()
    for grau in graus:
        for rx in (RE_GRAU_CURSO, RE_GRAU_ESPEC):
            for m in rx.finditer(grau):
                name = re.sub(r"\s*\.?\s*[º°]", "º", re.sub(r"\s+", " ", m.group(1))).strip(" ,.;:-/")
                if len(name) >= 3:
                    names.add(name)
    return sorted(names, key=len, reverse=True)


def _flex(name):
    """Transforma um nome de curso numa regex tolerante: espaços flexíveis e '1º' / '1.º' / '1 º'.
    Usada só pelo course_regexes, para cada nome conhecido ('Ensino do 1º Ciclo' -> regex)."""
    return re.escape(name).replace(r"\ ", r"\s+").replace("º", r"\s?\.?\s?[º°]")


def course_regexes(names):
    """Constrói as 4 regex de remoção dos cursos, pela ordem em que são aplicadas: curso conhecido, palavras
    com maiúscula a seguir a 'Mestrado em', especialização e siglas (ver o comentário de PREFIXO_CURSO).
    Usada pelo build e pela demo."""
    known = rf"(?i:{'|'.join(_flex(n) for n in names)})(?!\w)"
    return [
        re.compile(PREFIXO_CURSO + known + MAIS_PALAVRAS),
        re.compile(PREFIXO_CURSO + NOME_PROPRIO),
        re.compile(rf",?\s*\(?\s*(?:{PREFIXO_ESPEC}{known}|{PREFIXO_AREA_ESPEC}{NOME_PROPRIO})\s*\)?"),
        RE_SIGLA_CURSO,
    ]


def strip_label_mentions(text, re_escolas, re_cursos):
    """Remove de um texto os nomes de escolas, departamentos e centros e os nomes de cursos.
    Usada pelo build (resumo, título, palavras-chave) e pela demo; devolve (texto limpo, nº de remoções)."""
    text, n = re_escolas.subn(" ", text)
    for rx in re_cursos:
        text, k = rx.subn(" ", text)
        n += k
    return re.sub(r"\s{2,}", " ", text).strip(), n


def near_duplicate_groups(texts, threshold, chunk=500):
    """Dá a cada documento o nº do seu grupo de quase-duplicados: componentes ligadas do grafo cujas arestas
    são os pares com cosseno TF-IDF >= threshold. Usada pelo build (coluna grupo_dup); a divisão dev/teste
    e os folds da CV nunca separam um grupo."""
    X = TfidfVectorizer(sublinear_tf=True).fit_transform(texts)
    rows, cols = [], []
    for start in range(0, X.shape[0], chunk):
        S = (X[start:start + chunk] @ X.T).tocoo()
        keep = S.data >= threshold
        rows.append(S.row[keep] + start)
        cols.append(S.col[keep])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(X.shape[0], X.shape[0]))
    return connected_components(graph, directed=False)[1]


def list_schools(cfg, set_names):
    """Mostra as designações de escola encontradas (sdum.uoei e comunidades) e se já estão no mapeamento.
    Chamada pelo main() com --listar-escolas; serviu para construir o corpus.escolas do config.yaml."""
    escolas = cfg["corpus"].get("escolas") or {}
    uoei, comunidades = collections.Counter(), collections.Counter()
    for _, _, sets, f in read_records(cfg["harvest"]["raw_dir"], cfg["harvest"]["sets"]):
        uoei[first(f, "sdum.uoei")] += 1
        for s in sets:
            name = clean_set_name(set_names.get(s, s))
            if s.startswith("com_") and re.match(r"(Escola|Instituto)\b", name):
                comunidades[name] += 1
    for title, counter in [("sdum.uoei", uoei), ("comunidades 'Escola …'/'Instituto …'", comunidades)]:
        print(f"== {title}")
        for name, n in counter.most_common():
            mark = "ok" if name in escolas else ("--" if name is None else "FALTA")
            print(f"  {mark:>5} {n:>6}  {name}")


def build(cfg, set_names):
    """Constrói a tabela do corpus (uma linha por tese): lê os registos do manifesto, escolhe a escola e o resumo
    em português, remove as menções que revelam o rótulo e calcula os grupos de quase-duplicados.
    Chamada pelo main(); para com erro se aparecer uma designação de escola sem mapeamento."""
    escolas = cfg["corpus"]["escolas"]
    school_sets = {s: escolas[clean_set_name(n)] for s, n in set_names.items()
                   if s.startswith("com_") and escolas.get(clean_set_name(n))}
    names = (set(escolas) | set(escolas.values()) | unit_names(set_names)) - {None}
    re_escolas = re.compile("|".join(re.escape(n) for n in sorted(names, key=len, reverse=True)), re.I)
    manifest = read_manifest(cfg["harvest"]["manifest"])
    rows, seen, unknown, graus = [], set(), collections.Counter(), set()
    n_repeated = n_multi_uoei = n_new = n_multi_pt = 0
    for ident, tipo, sets, f in read_records(cfg["harvest"]["raw_dir"], cfg["harvest"]["sets"]):
        if ident not in manifest:  # depositado depois da recolha original: fora do estudo
            n_new += 1
            continue
        if ident in seen:  # o mesmo registo nas duas coleções
            n_repeated += 1
            continue
        seen.add(ident)

        uoei = first(f, "sdum.uoei")
        n_multi_uoei += len(f.get("sdum.uoei", [])) > 1
        if uoei and uoei not in escolas:
            unknown[uoei] += 1
        via_set = sorted({school_sets[s] for s in sets if s in school_sets})
        escola_uoei = escolas.get(uoei)
        escola_comunidade = via_set[0] if len(via_set) == 1 else None  # 0 ou várias: sem decisão

        abstracts = [(*detect_lang(a), a) for a in map(clean_text, f.get("dc.description.abstract", []))]
        pt = [(p_pt, a) for lang, p_pt, a in abstracts if lang == "pt"]
        n_multi_pt += len(pt) > 1
        # Tétum, crioulo cabo-verdiano e galego também saem como 'pt', mas com probabilidade mais baixa:
        # fica o resumo mais provavelmente português e, em empate, o mais longo.
        resumo = max(pt, key=lambda x: (round(x[0], 2), len(x[1])))[1] if pt else None
        graus |= set(f.get("thesis.degree.name", []))
        grau = first(f, "thesis.degree.name") or ""
        fos = first(f, "dc.subject.fos")

        rows.append({
            "id": ident,
            "tipo": tipo,
            "ano": year(first(f, "dc.date.issued")),
            "titulo": clean_text(first(f, "dc.title") or ""),   # a limpeza das menções vem no fim
            "resumo_pt": None,
            "resumo_pt_sem_limpeza": resumo,
            "n_palavras": 0,
            "linguas_resumos": ",".join(str(lang) for lang, _, _ in abstracts),
            "palavras_chave": "; ".join(map(clean_text, f.get("dc.subject", []))),
            "escola": escola_uoei or escola_comunidade,
            "origem_escola": "uoei" if escola_uoei else ("comunidade" if escola_comunidade else None),
            "escola_original": uoei,
            "escola_uoei": escola_uoei,
            "escola_comunidade": ";".join(via_set) or None,
            "fos": fos,
            "fos_dominio": fos.split("::")[0] if fos else None,
            "acesso": first(f, "dc.rights"),
            "licenca": first(f, "dc.rights.uri"),
            "idioma_documento": first(f, "dc.language.iso"),
            # Nunca usar como atributo (revela o rótulo); serve só para filtrar e descrever.
            "grau": grau or None,
            "relatorio_estagio": "estágio" in grau.lower(),
            "n_mencoes_removidas": 0,
        })

    if unknown:
        raise SystemExit("Designações de escola sem mapeamento em config.yaml (corpus.escolas):\n"
                         + "\n".join(f"  {n:>6}  {name}" for name, n in unknown.most_common()))

    df = pd.DataFrame(rows)
    # Remoção das menções, agora que se conhecem os nomes de curso de todos os registos (vêm de
    # thesis.degree.name e só servem para os apagar do texto; nunca são atributo).
    cursos = degree_names(graus)
    re_cursos = course_regexes(cursos)
    for col, raw in [("resumo_pt", "resumo_pt_sem_limpeza"), ("titulo", "titulo"), ("palavras_chave", "palavras_chave")]:
        out = [strip_label_mentions(t, re_escolas, re_cursos) if t else (t, 0) for t in df[raw]]
        df[col] = [t for t, _ in out]
        df["n_mencoes_removidas"] += [n for _, n in out]
    df["titulo"] = df["titulo"].replace("", None)
    df["n_palavras"] = [len(t.split()) if t else 0 for t in df["resumo_pt"]]
    print(f"nomes de curso conhecidos (thesis.degree.name): {len(cursos)}; "
          f"registos com mais de um resumo 'pt': {n_multi_pt}")
    has_text = df["resumo_pt"].notna()
    df["grupo_dup"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    df.loc[has_text, "grupo_dup"] = near_duplicate_groups(df.loc[has_text, "resumo_pt"],
                                                          cfg["corpus"]["dedup_cosseno"])
    print(f"registos lidos: {len(df) + n_repeated} ({n_repeated} repetidos entre coleções, removidos); "
          f"com vários sdum.uoei (usado o 1.º): {n_multi_uoei}; "
          f"fora do manifesto (posteriores à recolha original, ignorados): {n_new}")
    return df


def report(df):
    """Imprime contagens para verificar a construção: origem da escola, línguas, menções removidas,
    quase-duplicados e anos. Chamada pelo main() depois de gravar o corpus; não grava nada."""
    print("\n== origem da escola\n" + df["origem_escola"].value_counts(dropna=False).to_string())
    both = df[df["escola_uoei"].notna() & df["escola_comunidade"].notna()]
    agree = (both["escola_uoei"] == both["escola_comunidade"]).mean()
    print(f"\nconcordância uoei vs comunidade (quando há ambas, n={len(both)}): {agree:.1%}")
    print("\n== línguas detetadas nos resumos (top 8)\n"
          + df["linguas_resumos"].value_counts().head(8).to_string())
    print(f"\nmenções a escola/curso removidas: {df['n_mencoes_removidas'].sum()} "
          f"em {(df['n_mencoes_removidas'] > 0).sum()} documentos")
    sizes = df["grupo_dup"].value_counts()
    print(f"grupos de quase-duplicados: {(sizes > 1).sum()} grupos com {sizes[sizes > 1].sum()} documentos "
          f"(maior: {sizes.max()})")
    anos = df["ano"].dropna()
    print(f"anos: {int(anos.min())}–{int(anos.max())}; sem ano: {df['ano'].isna().sum()}")


def selection_steps(df, cfg):
    """Devolve os filtros do funil, por ordem, como [(descrição, máscara)], lidos do config.yaml (selecao e
    corpus.min_palavras). Usada pelo select e pelo funnel do characterize: os filtros estão num só sítio."""
    sel, min_palavras = cfg["selecao"], cfg["corpus"]["min_palavras"]
    lo, hi = sel["anos"]
    steps = [
        ("com resumo em português", df["resumo_pt"].notna()),
        (f"resumo com >= {min_palavras} palavras", df["n_palavras"] >= min_palavras),
        (f"acesso em {sel['acesso']}", df["acesso"].isin(sel["acesso"])),
        (f"ano em {lo}–{hi}", df["ano"].between(lo, hi)),
        (f"tipo em {sel['tipos']}", df["tipo"].isin(sel["tipos"])),
    ]
    if not sel["relatorios_estagio"]:
        steps.append(("sem relatórios de estágio", ~df["relatorio_estagio"]))
    steps.append(("com escola", df["escola"].notna()))
    if sel["excluir_escolas"]:
        steps.append((f"escola fora de {sel['excluir_escolas']}", ~df["escola"].isin(sel["excluir_escolas"])))
    return steps


def select(df, cfg, verbose=True):
    """Aplica os filtros do selection_steps, uns a seguir aos outros, e devolve os documentos do estudo.
    Usada pelo main(), pelo characterize e pelo split (_selected_corpus) sempre que se carrega o corpus;
    com verbose=True mostra o funil."""
    mask = pd.Series(True, index=df.index)
    if verbose:
        print(f"\n== funil de seleção\n  {'registos':<50}{len(df):>7}")
    for name, cond in selection_steps(df, cfg):
        mask &= cond
        if verbose:
            print(f"  {name:<50}{mask.sum():>7}")
    return df[mask]


def main():
    """Ponto de entrada (python -m src.dados.build_corpus [--listar-escolas]): constrói o corpus, grava
    data/processed/corpus.parquet (com todos os registos) e mostra as contagens e o funil."""
    ap = argparse.ArgumentParser(description="Constrói o corpus a partir do XML do RepositóriUM")
    ap.add_argument("--listar-escolas", action="store_true", help="mostra as designações de escola encontradas")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    set_names = json.loads((Path(cfg["harvest"]["raw_dir"]) / "sets.json").read_text(encoding="utf-8"))
    if args.listar_escolas:
        list_schools(cfg, set_names)
        return

    df = build(cfg, set_names)
    assert df["id"].is_unique
    out = Path(cfg["corpus"]["output"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"corpus: {out} ({len(df)} registos)")
    report(df)
    select(df, cfg)


if __name__ == "__main__":
    main()
