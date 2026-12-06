# Plano de Implementação — Opção 7: Produção científica de uma universidade

Trabalho de grupo de Text Mining — Introdução à Inteligência Artificial (MIA, UMinho, 2026/2027)  
Entrega: 4 dez 2026 (sem penalização até 6 dez) · Apresentação: semana de 7 dez 2026  
Submissão: `TM-GRUPO[G]-OPCAO7.zip` (artigo PDF + fontes LaTeX + código, sem dados em bruto)

> **Nota (4 dez):** este é o plano original, de 4 nov. As decisões tomadas ao longo do trabalho foram
> acrescentadas na secção 8, com a data de cada uma; os critérios da secção 1 não foram alterados.
> Os resultados finais estão no artigo e em `results/`, e o `README.md` explica como os reproduzir. A secção 3 mostra a estrutura final
> (as pastas de `src/` foram reorganizadas a 29 nov), e o checklist da secção 9 não foi atualizado.

## 1. Cenário, pergunta e critérios de sucesso

**Cenário.** A Reitoria da Universidade do Minho quer mapear a investigação feita pelos seus
mestrandos e doutorandos sem ter de ler milhares de resumos.

**Pergunta (versão de trabalho).** Tem de coincidir com a que o grupo registou junto do docente até
2 nov (enunciado, secção *Entrega e Avaliação*).

> *Que temas estruturam a investigação de mestrado e doutoramento na UMinho, como evoluiu o seu
> peso entre 2012 e 2025, e é possível atribuir automaticamente a escola de uma dissertação a partir
> do seu resumo?*

**Como saberemos que a pergunta foi respondida.** As metas são definidas agora, antes de olhar para
o teste; os valores numéricos são propostas que o grupo deve validar.

| Tarefa | Critério de sucesso |
|---|---|
| Classificação (escola) | F1-macro no teste acima da baseline com IC95% (bootstrap) sem sobreposição; meta F1-macro ≥ 0,75 |
| Tópicos | Nº de tópicos justificado por coerência/silhueta + inspeção; todos os tópicos rotulados de forma concordante por 2 membros; ≥ 3 tópicos com tendência temporal significativa (Mann-Kendall, p < 0,05) |
| Extração de informação | Precisão e revocação por tipo de entidade em 100 documentos anotados; meta F1 ≥ 0,70 |
| Resposta à Reitoria | ≥ 3 conclusões acionáveis suportadas pelos resultados |

## 2. Dados — o que já foi verificado (sondagem de 4 nov 2026)

Fonte: RepositóriUM (DSpace 7), interface OAI-PMH `https://repositorium.uminho.pt/server/oai/request`

| Facto | Valor observado |
|---|---|
| Coleção agregada de mestrado | `col_1822_2` — BUM - Dissertações de mestrado — 23 616 registos |
| Coleção agregada de doutoramento | `col_1822_3` — BUM - Teses de doutoramento — 4 359 registos |
| Formatos de metadados | `oai_dc`, `dim` (todos os campos DSpace — **usar este**), `xoai`, `qdc`, `etdms`, … |
| Paginação | 100 registos por página com `resumptionToken` (~280 pedidos no total) |

Campos relevantes no formato `dim` (numa amostra de 100 registos):

| Campo | Uso | Observações |
|---|---|---|
| `dc.description.abstract` | Texto | 99/100 registos têm 2 resumos (PT + EN), ambos marcados `lang="por"` → o atributo de língua não é fiável; é preciso deteção automática de língua |
| `dc.title`, `dc.subject` | Texto / ablação | Título e palavras-chave do autor |
| `sdum.uoei` | **Rótulo principal (escola)** | ~12 valores; há designações que mudaram (ex.: Escola de Economia e Gestão → Escola de Economia, Gestão e Ciência Política; Escola de Arquitectura / Arquitetura / Arquitetura, Arte e Design) → tabela de normalização |
| `dc.subject.fos` | Rótulo secundário | Hierárquico `Domínio::Área` (ex.: `Ciências Sociais::Ciências da Educação`); por vezes só o domínio |
| `dc.date.issued` | Eixo temporal | Anos de ~2003 a 2026 (2026 incompleto → excluir das tendências) |
| `dc.type` | Mestrado / doutoramento | `masterThesis`, `doctoralThesis` |
| `thesis.degree.name` | **Nunca usar como atributo** (revela o rótulo) | Inclui Relatório de estágio, Mestrado integrado, … |
| `dc.rights`, `dc.rights.uri` | Licença | 87% `openAccess`, 11% `restrictedAccess`, alguns embargos; licenças CC variadas (BY, BY-NC-ND, BY-NC-SA, …) |
| `dc.contributor.author/advisor`, `sdum.degree.grade` | Dados pessoais | Nomes e nota final → descartar no corpus processado (minimização, RGPD) |

Alternativa / complemento: RCAAP (agregador nacional) — só se o grupo quiser comparar com outra
universidade; não é necessário para cumprir o enunciado.

## 3. Estrutura do repositório

> Estrutura final (as pastas de `src/` foram organizadas por fase a 29 nov; ver o `README.md`).

```text
TM-GRUPO1--OPCAO7/
├── README.md                  # como instalar e reproduzir (comando único)
├── PLANO.md                   # este ficheiro: plano original (4 nov) e registo de decisões
├── requirements.txt           # versões fixadas (==)
├── config.yaml                # sementes, hiperparâmetros e mapeamento das escolas
├── reproduce.py               # comando único: recolha → … → tabela principal
├── annotations/               # guia e ferramenta de anotação (anotar.html), amostras, anotações da IE (.jsonl), falhas.csv e rótulos dos tópicos
├── artigo/                    # main.tex, referencias.bib e PDF final
├── data/
│   └── splits/                # dev_ids.txt, test_ids.txt, info.json (divisão congelada)
├── data_manifest/
│   └── handles.txt            # lista de handles + datestamp da recolha
├── demo/
│   └── exemplos/              # 3 resumos inventados para demonstração
├── docs/
│   ├── etica.md               # análise ética e legal (RGPD, AI Act, Diretiva 2019/790, DL 47/2023)
│   ├── referencias.md         # referências verificadas
│   └── registo_ia.md          # registo dos erros da IA detetados
├── notebooks/                 # resultados.ipynb, resultados.html, demo.ipynb, comandos.ipynb
├── results/                   # tabelas (.csv/.tex), figuras e métricas geradas
└── src/
    ├── dados/                 # harvest.py, build_corpus.py, characterize.py, split.py
    ├── preprocessamento/      # preprocess.py, features.py
    ├── classificacao/         # classify.py, evaluate.py, ablacao.py, temporal.py, avaliacao_final.py
    ├── topicos/               # topics.py, silhueta.py
    ├── extracao/              # extract.py, revisao_ie.py
    ├── apresentacao/          # figuras.py, tabelas.py, numeros.py, falhas_resumo.py, custo.py, demo.py, zip_entrega.py
    └── recursos/              # ao90.tsv (lista fixa de normalização ortográfica)
```

Os dados em bruto, processados e as caches (`data/raw/`, `data/processed/`, `data/interim/`) não
estão no repositório: reconstroem-se com `python -m src.dados.harvest` e
`python -m src.dados.build_corpus` (ou com `python reproduce.py`).

**Bibliotecas previstas:** `sickle` ou `requests`+`lxml` (OAI-PMH), `pandas`, `scikit-learn`,
`nltk` (stopwords, RSLP), `spacy` + `pt_core_news_lg`, `gensim` (LDA, coerência),
`sentence-transformers`, `bertopic` (+ `umap-learn`, `hdbscan`), `lingua-language-detector` ou
`langdetect`, `pymannkendall`, `matplotlib`/`seaborn`, `streamlit` (opcional).

**Restrições de hardware (máquina local):** 4 cores, 7 GB RAM, **sem GPU**. A tabela principal tem de
ser reproduzível em CPU. O fine-tuning de modelos BERT, se for feito, corre no Google Colab e é
reportado numa tabela à parte.

---

## 4. Fases de implementação

Cada fase indica o que produz (→) e como se verifica (✔).

### F0 — Preparação (dia 1)
- Criar o ambiente virtual (Python 3.10), `requirements.txt`, `config.yaml`, `.gitignore` (data/, modelos).
- Fixar as sementes (`random`, `numpy`, `torch`, `PYTHONHASHSEED`) num único sítio.
- Confirmar que a meia página (opção, corpus, licença, pergunta) foi registada junto do docente (o prazo era 2 nov).
- → esqueleto do repositório · ✔ `pip install -r requirements.txt` funciona num clone limpo.

### F1 — Recolha (`harvest.py`)
- `ListRecords` com `metadataPrefix=dim` para `col_1822_2` e `col_1822_3`, seguindo o `resumptionToken` até ao fim.
- Ser cortês com o servidor: pausa entre pedidos, `User-Agent` com a identificação do projeto, novas tentativas com backoff, guardar cada página em `data/raw/` (permite retomar a recolha).
- Gravar `data_manifest/handles.txt` (handle + datestamp + data da recolha) → é o que garante a reprodutibilidade, porque o repositório muda ao longo do tempo.
- ✔ O nº de registos recolhidos bate com o `completeListSize` (23 616 + 4 359); não há handles repetidos entre páginas.

### F2 — Construção e caracterização do corpus (`build_corpus.py` + `characterize.py`)
**Limpeza:**
- Escolher o resumo em português entre os dois valores de `dc.description.abstract`, com deteção de língua (não confiar em `lang`).
- Filtros: `openAccess`; resumo PT com ≥ 50 palavras; período 2012–2025; relatórios de estágio incluídos, com uma marca própria (ver secção 8).
- Normalizar `sdum.uoei` para a designação atual de cada escola (mapeamento em `config.yaml`, construído a partir de todos os valores distintos encontrados).
- Deduplicar: o mesmo handle em várias coleções; resumos quase iguais (cosseno TF-IDF ≥ 0,9 ou MinHash), por exemplo do mesmo autor no mestrado e no doutoramento → ficam no mesmo lado da divisão.
- Remover do texto menções que revelam o rótulo: escolas, cursos ("Mestrado em …") e departamentos/centros da UMinho ("Departamento de Engenharia Civil"); contar quantas existem.
- Descartar nomes, orientadores e notas.

**Caracterização (secção *Dados* do artigo):**
- Origem, licença, período, nº de documentos, comprimento (palavras/tokens), mestrado vs doutoramento.
- Variante do português: maioritariamente PT-PT, com alguns autores brasileiros; **ortografia pré e pós Acordo Ortográfico** (*objectivo/objetivo*, *projecto/projeto*) — afeta o vocabulário e a análise temporal.
- Distribuição dos rótulos (escola, domínio FOS) e por ano → desequilíbrio. Todas as escolas ficam como classe própria, incluindo as pequenas (ver secção 8).
- Dificuldades: linguagem técnica, interdisciplinaridade, resumos curtos ou genéricos, ruído de codificação, mudanças de designação.
- **Lei de Zipf:** gráfico log-log rank × frequência, ajuste do declive (≈ −1?), comentar os desvios (cabeça: stopwords; cauda: termos técnicos e hapax).
- → `data/processed/corpus.parquet`, figuras e tabela descritiva · ✔ ≥ 1 000 documentos (espera-se > 15 000); nenhum documento sem rótulo.

### F3 — Divisão desenvolvimento / teste (`split.py`) — **antes de qualquer modelo**
- Divisão 80/20 estratificada pela escola, com semente fixa, sorteando grupos de quase-duplicados por inteiro (`train_test_split` estratificado sobre os grupos). **Não usar o `StratifiedGroupKFold`**: desproporciona as escolas pequenas (ver secção 8).
- A robustez temporal é testada **dentro do desenvolvimento** (treino em ≤ 2020, validação em 2021–2025), para nunca tocar no teste.
- Gravar `data/splits/test_ids.txt` e fazer commit. **O teste só é usado uma vez, na F6 final.**
- ✔ A distribuição das escolas no dev e no teste é semelhante; não há sobreposição de IDs nem de grupos de duplicados.

### F4 — Pré-processamento (`preprocess.py`)
Pipeline configurável, para permitir a ablação:
1. Normalização Unicode (NFC) e hifenização partida pelo PDF ("algo- ritmos" → "algoritmos"), decidida com o léxico do spaCy. As entidades HTML já saem no `build_corpus.py`.
2. **Normalização ortográfica AO90** (lista fixa de pares, construída no dev e revista à mão) — justificar com exemplos e com o efeito na análise temporal.
3. Tokenização, lemas e classes gramaticais com o spaCy `pt_core_news_lg`. Os compostos ("bem-estar", "covid-19") ficam como um token e os pronomes separam-se do verbo ("pretende-se").
4. Minúsculas; stopwords NLTK-PT + **stopwords de domínio** escolhidas pela frequência documental ("dissertação", "estudo", "trabalho", "objetivo", "resultados", …).
   - Nos modelos, as stopwords de domínio são ajustadas **dentro do `Pipeline`**, só no fold de treino (por exemplo, com o `max_df` do vectorizer), para não haver fuga de informação.
   - Nos tópicos, que são ajustados ao dev inteiro, são as palavras em mais de 20% dos resumos (`topicos.no_above`).
5. Stemming (RSLP) **vs** lematização (spaCy).
- → tabela *tamanho do vocabulário por etapa*, com exemplos de antes/depois · ✔ cada decisão tem um exemplo e um número. As decisões estão na secção 8.
- O teste só é processado na avaliação final, com `processar(load_test(final=True), …)`. Esta parte não aprende nada com os dados.

### F5 — Representações (`features.py`)
- **TF-IDF:** unigramas + bigramas, `min_df`, `max_df`, `sublinear_tf`; ajustado **dentro de cada fold** (sklearn `Pipeline`).
- **Alternativa obrigatória:** sentence embeddings multilingues (`paraphrase-multilingual-MiniLM-L12-v2`, revisão fixada no `config.yaml`), calculados uma vez e guardados em cache.
  - **O modelo só lê 128 tokens, e 99,7% dos resumos do dev precisam de mais** (mediana de 434 tokens, p90 643). Cada resumo é dividido em blocos de frases que caibam no limite (4,75 por resumo), e o vetor final é a média dos blocos pesada pelo nº de tokens.
  - **Custo:** em CPU, com 6 threads, o dev levou 22 min (11,6 documentos/s). Com 2 núcleos físicos, no ramo `main`, tinha levado 64 min.
  - O texto entra só com as normalizações sem estado (NFC, hífen partido, AO90), sem tirar stopwords.
- **Opcional (Colab):** fine-tuning de BERTimbau (PT-BR) ou Albertina PT-PT — é interessante porque o corpus é sobretudo PT-PT.
- ✔ Os embeddings ficam em cache com hash do modelo e do corpus; o tempo de cálculo é registado (F10).

### F6 — Tarefa supervisionada: escola a partir do resumo (`classify.py`, `evaluate.py`)
- **Baselines:** `DummyClassifier` (classe maioritária e estratificado).
- **Classificadores:** Complement/Multinomial NB, Regressão Logística e LinearSVC sobre TF-IDF; Regressão Logística sobre embeddings; (opcional) transformer com fine-tuning.
- `class_weight="balanced"`; hiperparâmetros por grelha pequena com CV de 5 folds no dev, estratificada pela escola e feita por grupos de quase-duplicados (como no `src/dados/split.py`).
- **Reportar:** média ± desvio-padrão na CV; no **teste** (uma única vez): F1-macro, F1 por classe e matriz de confusão normalizada, **IC95% por bootstrap** (1 000 reamostragens, semente fixa); comparação entre os 2 melhores modelos (bootstrap emparelhado ou McNemar).
- **Ablação (no dev):** com/sem remoção das menções à escola e ao curso (`load_dev(sem_limpeza=True)`; mede o tamanho da fuga, nunca entra no modelo principal); com/sem stopwords; stemming vs lematização vs nada; com/sem normalização AO90; título + resumo vs só resumo; com/sem palavras-chave; **com/sem relatórios de estágio** no treino. A comparação TF-IDF vs embeddings vs concatenação está na tabela da CV (`results/classificacao/cv.csv`).
- **Sensibilidade:** F1-macro também sem as classes pequenas (Enfermagem, I3Bs) e só nos relatórios de estágio.
- **Extra:** o mesmo pipeline com o domínio FOS como rótulo; atributos mais discriminativos por escola (coeficientes da LR), para a interpretabilidade.
- ✔ Existe `results/tabela_principal.csv` gerada por script, sem números copiados à mão.

### F7 — Tarefa não supervisionada: tópicos ao longo dos anos (`topics.py`)
- **LDA** (gensim, BoW de lemas de nomes, nomes próprios e adjetivos): k ∈ {10, 15, 20, 25, 30, 40, 50}; escolher k pela **coerência C_v / NPMI** + inspeção.
- **BERTopic** à maneira de Grootendorst (2022): embeddings + UMAP + agrupamento + c-TF-IDF sobre o mesmo vocabulário do LDA. O agrupamento é o **KMeans** em vez do HDBSCAN, para fixar o k e comparar os dois modelos nos mesmos k. A **silhueta** é calculada sobre os embeddings.
- **Concordância com as escolas:** a NMI entre os tópicos e as escolas, para cada k.
- **Interpretação:** para cada tópico, os 10 termos de topo, 3 documentos representativos e um rótulo humano (2 membros, as discordâncias são discutidas).
- **Evolução temporal:** proporção de documentos por tópico e por ano (normalizada pelo volume anual), heatmap tópico × ano, teste de tendência Mann-Kendall → tópicos emergentes e em declínio (espera-se, por exemplo, IA/aprendizagem automática, sustentabilidade, COVID-19 em 2020+).
- **Cruzamento com as escolas:** heatmap tópico × escola; NMI/ARI entre clusters e escolas → identificar **temas transversais a várias escolas** (uma das conclusões acionáveis).
- **Só no dev.** O enunciado diz que "o conjunto de teste só pode ser usado no fim", e isso vale também para esta tarefa, mesmo sem rótulos. O modelo é ajustado, o k escolhido e os tópicos interpretados com `load_dev()`, e os documentos representativos que os membros leem são do dev. As tendências calculam-se no dev; verificar que a proporção de cada ano no dev é semelhante à do corpus. Os tópicos não entram como atributos na F6.
- ✔ O gráfico de coerência/silhueta justifica o k; a tabela de tópicos está rotulada.

### F8 — Extração de informação (`extract.py`)
**Entidades úteis para a Reitoria:**

| Tipo | O que responde | Técnica |
|---|---|---|
| `ORG` | Ligação a empresas, hospitais, autarquias (casos de estudo, parcerias) | NER (spaCy PT ou modelo BERT-NER PT) + filtro |
| `LOC` | Impacto territorial (região do Minho, país de estudo) | NER + dicionário de concelhos/distritos |
| `METODO` | Metodologias usadas (questionário, entrevistas semiestruturadas, estudo de caso, revisão sistemática, elementos finitos, aprendizagem automática, …) | Dicionário + `PhraseMatcher` sobre lemas |
| `AMOSTRA` | Dimensão da amostra ("N = 230", "120 participantes") | Expressões regulares |

- **Anotação manual:** escrever primeiro um guia de anotação (1–2 páginas, com exemplos de casos-limite).
  - 30–50 documentos do **dev** para desenvolver as regras.
  - **100 documentos** para a avaliação: uma amostra do dev **reservada à IE**, sorteada com a semente do `config.yaml` antes de começar as regras e guardada em `annotations/` (só os IDs).
    - Nunca são usados para desenvolver as regras e são avaliados uma vez, depois de as congelar.
    - Não vêm do teste porque a anotação decorre na S2–S3 e o enunciado só permite usar o teste no fim (secção 8).
  - **30 documentos anotados por 2 pessoas** → concordância entre anotadores (κ de Cohen ao nível do token e/ou F1 entre anotadores); as discordâncias são resolvidas e documentadas.
  - Ferramenta: Label Studio ou doccano (exportação JSONL com spans).
- **Avaliação:** P, R e F1 por tipo, com correspondência exata e parcial (sobreposição), e IC por bootstrap.
- **Uso:** métodos mais frequentes por escola e por ano; organizações mais citadas.
- ✔ Existe `results/ie_avaliacao.csv`; o guia e as anotações estão em `annotations/`.

### F9 — Análise de falhas
- Ler **≥ 30** documentos do teste mal classificados pelo melhor modelo.
- Categorias propostas: interdisciplinaridade; o rótulo da escola não corresponde ao tema (ex.: Engenharia e Gestão Industrial vs Economia e Gestão); resumo curto ou genérico; vocabulário partilhado entre escolas; resumo misto PT/EN; ruído de codificação; possível erro de rótulo.
- Tabela categoria × contagem + 1 exemplo por categoria; o mesmo, em versão curta, para os erros da IE.
- ✔ Existe `annotations/falhas.csv` com ≥ 30 linhas categorizadas.

### F10 — Custo computacional (`cost.py`)
- Para cada modelo: tempo de treino, tempo de inferência por 1 000 documentos, pico de memória (`tracemalloc`/`psutil`), tamanho em disco; descrição do hardware.
- Se for usado um LLM: tokens consumidos e custo (€).
- → `results/custo.csv` · ✔ tabela incluída no artigo.

### F11 — Ética e aspetos legais
- **Licença e termos:** metadados públicos via OAI-PMH; resumos com licenças CC variadas (incluindo ND). O uso é de mineração de texto para investigação (Diretiva (UE) 2019/790, art. 3.º — verificar a transposição portuguesa); **não redistribuímos textos**, só o script e a lista de handles.
- **RGPD:** remoção de nomes de autores, orientadores e notas; a IE não devolve pessoas (`PER`).
- **Enviesamentos:**
  - escolas desequilibradas;
  - exclusão de teses sem resumo em português (efeito mínimo: só 127 registos têm apenas o resumo em inglês);
  - teses embargadas ou restritas ficam de fora;
  - mudanças na política de depósito ao longo dos anos → **algumas "tendências" podem ser artefactos do depósito**.
- **Riscos de uso indevido:** ranking de escolas ou orientadores, alocação de financiamento com base em "temas em alta", perfis de estudantes.
- **AI Act (Reg. (UE) 2024/1689):** como ferramenta de mapeamento, é provavelmente de **risco mínimo**. Discutir quando passaria a **risco elevado**: se for usada para avaliar estudantes (Anexo III, educação) ou investigadores para fins de carreira (Anexo III, emprego).

### F12 — Funcionalidades adicionais (escolher 2, por esta ordem)
1. **Pesquisa semântica** "teses semelhantes a esta" (reutiliza os embeddings; custo quase nulo).
2. **Pequeno painel** (Streamlit): tópicos ao longo dos anos, escola prevista e entidades → serve também para a demo.
3. **LLM zero-shot** sobre o mesmo teste (ou uma amostra estratificada, se o custo for alto; nesse caso, os classificadores são comparados na mesma amostra), com tokens e custo registados.
4. Visualização interativa dos tópicos (pyLDAvis / `visualize_topics` do BERTopic).

### F13 — Reprodutibilidade
- `python reproduce.py` → (recolha a partir de `handles.txt` **ou** cache local) → corpus → split → features → modelos da tabela principal → `results/tabela_principal.{csv,tex}`.
- Versões fixadas (`pip freeze` → `requirements.txt`), Python 3.10, sementes em `config.yaml`.
- A tabela principal **não depende de GPU** nem de serviços pagos.
- README com tempo esperado de execução e requisitos de hardware.
- Um leitor externo não tem os nossos dados em bruto (o enunciado proíbe incluí-los), por isso refaz a recolha. O `reproduce.py` tem de dizer quantos documentos do manifesto faltam, e o README explica que, por isso, a tabela pode variar ligeiramente.
- ✔ **Antes da entrega:** alguém do grupo faz um clone limpo numa máquina diferente da de desenvolvimento, corre o comando único e obtém a mesma tabela.

### F14 — Artigo (LNCS, Overleaf, ≤ 25 páginas sem referências)
- Estrutura do enunciado:
  1. Título, autores e afiliação, abstract (150–250 palavras), 3–5 palavras-chave.
  2. Introdução.
  3. Trabalho relacionado.
  4. Dados.
  5. Metodologia.
  6. Configuração experimental.
  7. Resultados (com incerteza).
  8. Discussão (falhas, ≥ 3 conclusões acionáveis, custo).
  9. Ética e limitações.
  10. Conclusões e trabalho futuro.
  11. Referências (estilo numérico Springer).
- **Trabalho relacionado (≥ 8, comentadas criticamente).** Candidatas, **todas a verificar** antes de citar:
  - Blei et al. 2003 (LDA);
  - Griffiths & Steyvers 2004 (*Finding scientific topics*);
  - Blei & Lafferty 2006 (*Dynamic Topic Models*);
  - Hall, Jurafsky & Manning 2008 (história das ideias com tópicos);
  - Röder et al. 2015 (medidas de coerência);
  - Grootendorst 2022 (BERTopic);
  - Sebastiani 2002 (classificação de texto);
  - Reimers & Gurevych 2019 (SBERT);
  - Souza et al. 2020 (BERTimbau);
  - Rodrigues et al. 2023 (Albertina PT-PT);
  - Orengo & Huyck 2001 (RSLP).
- Indicar o URL do repositório no artigo.
- **Anexos (fora do limite de páginas):**
  - Avaliação pelos pares: deltas por aluno, com soma = 0,00.
  - Declaração de uso de assistentes de IA: ferramentas, para quê, e **um caso concreto em que o assistente errou**. Manter um registo ao longo do projeto em `docs/registo_ia.md`. Já há um caso: na sondagem inicial do OAI-PMH, o script gerado pelo assistente não tratou bem o `resumptionToken` e repetiu a primeira página de `ListSets`; foi detetado porque apareceram 1 200 sets quando o servidor anunciava 1 020.

### F15 — Apresentação e demo (15 min + 5 min de perguntas, todos intervêm)
- `python -m src.predict ficheiro.txt` (ou o painel) aplicado a um **resumo novo dado pelo docente**: escola prevista + probabilidades, tópico(s), entidades extraídas.
- Mostrar **pelo menos um caso de falha** (preparado a partir da F9) e explicar porquê.
- A demo funciona **offline**: modelos guardados localmente e 2–3 resumos de reserva.

---

## 5. Calendário (hoje: qua, 4 nov 2026)

| Semana | Datas | Fases | Marco no fim da semana |
|---|---|---|---|
| S1 | 4–10 nov | F0, F1, F2, F3; começar a pesquisa bibliográfica | Corpus construído, EDA + Zipf, **split congelado e com commit** |
| S2 | 11–17 nov | F4, F5, F6 (CV no dev); guia de anotação + início da anotação da IE; primeiras corridas de LDA | Tabela de CV dos classificadores; vocabulário por etapa |
| S3 | 18–24 nov | F7 completa, F8 completa (100 docs anotados + avaliação), ablações, F12 | Tópicos rotulados + tendências; métricas da IE |
| S4 | 25 nov–1 dez | **Congelar os modelos (27 nov)** → avaliar no teste **uma vez**; F9, F10, F11; rascunho completo do artigo | Todos os resultados finais; rascunho completo |
| — | 2–4 dez | Revisão do artigo, F13 (teste num clone limpo), zip, **submeter a 4 dez** | Entregue (há folga até 6 dez) |
| — | 5–9 dez | Ensaio da apresentação e da demo | Apresentação |

A escrita do artigo é feita em paralelo: a secção de cada fase escreve-se logo que a fase termina.

---

## 6. Organização do trabalho

O trabalho é feito em conjunto por todo o grupo, sem divisão de tarefas por aluno.

Há dois pontos que, por razões metodológicas, exigem trabalho independente:
- os 30 documentos da IE em duplicado, para a concordância entre anotadores;
- a rotulagem dos tópicos.

O anexo de avaliação pelos pares continua a ser obrigatório.

---

## 7. Riscos e mitigação

| Risco | Mitigação |
|---|---|
| OAI-PMH lento ou em baixo | Recolher na S1, guardar o XML bruto localmente, permitir retomar a partir do último token |
| Fuga de informação para o teste | Split congelado em S1; vectorizers dentro do `Pipeline`; remoção de menções à escola; deduplicação por grupos |
| Desequilíbrio de classes | F1-macro, `class_weight`, agregação das classes muito pequenas |
| Ruído nos rótulos (escola ≠ tema, mudanças de nome) | Normalização das designações; categoria própria na análise de falhas |
| Sem GPU / 7 GB RAM | Embeddings pequenos em cache, em lotes; fine-tuning só no Colab e fora da tabela principal |
| A anotação demora mais do que o previsto | Começar em S2; guia curto; sessões de anotação em grupo, mais 30 documentos anotados de forma independente por 2 pessoas |
| Tendências que são artefactos do depósito | Normalizar pelo volume anual; discutir nas limitações |

---

## 8. Decisões

**Tomadas a 4 nov 2026** (aplicadas em `config.yaml` → `selecao`; corpus final: **19 141 documentos, 12 escolas**):

- **Período 2012–2025.** Em 2010 e 2011 há poucos documentos (246 e 486), e 2026 está incompleto.
- **Incluir os relatórios de estágio** (2 343 documentos, 12% do corpus).
  - Numa primeira versão tinham sido excluídos; o grupo reverteu a decisão.
  - Ficam como **variável de análise** (coluna `relatorio_estagio`), porque se concentram em poucas escolas (54% do Instituto de Educação, 55% da Enfermagem) e o seu peso cresce de 3% em 2010 para 20% em 2025.
  - **Na classificação:** reportar o F1 com e sem relatórios. A palavra "estágio" é um atalho para o classificador: aparece em 73% dos relatórios e em 2% das outras teses.
  - **Nos tópicos:** mostrar as tendências com e sem relatórios. Um tópico "estágio / prática" que cresça pode refletir só o aumento dos mestrados com estágio, não uma mudança no que se investiga.
  - **Análise de falhas:** usar "género do documento" como categoria.
  - **Limitação:** a marca vem do nome do grau, e há cerca de 30 relatórios que o grau não identifica.
- **Incluir todas as escolas, também o Instituto de Investigação I3Bs** (39 documentos) e a Escola Superior de Enfermagem (104).
  - São as classes mais pequenas: o F1 de cada uma é reportado com o intervalo de confiança, sem conclusões fortes.
  - Reporta-se também o F1-macro sem elas, como análise de sensibilidade.
  - O I3Bs é um instituto de investigação, não uma escola de ensino; dizê-lo no artigo.

- **Divisão de teste estratificada como teste principal**, 80/20 por escola. Está congelada em `data/splits/`: dev 15 312, teste 3 829.
  - Os grupos de quase-duplicados são sorteados por inteiro (`train_test_split` estratificado sobre os grupos), por isso ficam sempre do mesmo lado.
  - **Foi refeita a 4 nov**, antes de qualquer modelo, por dois motivos:
    1. mudou a seleção (entraram os relatórios e o I3Bs);
    2. o `StratifiedGroupKFold` usado inicialmente desproporcionava as escolas pequenas no teste (Enfermagem 12,5%, I3Bs 31%). Agora todas estão a 20%.
  - A verificação temporal faz-se **dentro do desenvolvimento**: treino nos anos antigos e validação nos recentes. Mostra se o modelo envelhece sem tocar no teste.

**Tomadas a 6 nov 2026, a partir do enunciado** (`TM_Enunciado_Trabalho_Grupo.pdf`):

- **Âmbito: mestrado + doutoramento**, com o tipo como variável de análise. O cenário da Opção 7 é
  "mapear a investigação feita pelos seus mestrandos e doutorandos". Era um ponto em aberto; a
  implementação já o seguia.
- **Tópicos só no dev** (F7). O enunciado diz que "o conjunto de teste só pode ser usado no fim", sem
  exceção para as tarefas sem rótulos. A versão anterior do plano corria os tópicos sobre o corpus
  todo, o que contrariava a regra de não usar o teste no desenvolvimento.
- **A avaliação da IE usa 100 documentos reservados do dev** (F8), não do teste. O enunciado pede
  ≥ 100 documentos anotados, mas não diz de onde vêm, e a anotação decorre na S2–S3, antes do fim.

**F4 — pré-processamento, tomadas a 6 nov a partir do dev** (`src/preprocessamento/preprocess.py`; números em
`results/preprocessamento/`):

- **Hífen partido ("x- y"):** decide-se com o léxico do modelo spaCy, que é externo aos nossos dados.
  Fica a forma que existe no léxico e, se existirem as duas, a mais frequente ("algo- ritmos" →
  "algoritmos", "bem- estar" → "bem-estar"). Ficam como estão os casos seguidos de conjunção
  ("pré- e pós-teste"), os que têm a 2.ª parte em maiúscula e os que não estão no léxico (em geral
  travessões).
- **AO90:** lista fixa de 339 pares (`src/recursos/ao90.tsv`), construída a partir do dev.
  - Entra um par quando as duas formas aparecem e a nova é mais frequente, ou quando a forma antiga
    perde peso entre 2012–14 e 2021–25.
  - Ficam de fora, revistos à mão:
    - as consoantes que se leem no PT-PT ("contacto", "facto", "impacto");
    - os pares que são outra palavra ("apto"/"ato");
    - as siglas;
    - a dupla grafia "caracter…".
  - Aplica-se aos termos e aos lemas.
- **Termos:** tokens do spaCy com ≥ 2 letras, em minúsculas; saem números, pontuação e URLs. Mantêm-se
  os compostos ("bem-estar", "covid-19") e separam-se os clíticos ("pretende-se").
- **Stopwords:** a lista do NLTK (207), aplicada à forma do texto e ao lema, para apanhar contrações
  como "deste" e "neste". As stopwords de domínio são o `max_df` do vectorizer, afinado na CV.
- **Stemming (RSLP) vs lematização (spaCy):** as duas ficam disponíveis para a ablação da F6.

**Tomadas na junção dos ramos, a 22 nov**:

- **Base: o ramo local de 6 nov.** O `main` de 9 nov foi feito sobre o corpus anterior à correção da limpeza das menções. Os seus números deixam de valer, e os embeddings foram recalculados.
- **spaCy `pt_core_news_lg`**, e não o `sm` do `main`: os resultados de 6 nov foram feitos com ele, e a cache só muda quando é preciso. Custa 568 MB no disco.
- **Stopwords de domínio:**
  - na classificação, continuam a ser o `max_df` dentro da CV;
  - a lista fixa do `main` (df ≥ 20% no dev todo) era aplicada antes da CV e foi posta de lado;
  - nos tópicos, que são ajustados ao dev inteiro, a mesma ideia é o `no_above` = 0,2.
- **Embeddings em blocos de frases**, com a média pesada pelo nº de tokens (a escolha do `main`), em vez de cortar cada resumo nos 128 tokens. Com o corte, o modelo leria só uma parte de cada resumo (mediana de 434 tokens). **A confirmar com o grupo:** a 6 nov ficou escrito que esta escolha se decidia em grupo.
- **Tópicos sobre nomes, nomes próprios e adjetivos** (lemas com a AO90), como no `main`. A cache da F4 guarda agora a classe gramatical (`VERSAO = 2`); os termos e os lemas ficaram iguais.

**F8 — tomadas a 22 nov** (`src/extracao/extract.py`, `annotations/`):

- **Amostras sorteadas do dev, antes de escrever as regras:**
  - 100 documentos reservados para a avaliação, dos quais 30 para a concordância;
  - 40 para desenvolver as regras.
  - Só os IDs vão para o git.
- **Os ficheiros de anotação no git têm só os IDs e as posições:** os resumos não se redistribuem.
  O texto vem do corpus, e os scripts verificam que as posições batem certo.
- **O guia de anotação é um rascunho**, com as decisões em aberto no fim; quem o fecha é o grupo.

**F8 — tomadas a 25 nov** (o pormenor está no fim de `annotations/guia_anotacao.md`):

- **Casos-limite do guia:** a Universidade do Minho é ORG; programas e projetos (Erasmus) não; software
  e escalas com nome próprio não são METODO; anotam-se todos os métodos mencionados; unidades que não
  são pessoas ("12 empresas") contam como AMOSTRA.
- **Ferramenta:** uma página local, `annotations/anotar.html`, em vez do doccano. Exporta no formato do
  doccano e foi testada (posições em code points, como o Python).
- **Um só anotador (A) faz manualmente os 40 de desenvolvimento e os 100 reservados**, sem sessão de treino em
  conjunto. Primeiro os 40; depois deles o guia congela, e só então os 100.
  - **Falta decidir quem é o anotador B dos 30 da concordância.** Sem B não há concordância entre
    anotadores, que o enunciado pede (checklist da secção 9).
- **Depois dos 40 (25 nov), o guia ganhou cinco regras e congelou:**
  - na amostra conta-se a contagem das pessoas, não a dos grupos ("20 alunos de duas turmas");
  - "questionário" é METODO como forma de recolha e no seu desenvolvimento, mas não como objeto
    concreto ("Questionário TUE");
  - nomes coordenados ficam num só span ("Universidades do Minho e do Algarve");
  - "município de X" é ORG quando é a instituição e LOC quando é o território;
  - "análise de casos concretos" e "estudos de caso" são METODO.

  Estas regras saíram de casos tratados de formas diferentes nos 40. As regras do extrator só se
  afinam com os 40; o que se vir nos 100 não volta para elas.
- **Regras do extrator: versão 2, congelada a 25 nov.** Foram afinadas só nos 40, com regras gerais
  tiradas do guia ou de famílias de métodos. Os termos que só aparecem num desses documentos ficam de
  fora, para os números dos 40 não inflacionarem à toa.
  - F1 exato nos 40: 0,434 → 0,684 (`results/ie/desenvolvimento_v*.csv`).
  - O valor é otimista: no artigo, reporta-se o dos 100 reservados, avaliado uma vez.
- **Anotação manual dos 100 pelo anotador A** (`annotations/ie_A.jsonl`, entregue a 25 nov às 21:26; 396
  entidades):
  - **Tempo indicado pelo anotador** (para a F10, custo): 3 h para os 40 e 9 h para os 100, cerca de
    4,5 e 5,4 min por resumo.
  - **A ordem não foi a do procedimento.** As 9 h não cabem depois de o guia congelar (20:29), por
    isso a maior parte dos 100 foi anotada em paralelo com os 40, antes das decisões 11–15.
  - **Revisão com o guia congelado: feita antes da entrega** (confirmado pelo anotador A a 26 nov).
    O A reviu os 100 entre o congelamento (20:29) e a exportação (21:26), e o `ie_A.jsonl` já é a
    versão revista.
    - O título do commit `c26728b` ("antes da revisão") está errado.
    - Não ficou guardada uma versão anterior à revisão, por isso **não se sabe quantas entidades a
      revisão mudou**.
    - Uma nova exportação da página (26 nov, 01:08) tem as mesmas 396 etiquetas.
  - **Ajuda à revisão** (26 nov, `src/extracao/revisao_ie.py`): uma pesquisa de palavras, como um Ctrl+F.
    - Para cada decisão do guia que se reconhece por palavras (números, "questionário", nomes
      coordenados, município/concelho, casos, software, escalas, siglas entre parênteses), lista as
      passagens e as etiquetas que o próprio anotador lhes deu.
    - Não usa o extrator nem sugere etiquetas.
    - A IA não abriu a lista: só viu as contagens.
    - Ficou pronta depois da revisão do A e não foi usada nela. Pode servir ao anotador B ou à
      resolução das discordâncias.
  - No artigo, descreve-se a ordem tal como aconteceu. As regras do extrator não foram afetadas: só
    se afinaram nos 40, e a IA não viu os 100.

**F7 — tomada a 23 nov: BERTopic (UMAP + KMeans) com k = 15** (`config.yaml` → `topicos.escolha`).

Justificação, para a secção de metodologia do artigo (números de `results/topicos/selecao_k.csv`):
- **Coerência:** o BERTopic tem C_V mais alta do que o LDA em todos os k (0,700–0,740 contra
  0,592–0,673), e **nos dois modelos o máximo é em k = 15** (0,740 e 0,673). O NPMI do BERTopic em
  k = 15 é 0,154.
- **Silhueta:** baixa em todos os k (0,042–0,073), como é habitual em texto, porque os temas de
  investigação misturam-se. Não serviu para desempatar.
- **NMI com as escolas:** cerca de 0,42 em k = 15. Os tópicos seguem as escolas em parte, mas não as
  copiam, e é isso que permite encontrar temas transversais.
- **Inspeção das palavras** (`selecao_palavras.json`):
  - com k = 15, cada tópico do BERTopic lê-se como um tema (materiais, educação, software, saúde,
    direito, gestão, sustentabilidade, …);
  - o LDA com k = 15 tem dois tópicos que não são temas de investigação: o tipo de documento
    ("criança, estágio, relatório, …") e vocabulário estatístico ("desempenho, variáveis,
    significativo, efeito, amostra");
  - o BERTopic com k = 20 separa mais alguns temas (música, microbiologia, lean), mas tem um tópico
    sem tema claro ("enfermeiro, lente, alimentar, terapêutico, …").
- **Limitação a referir:** dois tópicos do BERTopic com k = 15 (T4, ensino e intervenção em aula, e
  T14, línguas e tradução) incluem "estágio" entre as palavras principais. Isto é controlado com as
  tendências calculadas com e sem relatórios de estágio.
- A numeração dos tópicos (T0…T14) é a da corrida de seleção; o `--final` pode renumerar.

**Decididos pelo grupo a 26 nov** (antes estavam em aberto):
- rótulo principal: **escola**, como registado a 2 nov;
- mesmo autor: **opção (b)**, medida no script da avaliação final;
- modelo principal: **LinearSVC sobre TF-IDF**; no teste avaliam-se todos os modelos da F6, porque o
  enunciado pede a baseline e pelo menos dois classificadores.

O texto que se segue é o registo de como estavam os pontos antes da decisão. Se algum ponto mudar a divisão, ela tem de ser refeita. Isso só é legítimo enquanto nenhum modelo tiver sido treinado.

1. **Rótulo principal:** escola (recomendado) ou domínio FOS. O enunciado aceita os dois ("área
   científica ou escola"); a escolha tem de coincidir com a meia página registada a 2 nov. A
   implementação segue a recomendação.
2. **Mesmo autor no mestrado e no doutoramento.** A regra das fugas de informação manda pô-los no mesmo grupo, mas o
   `build_corpus.py` nunca lê o autor e só agrupa por cosseno ≥ 0,9, o que raramente junta estes
   casos. Hoje há só 10 grupos com mais de um documento (22 documentos ao todo, o maior com 4), e
   nenhum handle repetido entre as duas coleções. **Decidir antes do primeiro modelo:**
   - (a) agrupar também por um hash do autor, calculado só em memória e nunca guardado, e refazer a
     divisão;
   - (b) manter a divisão e referir isto como limitação, depois de medir quantos casos há.

   **Atualização (6 nov):** os modelos da F6 foram treinados no dev antes desta decisão (ver
   `docs/registo_ia.md`). O teste continua por ver, mas refazer agora a divisão poria no novo teste
   documentos que serviram para escolher o pré-processamento e os hiperparâmetros. **Recomendação:
   (b)**, medindo quantos pares do mesmo autor ficam entre o dev e o teste. A medição usa um hash do
   autor calculado só em memória, e o resultado é só a contagem.

---

## 9. Checklist do enunciado

- [ ] Corpus real, em PT, com ≥ 1 000 docs e licença verificada e documentada
- [ ] Pergunta em 1–2 frases + critérios de sucesso definidos à partida
- [ ] Split dev/teste criado antes dos modelos; teste usado só no fim
- [ ] Lei de Zipf verificada e comentada
- [ ] Pré-processamento justificado, com exemplos e tamanho do vocabulário
- [ ] TF-IDF + ≥ 1 representação alternativa
- [ ] Baseline + ≥ 2 classificadores; CV no dev; F1-macro, F1 por classe e matriz de confusão no teste, com incerteza
- [ ] Ablação
- [ ] Clustering/tópicos com o nº justificado (silhueta/coerência/inspeção) e cada grupo interpretado
- [ ] IE avaliada (P/R) em ≥ 100 docs anotados manualmente; concordância entre anotadores
- [ ] ≥ 30 falhas lidas e categorizadas, com contagens e exemplos
- [ ] Custo computacional (tempo, memória, tokens/custo)
- [ ] Ética: RGPD, enviesamentos, uso indevido, nível de risco no AI Act
- [ ] ≥ 1 funcionalidade adicional
- [ ] Artigo LNCS ≤ 25 páginas, abstract 150–250 palavras, 3–5 palavras-chave, ≥ 8 refs comentadas e verificadas
- [ ] Anexos: avaliação pelos pares (soma dos deltas = 0) + declaração de uso de IA com um caso de erro
- [ ] URL do repositório no artigo; tabela principal reproduzível com um comando; versões e sementes fixadas
- [ ] Zip `TM-GRUPO[G]-OPCAO7` sem dados em bruto nem modelos grandes
- [ ] Demo: documento novo + caso de falha; todos os membros intervêm