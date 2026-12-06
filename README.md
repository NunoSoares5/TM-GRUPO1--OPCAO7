# IIA — Text Mining, Opção 7: produção científica da UMinho

Trabalho de grupo de Introdução à Inteligência Artificial (MIA, UMinho, 2026/2027).
O plano está em [PLANO.md](PLANO.md). A utilização de IA está declarada no Anexo B do artigo e em
[docs/registo_ia.md](docs/registo_ia.md).

## Organização do código

O código está em `src/`, numa pasta por fase do trabalho:

| Pasta | Ficheiros | O que faz |
|---|---|---|
| `src/dados/` | `harvest`, `build_corpus`, `characterize`, `split` | Recolha no RepositóriUM, construção e caracterização do corpus, divisão dev/teste |
| `src/preprocessamento/` | `preprocess`, `features` | Tokenização, lematização, stopwords e AO90; representações TF-IDF e embeddings |
| `src/classificacao/` | `classify`, `evaluate`, `ablacao`, `temporal`, `avaliacao_final` | Classificação da escola: CV, métricas com bootstrap, ablação, teste temporal, avaliação no teste |
| `src/topicos/` | `topics` | Tópicos ao longo dos anos (LDA e BERTopic, escolha do k, tendências) |
| `src/extracao/` | `extract`, `revisao_ie` | Extração de informação (ORG, LOC, METODO, AMOSTRA) e a sua avaliação |
| `src/apresentacao/` | `demo`, `figuras`, `tabelas`, `falhas_resumo`, `custo`, `zip_entrega` | Demo, figuras e tabelas do artigo, análise de falhas, custo e zip da entrega |

Cada ficheiro corre a partir da raiz do repositório com `python -m src.<pasta>.<ficheiro>`, por
exemplo `python -m src.dados.harvest`. Os resultados ficam em `results/`, as anotações em
`annotations/` e os notebooks da apresentação em `notebooks/`.

## Reproduzir a tabela principal (um comando)

Depois da instalação (secção seguinte):

```bash
python reproduce.py
```

- Recolhe os dados, se faltarem, constrói o corpus, calcula as representações e treina os modelos
  no conjunto de desenvolvimento.
- Avalia os modelos no teste e compara a tabela com a oficial (`results/teste/tabela_principal.csv`).
  Escreve as duas em LaTeX: `results/reproducao/tabela_principal.tex` e
  `results/teste/tabela_principal.tex`.
- Os modelos e as sementes estão fixados em `config.yaml`, e as versões em `requirements.txt`. Corre
  só em CPU e sem serviços pagos.
- **Quanto demora:** de raiz, 1 a 2 h, quase tudo recolha e embeddings. Com os dados e as caches já
  calculados, ~20 min.
- `python reproduce.py --ensaio` faz o mesmo caminho só com o conjunto de desenvolvimento (~5 min).
  Serve para verificar a instalação.

## Instalação (Python 3.10)

```bash
conda create -n iia python=3.10
conda env config vars set PYTHONNOUSERSITE=1 -n iia   # não misturar pacotes de ~/.local
conda activate iia
# Linux: instalar primeiro o torch só para CPU (sem isto, o pip traz a versão CUDA, com vários GB)
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt                        # inclui o modelo spaCy pt_core_news_lg (568 MB)
python -m nltk.downloader stopwords rslp               # stopwords e stemmer RSLP do NLTK
```

- **Usar o Python 3.10.** A cache do modelo de tópicos da demo (`data/interim/demo/`) só abre no
  Python 3.10.
- **O modelo de tópicos (UMAP) não se reproduz noutro PC,** nem com o Python 3.10: ajustado de novo
  num PC diferente, dá grupos diferentes dos da F7. Por isso, a demo usa a cache guardada, que é o
  modelo da F7. A tabela principal não depende disto.
- **Windows 11 com o Smart App Control ligado:** pode bloquear bibliotecas compiladas do Python 3.10
  (erro "DLL load failed … Uma política de Controlo de Aplicações bloqueou este ficheiro"). Não há
  forma de as marcar como de confiança. Alternativas: um PC Linux ou macOS, desligar o Smart App
  Control ou, em princípio, o WSL (não testado).

## Dados

Todos os comandos correm a partir da raiz do repositório. Este repositório é público e não tem os
dados (`data/raw/`, `data/processed/` e `data/interim/`, com os resumos) nem os modelos: estão num
repositório privado do grupo. Aqui ficam só os IDs (`data/splits/` e `data_manifest/handles.txt`), e
os comandos abaixo reconstroem o resto.

```bash
python -m src.dados.harvest        # recolha OAI-PMH do RepositóriUM (~10 min, ~220 MB em data/raw/)
python -m src.dados.build_corpus   # gera data/processed/corpus.parquet (~6 min)
python -m src.dados.characterize   # caracterização do corpus -> results/caracterizacao/
python -m src.preprocessamento.preprocess     # tokenização e lematização do dev, em cache (~8 min na 1.ª vez)
python -m src.preprocessamento.features       # embeddings do dev, em cache (~25 min com 6 núcleos; ~1 h com 2)
```

## Experiências no dev (o teste não se usa até à avaliação final)

```bash
python -m src.classificacao.classify          # CV dos classificadores (~15 min) -> results/classificacao/cv*.csv
python -m src.classificacao.ablacao           # ablação com o modelo escolhido -> results/classificacao/ablacao.csv
python -m src.classificacao.temporal          # teste temporal (treino ≤ 2020) -> results/classificacao/temporal*.csv
python -m src.topicos.topics --selecao  # coerência, silhueta e NMI para cada k -> results/topicos/
python -m src.topicos.topics --final    # depois de o grupo preencher topicos.escolha no config.yaml
python -m src.extracao.extract --prototipo   # extração de informação no dev, sem os 100 reservados -> results/ie/
```

A anotação da IE segue [annotations/guia_anotacao.md](annotations/guia_anotacao.md).

## Avaliação final, custo e demo

```bash
python -m src.classificacao.avaliacao_final --final   # classificação no teste; já foi feita e recusa repetir -> results/teste/
python -m src.extracao.extract --avaliar annotations/ie_ouro.jsonl --final   # IE nos 100 reservados; já foi feita
python -m src.apresentacao.custo                     # tempo, memória e tamanho de cada etapa (~6 min) -> results/custo/
python -m src.apresentacao.demo resumo.txt           # aplica o pipeline a um resumo novo: escola, tópico e entidades
```

As duas avaliações finais correram uma única vez, a 26 nov 2026. A data e o commit estão em
`results/teste/info.json` e `results/ie/avaliacao_info.json`.

- `data_manifest/handles.txt` é o retrato da recolha original (4 nov 2026). A recolha nunca o
  reescreve, e o corpus só usa os registos que lá estão.
- A divisão desenvolvimento/teste já está congelada em `data/splits/`. **Não correr
  `python -m src.dados.split`.**
- No código, os dados carregam-se com `from src.dados.split import load_dev`.
- O RepositóriUM vai mudando ao longo do tempo. Por isso, uma recolha feita noutro dia pode ter
  alguns documentos a menos, e os carregadores avisam quantos faltam. Para ter dados idênticos aos do
  grupo, usem o `data/raw/` do git, em vez de recolher de novo.

## Figuras, tabelas, notebooks e entrega

Só leem `results/` e `annotations/`: não leem o corpus nem o teste, e não treinam nada.

```bash
python -m src.apresentacao.figuras        # figuras do artigo (PDF e PNG) -> results/figuras/
python -m src.apresentacao.tabelas        # tabelas LaTeX (ablação, IE, custo, tópicos) -> results/tabelas/
python -m src.apresentacao.falhas_resumo  # contagens da análise de falhas, depois de o grupo preencher a categoria
python -m nbconvert --to notebook --execute --inplace notebooks/resultados.ipynb   # resultados (apresentação)
python -m nbconvert --to html notebooks/resultados.ipynb                           # cópia em HTML, sem internet
python -m src.apresentacao.zip_entrega --ensaio   # lista o que entra no TM-GRUPO1-OPCAO7.zip (sem data/)
```

- `notebooks/comandos.ipynb` tem, numa célula cada, os comandos acima e o ensaio da tabela principal
  (`reproduce.py --ensaio`), com o que cada um deve dar. Só tem comandos que não leem o teste nem mudam
  `results/`, e diz quais não se devem correr.
- `notebooks/demo.ipynb` corre o `src.apresentacao.demo` nos resumos inventados de `demo/exemplos/` e tem uma célula
  para o resumo indicado pelo docente. Precisa do Python 3.10 (ver a instalação).
- No Windows, se o `jupyter nbconvert` for bloqueado pelo Controlo de Aplicações, usar
  `python -m nbconvert`, como acima.
