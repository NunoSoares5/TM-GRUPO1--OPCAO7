# Referências candidatas — Trabalho relacionado

> **Todas as referências desta lista e as 4 da bibliografia do enunciado (em `artigo/referencias.bib`)
> foram verificadas pelo grupo a 1 dez 2026.**

O enunciado exige **pelo menos 8 referências científicas sobre a tarefa e o tipo de dados, comentadas
criticamente** e **todas verificadas**. Esta lista foi feita a 9 nov 2026 com pesquisa na web
assistida por IA (Claude Code). Para cada entrada foi confirmada a existência e os dados de
publicação numa página oficial (editora, ACL Anthology, ACM, arXiv).

**Antes de citar, cada uma tem de ser verificada por um de nós:**
1. Abrir o link e confirmar autores, ano, local de publicação e páginas.
2. Ler pelo menos o resumo e confirmar que o que está escrito aqui corresponde ao artigo. Os resumos
   abaixo vêm das páginas encontradas e podem ter erros.
3. Escrever o comentário crítico **por palavras nossas**. As "pistas" são só sugestões.
4. Marcar `[x]` e o nome de quem verificou.

O uso de IA nesta pesquisa tem de constar da declaração de uso de IA do artigo.

---

## A. Classificação da área científica a partir de textos

### A1. HDLTex: classificação hierárquica de resumos do Web of Science
- **Referência:** Kowsari, K., Brown, D.E., Heidarysafa, M., Jafari Meimandi, K., Gerber, M.S., Barnes, L.E. (2017). HDLTex: Hierarchical Deep Learning for Text Classification. *16th IEEE International Conference on Machine Learning and Applications (ICMLA)*, pp. 364–371. https://doi.org/10.1109/ICMLA.2017.0-134 · [arXiv:1709.08267](https://arxiv.org/abs/1709.08267)
- **O que faz:** classifica resumos científicos do Web of Science em áreas e subáreas, com uma pilha de redes neuronais (DNN, RNN, CNN), uma por nível da hierarquia. Compara com métodos tradicionais como SVM e Naive Bayes. Publica os conjuntos de dados WOS (por exemplo, WOS-11967: 7 áreas e 35 subáreas).
- **Ligação ao nosso trabalho:** é a mesma tarefa que a nossa: prever a área a partir do resumo.
- **Pistas para o comentário:** está em inglês e usa artigos de revista, não teses. Usa uma hierarquia de áreas, enquanto nós usamos uma classificação plana por escola. Compara com baselines clássicas, como nós.

### A2. Classificação hierárquica de áreas de investigação em grande escala
- **Referência:** Rao, S.X., Egger, P.H., Zhang, C. (2025). Hierarchical classification of research fields in the MAG science network using deep learning. *Quantitative Science Studies*, 6, 1059–1106. https://doi.org/10.1162/qss.a.2 · Pré-publicação: [arXiv:2302.00390](https://arxiv.org/abs/2302.00390), com o título "…in the 'Web of Science' Using Deep Learning". Versão publicada encontrada no registo Crossref do DOI a 1 dez 2026: **abrir o DOI e confirmar**. O título publicado já diz "MAG", o que confirma a nota de L. Waltman abaixo.
- **O que faz:** atribui a cada publicação, a partir do resumo, uma área em três níveis (disciplina, campo, subcampo), com várias etiquetas por publicação. Usa 44 disciplinas, 718 campos e 1 485 subcampos. Compara CNN, RNN e Transformers em milhares de experiências. Uma revisão pública de L. Waltman nota que, apesar do título, os dados vêm do Microsoft Academic Graph.
- **Ligação:** mostra o que é possível com dados massivos. Ajuda a pôr o nosso F1 em perspetiva.
- **Pistas:** a escala e a língua são muito diferentes das nossas. Permite várias etiquetas, enquanto nós atribuímos uma escola por documento. Isto toca na interdisciplinaridade, que é uma das nossas categorias de falha.

### A3. Teses e dissertações em português: classificação com bag-of-words
- **Referência:** Paixão, C.A. (2025). Textual patterns and machine learning classification in academic writing: a linguistic analysis of theses and dissertations from a Brazilian graduate program. *Journal of Speech Sciences*, 14, e025018. https://econtents.sbu.unicamp.br/inpec/index.php/joss/article/view/20586
- **O que faz:** analisa 1 270 documentos de um programa de pós-graduação da UFMG (730 dissertações de mestrado e 540 teses de doutoramento). Classifica mestrado vs doutoramento com bag-of-words; o Gradient Boosting é o melhor modelo.
- **Ligação:** são teses e dissertações em português classificadas com representações do tipo das nossas. O tipo (mestrado ou doutoramento) também é uma variável no nosso corpus.
- **Pistas:** usa português do Brasil, um só programa, e uma tarefa binária diferente da nossa. Confirma que modelos simples sobre bag-of-words funcionam bem em texto académico.

## B. Tópicos na produção científica e a sua evolução no tempo

### B1. Tópicos em resumos da PNAS, com temas "quentes" e "frios"
- **Referência:** Griffiths, T.L., Steyvers, M. (2004). Finding scientific topics. *Proceedings of the National Academy of Sciences*, 101(suppl. 1), 5228–5235. https://doi.org/10.1073/pnas.0307752101
- **O que faz:** aplica LDA (com amostragem de Gibbs) a resumos da PNAS de 1991 a 2001. Escolhe o número de tópicos e mostra que os tópicos encontrados correspondem às categorias atribuídas pelos autores. Identifica tópicos "quentes" e "frios" pela evolução ao longo dos anos.
- **Ligação:** **é o trabalho mais parecido com o nosso desenho:** resumos, anos e categorias conhecidas, com tópicos comparados às categorias e tendências temporais.
- **Pistas:** usa só o LDA e uma única revista. O critério de "quente/frio" pode ser comparado com o nosso teste de Mann-Kendall.

### B2. Modelos de tópicos dinâmicos
- **Referência:** Blei, D.M., Lafferty, J.D. (2006). Dynamic topic models. *Proceedings of the 23rd International Conference on Machine Learning (ICML '06)*, pp. 113–120. https://doi.org/10.1145/1143844.1143859
- **O que faz:** estende o LDA para que os tópicos mudem ao longo do tempo. Demonstra-o com o arquivo da revista *Science* de 1880 a 2000.
- **Ligação:** é a alternativa "de raiz" à nossa abordagem. Nós ajustamos tópicos fixos e medimos a proporção de cada tópico por ano.
- **Pistas:** justificar porque não o usamos (complexidade, custo computacional, 14 anos é um período curto) e que limitação isso traz: o vocabulário de um tópico não muda ao longo dos anos.

### B3. A história das ideias numa área científica, com tópicos
- **Referência:** Hall, D., Jurafsky, D., Manning, C.D. (2008). Studying the History of Ideas Using Topic Models. *Proceedings of EMNLP 2008*, pp. 363–371. https://aclanthology.org/D08-1038/
- **O que faz:** aplica LDA aos artigos da ACL Anthology e acompanha o peso de cada tópico ao longo do tempo. Por exemplo, os métodos probabilísticos crescem a partir de 1988. Propõe a "entropia de tópicos" para medir a diversidade de conferências e mostra que as conferências convergem.
- **Ligação:** usa o mesmo método que nós: proporção de tópicos por ano, calculada depois de ajustar o modelo. A entropia de tópicos pode servir para comparar a diversidade temática entre escolas.
- **Pistas:** é uma única área (NLP) e só artigos de conferência. Discute os limites de interpretar tópicos como "ideias".

### B4. Mapear o portefólio de uma instituição: as bolsas dos NIH
- **Referência:** Talley, E.M., Newman, D., Mimno, D., Herr II, B.W., Wallach, H.M., Burns, G., Leenders, M., McCallum, A. (2011). Database of NIH grants using machine-learned categories and graphical clustering. *Nature Methods*, 8(6), 443–444. https://doi.org/10.1038/nmeth.1619
- **O que faz:** combina tópicos LDA com uma visualização em grafo para organizar as bolsas financiadas pelos National Institutes of Health (EUA). Isto permite à instituição ver o que financia (sistema NIHMaps).
- **Ligação:** **tem o mesmo cenário que o nosso**: uma organização que quer mapear a sua própria produção sem ler os documentos um a um.
- **Pistas:** trata propostas de financiamento, não teses. Usa as categorias da própria instituição (institutos dos NIH), tal como nós usamos as escolas.

### B5. Tópicos em teses e dissertações brasileiras ao longo de 30 anos
- **Referência:** Fanton, M., Mota, H.R., Araújo, C.M.B., Silva, M.S., Canuto, R. (2024). Philosophical research in Brazil: A structural topic modeling approach with a focus on temporal and gender trends. *Metaphilosophy*, 55(3), 457–501. https://doi.org/10.1111/meta.12700 · Pré-publicação: https://philarchive.org/rec/FANPRI-2.
- **O que faz:** aplica Structural Topic Modeling (STM) a 12 515 resumos de teses e dissertações de Filosofia defendidas entre 1991 e 2021, do Catálogo de Teses e Dissertações da CAPES (dados abertos). Encontra 74 tópicos em 7 categorias e analisa a sua evolução temporal e a associação ao género do orientador.
- **Ligação:** **é o trabalho mais próximo dos nossos dados:** resumos de teses em português, de um repositório público, analisados ao longo do tempo.
- **Pistas:** cobre uma só área (Filosofia) e português do Brasil, e não tem classificação supervisionada. O STM usa covariáveis como o ano diretamente no modelo, uma alternativa a calcular as proporções por ano depois.

### B6. BERTopic para tendências temporais em resumos científicos
- **Referência:** Liu, Y., Wan, F. (2024). Unveiling temporal and spatial research trends in precision agriculture: A BERTopic text mining approach. *Heliyon*, 10(17), e36808. https://doi.org/10.1016/j.heliyon.2024.e36808
- **O que faz:** aplica BERTopic a 31 534 resumos da Scopus (2000–2023): embeddings Sentence-BERT, UMAP, HDBSCAN e c-TF-IDF. Calcula a proporção de cada tópico por ano e encontra 37 tópicos. Relata que o BERTopic teve melhor coerência do que o LDA.
- **Ligação:** é praticamente o pipeline que planeamos para a F7, aplicado a resumos científicos.
- **Pistas:** os dados são em inglês e de uma só área. A comparação com o LDA usa só coerência, uma métrica com limitações conhecidas (ver C2).

## C. Métodos que usamos (para justificar decisões)

### C1. BERTopic
- **Referência:** Grootendorst, M. (2022). BERTopic: Neural topic modeling with a class-based TF-IDF procedure. [arXiv:2203.05794](https://arxiv.org/abs/2203.05794)
- **O que faz:** gera embeddings dos documentos com modelos Transformer, agrupa-os (HDBSCAN) e descreve cada grupo com um TF-IDF calculado por grupo (c-TF-IDF).
- **Ligação:** é o método da F7. Atenção: alguns trabalhos citam-no como "Grootendorst 2020", que é a versão do software; a referência do artigo é a de 2022.

### C2. Medidas de coerência de tópicos
- **Referência:** Röder, M., Both, A., Hinneburg, A. (2015). Exploring the Space of Topic Coherence Measures. *Proceedings of WSDM '15*, pp. 399–408. https://doi.org/10.1145/2684822.2685324
- **O que faz:** propõe um quadro que decompõe as medidas de coerência em componentes e compara-as com avaliações humanas. É a origem da medida C_V implementada no gensim.
- **Ligação:** justifica a escolha do número de tópicos do LDA pela coerência (o enunciado pede silhueta, coerência e inspeção).

### C3. Embeddings de frases multilingues
- **Referência:** Reimers, N., Gurevych, I. (2020). Making Monolingual Sentence Embeddings Multilingual using Knowledge Distillation. *Proceedings of EMNLP 2020*, pp. 4512–4525. https://doi.org/10.18653/v1/2020.emnlp-main.365
- **O que faz:** torna multilingue um modelo de embeddings de frases por destilação: uma frase e a sua tradução devem ficar no mesmo ponto do espaço.
- **Ligação:** é o método por trás do modelo que usamos (`paraphrase-multilingual-MiniLM-L12-v2`). Confirmado a 1 dez 2026 na documentação oficial do Sentence-Transformers (página "Pretrained Models", secção "Multilingual Models"; fonte: https://github.com/UKPLab/sentence-transformers/blob/master/docs/sentence_transformer/pretrained_models.md): o modelo é descrito como "Multilingual version of paraphrase-MiniLM-L12-v2, trained on parallel data for 50+ languages", e a secção remete para este artigo ("Details are in our publication…"). O model card no Hugging Face só cita o Sentence-BERT (2019), por isso citam-se os dois. Cita-se com o Sentence-BERT original (Reimers & Gurevych 2019), que já está na bibliografia do enunciado.

### C4. RSLP: stemmer para o português
- **Referência:** Orengo, V.M., Huyck, C. (2001). A Stemming Algorithm for the Portuguese Language. *Proceedings of the 8th International Symposium on String Processing and Information Retrieval (SPIRE 2001)*, pp. 186–193. https://doi.org/10.1109/SPIRE.2001.989755
- **O que faz:** remove sufixos por regras, em 8 passos com listas de exceções, sem dicionário. Relata melhor desempenho do que a versão portuguesa do algoritmo de Porter.
- **Ligação:** é o stemmer da F4. A tabela de vocabulário mostra uma redução de 46%.

### C5. Modelos de linguagem para o português europeu
- **Referência:** Rodrigues, J., Gomes, L., Silva, J., Branco, A., Santos, R., Lopes Cardoso, H., Osório, T. (2023). Advancing Neural Encoding of Portuguese with Transformer Albertina PT-*. In: *Progress in Artificial Intelligence (EPIA 2023)*, LNCS, pp. 441–453. Springer. https://doi.org/10.1007/978-3-031-49008-8_35
- **O que faz:** apresenta o Albertina, um encoder Transformer (baseado no DeBERTa) com variantes para o português europeu e o do Brasil, disponível com licença livre.
- **Ligação:** a maioria do nosso corpus é PT-PT, e o BERTimbau (Souza et al. 2020, na bibliografia do enunciado) é PT-BR. É relevante se fizermos fine-tuning (opcional, no Colab) ou para justificar porque não o fizemos.

### C6. Testes de significância em NLP
- **Referência:** Dror, R., Baumer, G., Shlomov, S., Reichart, R. (2018). The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing. *Proceedings of ACL 2018*, pp. 1383–1392. https://doi.org/10.18653/v1/P18-1128
- **O que faz:** propõe um protocolo para escolher o teste estatístico adequado em NLP e mostra que muitos artigos ignoram ou usam mal estes testes.
- **Ligação:** justifica os intervalos de confiança por bootstrap e a comparação emparelhada entre modelos que o enunciado pede ("com a incerteza associada a cada valor").

## D. Dados semelhantes

### D1. Corpus de resumos de teses e dissertações brasileiras (CAPES)
- **Referência:** Soares, F., Yamashita, G.H., Anzanello, M.J. (2018). A Parallel Corpus of Theses and Dissertations Abstracts. In: *Computational Processing of the Portuguese Language (PROPOR 2018)*, LNCS. Springer. https://doi.org/10.1007/978-3-319-99722-3_35 · [arXiv:1905.01715](https://arxiv.org/abs/1905.01715)
- **O que faz:** constrói um corpus paralelo português–inglês com cerca de 240 000 resumos do Catálogo de Teses e Dissertações da CAPES e usa-o para tradução automática.
- **Ligação:** é o equivalente brasileiro da nossa fonte. Mostra que os resumos em duas línguas são comuns, que é o problema que resolvemos com deteção de língua.
- **Pistas:** o objetivo é tradução, não classificação nem tópicos.

---

## Notas para o texto

- **Lacuna que podemos afirmar, com cuidado:** nas pesquisas feitas **não encontrámos** trabalhos que classifiquem a escola ou área de teses em **português europeu** a partir do resumo, nem que acompanhem os tópicos da produção de uma universidade portuguesa. Escrever "não encontrámos", nunca "não existe".
- **Já na bibliografia do enunciado** e relevantes: Blei, Ng & Jordan (2003, LDA), Reimers & Gurevych (2019, Sentence-BERT), Souza et al. (2020, BERTimbau), Manning et al. (2008), Jurafsky & Martin, e o Regulamento (UE) 2024/1689.
- **Possíveis extras**, se quisermos aprofundar: Mann (1945) / Kendall (1975) para o teste de tendência; Sebastiani (2002) sobre classificação de texto. Ainda não foram pesquisados nem verificados.
