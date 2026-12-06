# Considerações éticas e legais (F11)

Base para a secção de ética do artigo. Os números vêm de `results/` (o ficheiro está indicado em cada caso). As referências legais foram confirmadas nos textos oficiais (EUR-Lex e Diário da República) a 1 dez 2026; em cada uma está indicado onde.

## 1. Dados, licenças e termos de utilização

- **Origem.** Os dados são metadados públicos do RepositóriUM, recolhidos por OAI-PMH, com pausas
  entre pedidos e um User-Agent que identifica o projeto (`src/dados/harvest.py`). Só entram documentos em
  acesso aberto.
- **Licenças** (`results/caracterizacao/licencas.csv`). 43,4% dos documentos selecionados não indicam
  licença, apesar de estarem em acesso aberto. Nos restantes, a mais frequente é a CC BY-NC-ND 4.0
  (23,1%). As licenças ND não permitem distribuir obras derivadas.
- **O que fazemos com os textos.** Fazemos mineração de texto e reportamos estatísticas, modelos e
  excertos curtos. **Não redistribuímos os resumos:**
  - desde 28 nov, os dados (`data/`, com os resumos) estão num repositório GitHub **privado**, só
    para os membros do grupo;
  - antes de o código ser publicado ou entregue, o `data/` sai do histórico do git. O que se publica
    são os scripts e a lista de handles (`data_manifest/handles.txt`);
  - as anotações guardam só IDs e posições.
- **Base legal.** A mineração de texto e dados para fins de investigação científica está prevista no
  art. 3.º da Diretiva (UE) 2019/790 ("Prospeção de textos e dados para fins de investigação
  científica": exceção para os organismos de investigação, sobre obras a que tenham acesso legal;
  confirmado no texto oficial no EUR-Lex a 1 dez 2026). Em Portugal, a diretiva foi transposta pelo
  Decreto-Lei n.º 47/2023, de 19 de junho, que altera o Código do Direito de Autor e dos Direitos
  Conexos (CDADC). Confirmado no Diário da República a 1 dez 2026 (art. 3.º do decreto-lei):
  - **CDADC, art. 75.º, n.º 2, alínea v):** é lícita a reprodução de obras "legalmente acessíveis",
    feita por organismos de investigação, "para a realização de prospeção de textos e dados […] para
    fins de investigação científica". Tem o mesmo âmbito do art. 3.º da diretiva;
  - **art. 75.º, n.º 6:** "organismo de investigação" inclui expressamente as universidades, e
    "prospeção de textos e dados" é "qualquer técnica de análise automática […] a fim de produzir
    informações, tais como padrões, tendências e correlações";
  - **art. 76.º, n.º 4:** as cópias feitas ao abrigo da alínea v) "devem ser armazenadas com um nível
    de segurança adequado" e podem ser conservadas enquanto for necessário, "incluindo para
    verificação dos resultados da investigação". Justifica guardar os dados num repositório
    privado, para reprodução, e não os publicar;
  - a alínea w) do mesmo n.º 2 é a exceção geral (para qualquer fim), que os titulares podem
    afastar com uma reserva expressa; o trabalho apoia-se na alínea v).

## 2. Dados pessoais (RGPD)

- **Os resumos são obras com autor identificável.** Um handle leva ao registo público, com o nome do
  autor. Por isso, o corpus está **pseudonimizado, não anonimizado**.
- **O que se descarta** (`src/dados/build_corpus.py`): os nomes do autor e dos orientadores e a nota final.
  Não aparecem em `data/processed/`, nos resultados nem no artigo. Ficam só nos XML da recolha
  (`data/raw/`), que estão no repositório privado do grupo e não se publicam.
- **A extração de informação nunca devolve pessoas** (tipo PER). Mesmo assim, há erros conhecidos em
  que pedaços de nomes de pessoas estudadas saem como ORG ou LOC (F8).
- **A medição do mesmo autor no dev e no teste** usou um hash do nome, calculado só em memória.
  Só saíram contagens (`results/teste/info.json`).
- **Dados de estudos com pessoas.** Muitos resumos descrevem participantes (crianças, doentes,
  trabalhadores). O sistema não extrai nem cruza esses dados, mas um uso que o fizesse teria de ser
  avaliado à parte.

## 3. Enviesamentos do corpus

- **Escolas muito desequilibradas** (`results/caracterizacao/escolas.csv`):
  - a Engenharia tem 39,8% dos documentos;
  - a Enfermagem tem 0,5% (104), e o I3Bs 0,2% (39).
- **Quem fica de fora** (`results/caracterizacao/funil.csv`):
  - 3 830 dos 27 707 registos com resumo em português de pelo menos 50 palavras (13,8%) não estão em
    acesso aberto, por
    estarem embargados ou restritos, e foram excluídos. Se o embargo for mais comum nalgumas áreas
    (por exemplo, trabalhos com empresas), essas áreas ficam sub-representadas;
  - 226 registos não têm resumo em português, e 127 só o têm em inglês.
- **Variante do português** (`results/caracterizacao/variante.json` e `variante.csv`):
  - entre 1,7% e 4,1% dos resumos estão em português do Brasil;
  - nos doutoramentos, a proporção sobe para entre 4,8% e 9,6%;
  - no Direito chega a 3,9–9,3%, e nas Ciências Sociais a 4,4–8,7%.
  
  As ferramentas usadas (spaCy, lista AO90, stopwords) estão pensadas para o PT-PT. Um sistema
  treinado com uma população tende a funcionar pior noutra, como se viu na aula.
- **O depósito muda com o tempo** (`results/caracterizacao/docs_por_ano.csv`):
  - o nº de documentos por ano passa de 871 (2012) para 1 992 (2022);
  - a proporção de grafia anterior ao AO90 desce de 23,4% para 1,4% (`ortografia_ao90.csv`), e foi
    normalizada para não criar um "tópico" que é só ortografia.

  Parte do que parece uma tendência pode refletir a política de depósito, e não a investigação.
- **Tipo de documento.** Os relatórios de estágio entram no corpus. Dois tópicos (T4 e T14) misturam
  o tema com o tipo de documento (`results/topicos/final_bertopic_k15/topicos.csv`).

## 4. Enviesamentos e limites dos modelos

- **O desempenho não é igual entre escolas** (`results/teste/f1_por_escola.csv`, LinearSVC):
  - o F1 vai de 0,952 no Direito a 0,786 nas Ciências;
  - no I3Bs é 0,400 [0,000–0,727], com só 8 documentos no teste.

  Uma ferramenta destas representaria pior as unidades pequenas e interdisciplinares. Classificar
  um trabalho interdisciplinar numa escola "errada" não é um erro do trabalho.
- **O modelo envelhece** (`results/classificacao/temporal.csv` e `temporal_por_escola.csv`):
  - treinado em 2012–2020 e validado em 2021–2025, o F1-macro é 0,791, contra 0,814 em divisões
    aleatórias com os mesmos tamanhos;
  - a Medicina perde 0,10.

  Em uso real, seria preciso voltar a treinar e monitorizar o modelo.
- **A extração de informação é desigual** (`results/ie/avaliacao.csv`): o F1 exato é 0,426 na ORG e
  0,675 na AMOSTRA. Um mapa das colaborações externas feito com ela ficaria incompleto e favoreceria
  os nomes que o NER reconhece melhor.
- **Os tópicos são uma leitura, não um facto.** Os rótulos são uma interpretação: a concordância
  entre os rótulos independentes de dois membros foi de 40% estrita e 73% com as parciais
  (`annotations/topicos_rotulos_final.csv`). Só um tópico tem tendência significativa depois da
  correção para comparações múltiplas (`tendencias.csv`).

## 5. Riscos de uma utilização indevida

- **Rankings** de escolas, departamentos ou orientadores por volume ou por "temas em alta". Os dados
  não medem a qualidade, e a cobertura depende do depósito e do acesso aberto.
- **Decisões de financiamento ou de abertura de cursos** com base nas tendências. Com a correção, só
  uma é significativa.
- **Avaliação de estudantes ou de investigadores**, por exemplo assinalar dissertações "fora da
  área" da escola ou perfilar autores.
- **Mitigações:**
  - usar só em agregado e para exploração;
  - manter uma pessoa a decidir;
  - mostrar sempre a incerteza (os IC95%);
  - não usar para decisões sobre pessoas.

## 6. Regulamento Europeu da Inteligência Artificial

Regulamento (UE) 2024/1689, alterado pelo Regulamento (UE) 2026/1744 (ver o calendário abaixo).

- **Como ferramenta de mapeamento agregado da investigação**, o sistema não está entre os casos de
  risco elevado do Anexo III (lista dos domínios confirmada no texto oficial a 1 dez 2026). É, por
  isso, de **risco mínimo**.
- **Literacia em IA (art. 4.º).** Na versão original (2024), o art. 4.º obrigava prestadores e
  responsáveis pela implantação a garantir, na medida do possível, um nível suficiente de literacia
  em IA. **O Regulamento (UE) 2026/1744 (art. 1.º, ponto 5) substituiu o art. 4.º:** "Os prestadores
  e responsáveis pela implantação de sistemas de IA adotam medidas para promover a literacia no
  domínio da IA do seu pessoal […]. Esta obrigação não exige que os prestadores ou responsáveis pela
  implantação garantam que as pessoas atinjam qualquer nível específico de literacia no domínio da
  IA." Texto português confirmado no EUR-Lex a 1 dez 2026. Sugestão de leitura (a decidir pelo
  grupo): para a Reitoria, se usasse o sistema,
  isto significa formar quem o usa (por exemplo, explicar que as previsões têm erro e que os tópicos
  são uma interpretação), sem um nível mínimo exigido.
- **Passaria a risco elevado** se fosse usado:
  - para avaliar estudantes, os resultados da aprendizagem ou o acesso a formação (Anexo III,
    ponto 3, "Educação e formação profissional", alíneas a) a d));
  - para decisões sobre investigadores ou trabalhadores, como contratação, promoção ou avaliação de
    desempenho (Anexo III, ponto 4, "Emprego, gestão de trabalhadores e acesso ao emprego por conta
    própria", alíneas a) e b)).

  Nesses casos haveria obrigações de gestão de risco, de qualidade dos dados, de documentação e de
  supervisão humana.
- **Calendário.** O *Digital Omnibus on AI* é o **Regulamento (UE) 2026/1744, de 8 de julho de 2026**
  (JO L, 2026/1744, 24.7.2026; em vigor desde o terceiro dia após a publicação). O art. 1.º, ponto 40,
  alínea b), substitui o art. 113.º, terceiro parágrafo, alínea c), do Regulamento 2024/1689: as
  obrigações dos sistemas de risco elevado do art. 6.º, n.º 2, e do Anexo III aplicam-se a partir de
  **2 de dezembro de 2027**. O 2026/1744 não altera a lista do Anexo III. Confirmado no texto
  oficial (EUR-Lex, versão inglesa) a 1 dez 2026. Não muda a classificação acima: só a data a partir
  da qual as obrigações se aplicariam.

## 7. Uso de assistentes de IA no trabalho

- Os casos de erro estão em `docs/registo_ia.md` e servem de base ao anexo obrigatório.
- **A IA não anotou o ouro** da extração de informação, nem categorizou as falhas.
- **Rótulos dos tópicos:**
  - os dois membros rotularam à parte, antes de verem as sugestões da IA; essas folhas estão no git
    (commit `c96e651`);
  - os rótulos finais são as sugestões da IA, adotadas pelo grupo por consenso.
