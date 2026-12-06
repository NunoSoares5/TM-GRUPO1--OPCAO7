# Guia de anotação — extração de informação (F8)

> **Congelado a 25 nov, depois dos 40 de desenvolvimento.** Escrito com assistência de IA; as
> decisões sobre os casos-limite foram tomadas pelo grupo (lista no fim). Já não muda: uma dúvida
> nos 100 fica em comentário e não altera o guia nem as regras do extrator. O guia é nosso; as
> anotações são feitas só por nós.

## Para que serve

A Reitoria quer saber, sem ler os resumos:
- com que **organizações** a investigação se liga;
- **onde** decorre;
- que **métodos** usa;
- com que **amostras**.

Anotamos estas quatro entidades à mão, em 100 resumos do dev reservados, para medir a precisão e a
revocação do extrator (`src/extract.py`).

## Regras gerais

1. **Anota-se o que está escrito**, sem inferir. "Um hospital do Norte" não tem organização com
   nome; tem só o local, "Norte".
2. **Cada menção conta**: se "Braga" aparece três vezes, são três entidades.
3. **O span é a expressão mínima completa:**
   - sem artigos nem preposições no início ("em Portugal" → `Portugal`);
   - sem pontuação no fim;
   - com os modificadores que fazem parte do nome ("Câmara Municipal de Guimarães");
   - nomes coordenados que partilham uma parte ficam num só span: `Universidades do Minho e do
     Algarve`. Na análise, contam como duas organizações. Nomes sem nenhuma parte em comum
     ("entrevistas, questionários e checklists") são entidades separadas.
4. **Sem sobreposições.** Cada pedaço de texto tem no máximo um tipo. Uma organização cujo nome
   inclui um local fica só ORG: "Hospital de Braga" é `ORG`, e o "Braga" lá dentro não se anota.
5. **Sigla e nome por extenso são duas entidades:** "União Europeia (UE)" → `União Europeia` e `UE`.
   - Quando a sigla parte o nome ao meio, "Agrupamento de Centros de Saúde (ACES) Ave-Famalicão" dá
     `Agrupamento de Centros de Saúde` e `ACES`, e "Ave-Famalicão" fica sem etiqueta.
6. **Nunca se anotam pessoas** (autores citados, participantes, poetas estudados…). A IE não
   devolve pessoas.
7. **Em caso de dúvida,** anota-se e deixa-se um comentário na página de anotação. As dúvidas discutem-se em
   grupo e, se for preciso, o guia muda.

## Tipos

### ORG — organização com nome

- **Sim:**
  - empresas (`Bosch Car Multimedia`);
  - hospitais e centros hospitalares (`Centro Hospitalar do Alto Ave`);
  - autarquias (`Câmara Municipal de Guimarães`):
    - "município de X" e "concelho de X" são ORG quando se referem à instituição, que age, decide
      ou tem os dados ("plataformas de dados do município de Guimarães" → `município de Guimarães`);
    - quando se referem ao território, são LOC e anota-se só o nome ("no concelho de Guimarães" →
      `Guimarães`);
  - escolas e agrupamentos com nome (`Agrupamento de Escolas de Maximinos`);
  - universidades e institutos, incluindo a `Universidade do Minho` (filtra-se depois, na análise);
  - associações e IPSS com nome;
  - organismos públicos (`INE`, `IEFP`, `Administração Tributária`);
  - organizações internacionais (`União Europeia`, `UNESCO`, `OCDE`).
- **Não:**
  - organizações sem nome ("uma empresa do setor têxtil", "as escolas do concelho");
  - áreas e disciplinas ("Gestão de Recursos Humanos", "Direito");
  - programas e projetos ("Erasmus", "Horizonte 2020");
  - leis, revistas e normas ("ISO 9001");
  - doenças e substâncias.

### LOC — local com nome

- **Sim:**
  - países, regiões, distritos, concelhos, cidades, freguesias e bairros;
  - acidentes geográficos com nome (`Rio Ave`, `Serra da Estrela`);
  - regiões compostas, inteiras (`Norte de Portugal`, `Alto Minho`).
- **Não:**
  - adjetivos ("português", "europeu", "minhoto");
  - "o Estado" no sentido de instituição;
  - locais genéricos ("meio rural", "uma cidade do interior");
  - "município de X" ou "concelho de X" quando é a instituição (é ORG; ver acima);
  - locais dentro do nome de uma organização (ver a regra 4).

### METODO — método ou técnica de recolha ou de análise de dados

- **Sim:** `questionário`, `inquérito por questionário`, `entrevistas semiestruturadas`, `grupo
  focal`, `estudo de caso`, `revisão sistemática da literatura`, `análise de conteúdo`,
  `investigação-ação`, `observação participante`, `regressão logística`, `análise fatorial
  confirmatória`, `método dos elementos finitos`, `espectroscopia`, `cromatografia`,
  `aprendizagem automática`.
- **O span** é o nome do método com os modificadores que o especificam ("entrevistas
  semiestruturadas"), sem os verbos ("foram realizadas").
- **Anotam-se todos os métodos mencionados**, mesmo os que o estudo não usou.
- **Questionário:**
  - é METODO quando é a forma de recolha de dados ("foi aplicado um questionário" →
    `questionário`; `inquérito por questionário`);
  - é METODO quando se fala do seu desenvolvimento, em todo o span (`desenvolvimento de um
    questionário`), e os passos da validação também (`apreciação de conteúdo do questionário`,
    `análise da validade fatorial e interna`);
  - não é METODO o questionário como objeto concreto, com nome ou retomado mais à frente
    ("Questionário TUE", "o questionário TUE foi considerado válido").
- **Estudos de caso:**
  - "estudo de caso", "estudos de casos" e "análise de casos concretos" são METODO;
  - o número fica de fora ("três estudos de caso" → `estudos de caso`);
  - os casos como objetos não se anotam ("no primeiro caso", "o recinto dos casos de estudo").
- **Não:**
  - palavras genéricas sozinhas ("metodologia", "análise", "estudo", "abordagem", "investigação");
  - software ("SPSS", "NVivo", "MATLAB");
  - escalas e instrumentos com nome próprio ("Utrecht Work Engagement Scale", "UWES").

### AMOSTRA — dimensão da amostra do estudo

- **Sim:**
  - número e quem é contado: `230 participantes`, `25 crianças`;
  - "N = 230" ou "n=30": `N = 230`, `n=30`;
  - `amostra de 44 alunos`;
  - números por extenso: `trinta professores`;
  - unidades que não são pessoas: `12 empresas`, `30 amostras de solo`.
- **O span** inclui o número e o nome que o segue, quando existe.
- **Pessoas e grupos:** quando há uma contagem das pessoas e outra dos grupos de onde vêm ("20
  alunos de duas turmas"), anota-se só a das pessoas (`20 alunos`). Os grupos só se anotam quando
  são a única contagem ("alunos de duas turmas" → `duas turmas`).
- **Não:**
  - percentagens ("45% dos inquiridos");
  - anos e idades ("entre os 6 e os 10 anos");
  - números que não são a amostra do estudo ("3 capítulos", "2 fases").

## Procedimento

1. **Ferramenta:** a página local `annotations/anotar.html`, aberta no browser. Funciona sem
   internet e não envia nada para fora. Foi escolhida pelo grupo a 25 nov, em vez do doccano.
   - Abrir nela os ficheiros de `data/interim/anotacao/`, que se geram com
     `python -m src.extract --exportar` e não estão no git.
   - O texto não se pode alterar na página, por isso as posições batem sempre com o corpus.
   - A exportação tem o formato do doccano (`label: [[início, fim, tipo], …]`), e o `--guardar`
     lê-a diretamente.
2. **Desenvolvimento:** o anotador A anota os 40 documentos de desenvolvimento
   (`annotations/ie_desenvolvimento_ids.txt`), **antes** dos 100.
   - Servem para afinar as regras do extrator e para acertar o guia.
   - As dúvidas que surgirem aqui mudam o guia; depois dos 40, o guia congela.
3. **Avaliação:**
   - o anotador A anota os 100 reservados (`ie_avaliacao_ids.txt`) com o guia congelado;
   - o que A vê nos 100 não volta para as regras do extrator, que só se afinam com os 40;
   - o anotador B anota, **sem ver as anotações de A**, os 30 de `ie_concordancia_ids.txt`, que
     fazem parte dos 100.
4. **Concordância:**
   - guardar as duas exportações com `python -m src.extract --guardar EXPORT.jsonl NOME`, que fica
     só com os IDs e as posições;
   - medir com `python -m src.extract --concordancia annotations/ie_A.jsonl annotations/ie_B.jsonl`;
   - discutir as discordâncias, registá-las e resolvê-las. Os 30 resolvidos entram no ouro final.
5. **Regras congeladas:**
   - ninguém olha para as saídas do extrator nos 100 reservados;
   - quando as regras estiverem congeladas, corre-se **uma vez**
     `python -m src.extract --avaliar annotations/ie_ouro.jsonl --final`.

## Decisões do grupo (25 nov)

Já estão incorporadas nas regras acima.

| # | Pergunta | Decisão |
|---|---|---|
| 1 | A Universidade do Minho conta como ORG? | sim; filtra-se depois, na análise |
| 2 | Programas e projetos (Erasmus, Horizonte 2020) são ORG? | não |
| 3 | Software (SPSS, NVivo, MATLAB) é METODO? | não |
| 4 | Anota-se o método mencionado ou só o usado? | todos os mencionados |
| 5 | Unidades que não são pessoas ("12 empresas") contam como AMOSTRA? | sim |
| 6 | Escalas e instrumentos com nome próprio (UWES) são METODO? | não |
| 7 | Sigla no meio do nome ("Agrupamento de Centros de Saúde (ACES) Ave-Famalicão") | o nome e a sigla são ORG; o resto fica sem etiqueta |
| 8 | Ferramenta | página local (`annotations/anotar.html`), com uma cor por membro |
| 9 | Quem anota os 40 de desenvolvimento? | um só membro, o anotador A, sem sessão de treino em conjunto |
| 10 | Como se dividem os 100? | não se dividem: o anotador A anota-os todos |
| 11 | Contagem das pessoas e dos grupos ("20 alunos de duas turmas") | só a das pessoas; os grupos, só quando são a única contagem |
| 12 | Quando é que "questionário" é METODO? | como forma de recolha e no seu desenvolvimento; não como objeto concreto ("Questionário TUE") |
| 13 | Nomes coordenados ("Universidades do Minho e do Algarve") | um só span; na análise contam como duas organizações |
| 14 | "município de X" / "concelho de X" | ORG quando é a instituição; LOC (só o nome) quando é o território |
| 15 | "análise de casos concretos", "estudos de caso" | METODO, sem o número |

As decisões 11 a 15 saíram dos 40 de desenvolvimento, de casos tratados de formas diferentes.

**Ainda em aberto:** quem é o anotador B, que faz a segunda anotação dos 30 da concordância.
