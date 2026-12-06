# Guia Completo de Defesa Oral e Estudo — Projeto Individual 2 (PPGI0034 / UnB)

**Aluno:** Kelvin Rafael Paulino Buss  
**Disciplina:** PPGI0034 — Redes Neurais e Aprendizado Profundo (Prof. Dr. Díbio Leandro Borges)  
**Tema:** Controle Dinâmico de Orçamento ($N \times L$) e Mitigação de *Overthinking* em SLMs de Raciocínio (`Qwen2.5-1.5B-Instruct` na RTX 3050 6 GB)

---

## 1. Visão Geral Didática: O Que Foi Feito da Fase 1 à Fase 5

Para defender o trabalho com segurança, tenha sempre clara a **linha do tempo honesta** entre desenvolvimento exploratório (simulador) e evidência experimental real em GPU:

1. **Fases 1 e 2 — Desenvolvimento Exploratório em Simulador Ancorado:**
   - **O que é:** Os `8.960` registros históricos (`traces_*.parquet`) foram gerados por um **simulador ancorado** (expansão sintética a partir de âncoras onde o gabarito definia regimes, distratores e comprimento).
   - **Por que não são a evidência principal:** Como apontado na auditoria (`04_Parecer_Revisao_Codex.md`), as métricas altas da Fase 2 (`97,0%` GSM8K, `94,5%` MATH-500, `100%` AUC) refletem a estrutura do simulador, não geração real do `DeepSeek-R1-Distill` em GPU. No artigo e nos slides, elas aparecem **explicitamente** como etapa histórica de prototipagem.

2. **Fase 3 — Piloto de Integração (`GRU` de 1.490 parâmetros):**
   - **O que é:** Treinamos uma política sequencial compacta (`GRU(6,16)+LayerNorm+MLP`, `1.490` params) nos passos simulados e testamos um piloto real em GPU com `10` questões por base em `Qwen/Qwen2.5-1.5B-Instruct` (`70%` vs `60%` no GSM8K = +1 acerto; `40%` vs `60%` no MATH-500).
   - **Lição:** Mostrou a necessidade de dados reais do próprio modelo-alvo e de um protocolo rigoroso sem mistura entre simulação e GPU real.

3. **Fase 4 — Experimento Real em Domínio (`416` questões, `1.664` continuações):**
   - **O que é:** Coleta real em `Qwen/Qwen2.5-1.5B-Instruct` (FP16, RTX 3050 6 GB, limite de `384` tokens, 4 amostras/questão), com janelas causais de `24` tokens, *replay* pareado (`n=192`) e medição online em GPU (`n=96`).
   - **Descoberta central:** Ao inspecionar as `768` continuações de *holdout*, **todas** as trilhas com resposta válida só exibiram `\boxed{}` a **$\le 24$ tokens do fim** (mediana = `0` tokens!). Por isso, a `GRU` intratrilha economizou apenas `~0,9` token frente ao `consensus2` (`57,81%` replay; `55,21%` online). Isso motivou mudar o foco para o **controle inter-lotes (Fase 5)**.

4. **Fase 5 — Controlador Inter-Lotes Congelado (`560` questões inéditas deduplicadas):**
   - **Divisão estrita:** `96` treino (`48`/base), `64` calibração (`32`/base) e `400` *holdout* de replay (`200`/base) entre GSM8K e `MATH excl. MATH-500` (zero interseção com Fases 1–4), além de `96` questões (`48`/base) medidas online em GPU.
   - **Por que `LogReg` e `MLP` ficaram inelegíveis:** Nas questões elegíveis de treino, houve apenas `1` caso de recuperação e `0` de dano (`4/0` somando histórico auxiliar) — abaixo do mínimo exigido (`5` eventos da classe minoritária). Assim, a regra discreta **`one_valid`** foi congelada via SHA-256 (`0956e681...68cf42`).

---

## 2. Glossário Rápido (Termos que Você Precisa Dominar)

- **`sc4_2x2`:** Gera `4` respostas em **dois lotes sequenciais de 2** (`2 + 2`). É a referência pareada justa para medir economia de parar após o 1º lote.
- **`sc4_4x1`:** Gera `4` respostas de uma vez em **um único lote de 4**. É mais rápido na GPU (`12,88 s` GSM8K / `14,04 s` MATH) pelo paralelismo, mas não permite parada antecipada após 2 amostras.
- **`consensus2`:** Para após o 1º lote de 2 se **ambas** as respostas forem válidas e **concordarem**; caso contrário, gera o 2º lote.
- **`one_valid` (Política Congelada):** Para após o 1º lote se **pelo menos uma** resposta válida bastar sem discordância (isto é, concorda ou há apenas `1` resposta válida); só gera o 2º lote se houver **discordância** entre duas válidas ou **nenhuma** resposta válida (`none`).
- **Limite Binomial Unilateral de Clopper-Pearson (97,5%):** Mede o pior risco conservador de perder acertos ao parar no 1º lote. Com `n=200` questões no MATH e `0` perdas observadas, o limite é **`1,83% < 2,00%`** (critério de margem de 2 p.p. **aprovado** no MATH). No GSM8K (`1` ganho e `4` perdas), o limite foi **`5,04% > 2,00%`** (não atingiu a margem confirmatória).
- **ECE (*Expected Calibration Error*):** Mede a diferença média entre confiança prevista e acurácia real. Na Fase 4, havia um bug de argumentos invertidos (`compute_ece(accuracies, confidences)`); após a correção, o ECE online da Fase 4 foi recalculado corretamente (ex.: `7,83%` para `GRU`/`consensus2` vs `11,10%` para `sc4_2x2`).

---

## 3. Roteiro Cronometrado de Fala (5 Minutos — 4 Slides)

### Slide 1 (0:00 – 1:10 | ~1 min 10 s) — Problema e Base ICLR 2026
> *"Bom dia, Professor Díbio. Meu Projeto 2 investiga o controle de orçamento em tempo de teste ($N \times L$) em modelos de linguagem compactos de 1,5 bilhão de parâmetros em GPU local, especificamente o `Qwen2.5-1.5B-Instruct` na RTX 3050 de 6 GB. A literatura recente do ICLR 2026 — Wu et al., Huang et al. (CaTS), Hao et al. e Feng et al. — mostra o dilema entre gerar cadeias longas demais e gastar muitas amostras. Nossa pergunta central é: quando e como a parada precoce intratrilha ($L$) ou inter-lotes ($N$) reduz custo e latência real em GPU sem perder mais de 2 pontos percentuais de acurácia? Aqui à direita resumo a nossa evolução: começamos com um simulador ancorado nas Fases 1–2 e um piloto GRU na Fase 3, e então conduzimos as Fases 4 e 5 com dados reais em GPU e congelamento pré-teste por SHA-256."*

### Slide 2 (1:10 – 2:25 | ~1 min 15 s) — Descoberta da Fase 4 e Controlador da Fase 5
> *"Na Fase 4, coletamos 416 questões reais com 1.664 continuações no `Qwen2.5-1.5B-Instruct` e descobrimos um resultado estrutural importante: nos marcos de decisão de 24 tokens, o delimitador `\boxed{}` só aparece nos últimos 24 tokens da resposta, com mediana zero. Por isso, a poda intratrilha da GRU economizou menos de 1 token frente ao consenso em dois lotes. Isso nos levou à Fase 5, focada na decisão **entre lotes** sobre 560 questões inéditas e deduplicadas entre GSM8K e MATH fora do MATH-500. Como os eventos minoritários no treino foram muito raros — apenas 1 caso de recuperação elegível no treino novo —, tanto a regressão logística quanto o MLP ficaram inelegíveis pela regra de mínimo de eventos, e o critério pré-especificado congelou a regra discreta `one_valid`, ilustrada na figura à direita."*

### Slide 3 (2:25 – 3:55 | ~1 min 30 s) — Resultados Reais de Replay e GPU Online
> *"Aqui estão os resultados reais da Fase 5. No replay pareado de 400 questões, à esquerda, o `one_valid` economizou 15,21% de tokens no GSM8K e 6,52% no MATH. No MATH, teve **zero perdas** em 200 questões, com limite binomial unilateral de **1,83%**, abaixo da margem de 2 pontos percentuais. Já no GSM8K, houve 4 perdas e 1 ganho, com limite de 5,04%, acima da margem. À direita e na tabela abaixo, na medição real online em GPU com 48 questões por base, o `one_valid` reduziu a latência média frente ao `consensus2` para **0,86x** no GSM8K (15,21 s contra 17,61 s, com 36/48 acertos contra 35/48) e **0,93x** no MATH (24,04 s contra 25,98 s, mantendo 14/48 acertos). Também mostramos o lote único `sc4_4x1`, que foi mais rápido pelo paralelismo (12,88 s e 14,04 s), mas teve saldo negativo no MATH."*

### Slide 4 (3:55 – 5:00 | ~1 min 05 s) — Conclusões, Limitações e Reprodutibilidade
> *"Para concluir, destacamos três achados empíricos defensáveis: primeiro, a redução média de latência em GPU para 0,86x e 0,93x com `one_valid`; segundo, a escassez de sinal intratrilha precoce no Qwen2.5-1.5B-Instruct, tornando o controle inter-lotes e a geometria de loteamento os fatores decisivos; terceiro, a transparência estatística de que a margem de 2 p.p. foi confirmada no replay do MATH, mas não no GSM8K. Como limitação principal, registramos a censura pelo teto de 384 tokens no MATH (561 de 800 trilhas sem EOS). Todo o código, testes `pytest` e política congelada por SHA-256 estão no GitHub. Obrigado, fico à disposição para perguntas."*

---

## 4. Perguntas Prováveis do Prof. Díbio e Respostas Prontas

1. **P: Por que os resultados das Fases 1–2 (97% / 94,5%) não são o resultado principal do artigo?**  
   **R:** *"Porque na auditoria verificamos que as 8.960 trilhas históricas eram geradas por um simulador ancorado no gabarito, não por inferência real em GPU. Para manter rigor científico absoluto, rebaixamos as Fases 1–2 a prototipagem simulada e baseamos todas as conclusões do artigo nos experimentos reais das Fases 4 e 5 com `Qwen2.5-1.5B-Instruct` na RTX 3050."*

2. **P: Por que o modelo neural (GRU/MLP) não venceu a regra simples `one_valid`?**  
   **R:** *"Por dois motivos medidos nos dados: primeiro, no `Qwen2.5-1.5B-Instruct` a resposta final `\boxed{}` só surge no final da cadeia, deixando quase zero espaço para poda intratrilha; segundo, na Fase 5 os eventos em que o 2º lote muda o resultado de uma dupla com uma resposta válida foram muito raros, tornando modelos parametrizados inelegíveis frente à regra discreta `one_valid`."*

3. **P: Se o lote único (`sc4_4x1`) foi mais rápido (12,88 s e 14,04 s), por que usar `one_valid` (2x2)?**  
   **R:** *"O `sc4_4x1` aproveita o paralelismo total de 4 sequências na GPU, mas não permite economizar tokens nem computação caso a primeira dupla já baste, além de ter registrado 4 perdas e 1 ganho no MATH online (11/48 vs 14/48). O `one_valid` reduz a latência média frente ao `consensus2` preservando exatamente a acurácia no MATH online (14/48)."*

4. **P: O que significa a censura de `561/800` trilhas no MATH e como isso afeta a conclusão?**  
   **R:** *"Significa que, com teto de 384 tokens na RTX 3050 de 6 GB, 561 de 800 continuações no MATH atingiram o limite antes do token de parada (556 sem resposta válida extraída). Isso delimita nossas conclusões ao orçamento de 384 tokens; um horizonte de 768 tokens fica registrado como trabalho futuro."*
