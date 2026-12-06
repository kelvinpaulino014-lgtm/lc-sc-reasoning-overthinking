# Roteiro de Revisão Científica e Auditoria Completa para o CODEX — Projeto 2 (Fases 1 a 5)

**Objetivo:** Vasculhar de forma independente e rigorosa todo o repositório `Projeto_2` (branch `main`, Fases 1 a 5) para identificar **defeitos de código, falhas de simulação, erros de treinamento, vazamento de dados (*data leakage*), vieses estatísticos ou inconsistências entre resultados e texto científico**, e emitir um **veredito objetivo** sobre se o projeto exige uma nova etapa experimental/treinamento ou se está cientificamente completo e pronto apenas para ajustes finais de texto e submissão.

---

## 0. Regras Operacionais para o CODEX

1. **Escopo e Preservação:**
   - Trabalhar sobre `D:\UnB\MESTRADO\DISCIPLINAS\REDES NEURAIS E APRENDIZAGEM DE MAQ\Projeto_2` (branch `main`).
   - **Não apagar** nem sobrescrever resultados existentes (`results/`), checkpoints ou manifestos congelados (`frozen_policy.json`, `frozen_policy.sha256`).
   - Realizar a auditoria em **modo diagnóstico/leitura** (se precisar rodar testes ou scripts de verificação, usar `.\.venv\Scripts\python.exe` sem alterar artefatos finais).
   - Para qualquer execução manual envolvendo o avaliador da Fase 5, incluir `D:\UnB\MESTRADO\DISCIPLINAS\REDES NEURAIS E APRENDIZAGEM DE MAQ\Projeto_2\results\phase5\deps` no `PYTHONPATH` (dependência ANTLR 4.11.1 para SymPy).
2. **Postura Científica Exigida:**
   - Tratar qualquer resultado "bom demais para ser verdade" (ex.: `ROC-AUC = 100,00%` ou `97,0%` de acurácia na Fase 2) como **suspeito até prova em contrário**.
   - Verificar se o artigo final (`fase_5/artigo_fase5_ieee/artigo_fase5_lc_sc.tex`) separa com honestidade absoluta o que veio de **trilhas com expansão simulada/ancorada (Fases 1–2)** vs. o que veio de **geração real em GPU (Fases 3–5)**.

---

## 1. Checklist de Auditoria Técnica e Científica (7 Blocos)

### Bloco 1 — Integridade de Dados e Zero Vazamento (*Data Leakage*)
Auditar todos os splits entre as Fases 1 e 5:
- **Arquivos:**
  - `data/gsm8k_splits.parquet`, `data/math500_splits.parquet`, `data/dataset_summary.json`
  - `results/phase4/inputs.jsonl`, `results/phase4/labels.jsonl`, `results/phase4/split_manifest.json`
  - `results/phase5/inputs.jsonl`, `results/phase5/labels.jsonl`, `results/phase5/split_manifest.json`, `results/phase5/audits.jsonl`
- **O que verificar:**
  1. Interseção vazia (`0` sobreposições) por `question_id` e por texto normalizado (`casefold` + espaços colapsados) entre `train`, `calibration`/`val_calibration` e `test`/`holdout` dentro de cada fase e **entre** fases (Fases 1–3 vs. Fase 4 vs. Fase 5).
  2. Se algum campo de gabarito (`gold_answer`, `answer_gold`, solução ou dificuldade extraída da solução) entra nos arquivos de entrada de inferência (`inputs.jsonl`) ou nos vetores de atributos em tempo de teste.
  3. Integridade dos hashes SHA-256 nos manifestos.

### Bloco 2 — Auditoria Crítica das Simulações e Treinamento das Fases 1 e 2
- **Arquivos:**
  - `scripts/02_collect_cot_traces.py`
  - `scripts/03_run_benchmarks.py`
  - `src/decoders/lc_sc_decoder.py`, `src/decoders/baselines.py`, `src/metrics/entropy_tracker.py`
  - `results/traces_gsm8k.parquet`, `results/traces_math500.parquet`
  - `results/benchmark_results.json`, `results/benchmark_summary_table.csv`
- **O que verificar (ATENÇÃO MÁXIMA):**
  1. Como exatamente `02_collect_cot_traces.py` gerou os `4.480` traços de GSM8K e `4.480` de MATH-500? Há expansão sintética/simulada a partir de âncoras reais? Se sim, como isso afeta a validade externa da curva em "U invertido" e do `L-Stopping`?
  2. Por que na Fase 2 (`scripts/03_run_benchmarks.py`) o `LC-SC (Proposto)` alcançou **`97,0%` no GSM8K**, **`94,5%` no MATH-500** e **`ROC-AUC = 100,00%`** em ambos? Auditar linha a linha `fit_calibration_on_validation`, `trace_clf_lcsc` e `q_clf_lcsc`:
     - Existe algum vazamento sutil de `is_correct_full` / `is_correct` na criação de features ou no cálculo de `ROC-AUC`?
     - O `100,00%` de `ROC-AUC` decorre de separação determinística sintética nas trilhas cacheadas ou de vazamento?
  3. Verificar se as ablações (`NoLStop`, `NoNStop`, `NoLenPenalty`) e o `CaTS` / `Wu LFV` foram simulados de forma justa sobre os mesmos traços.

### Bloco 3 — Auditoria da Fase 3 (Política Neural `GRU` e Piloto GPU)
- **Arquivos:**
  - `src/models/stopping_policy.py`
  - `scripts/02b_train_stopping_policy.py`
  - `scripts/03b_run_online_gpu_benchmark.py`
  - `results/phase3_deep_training/training_metrics.json`, `online_gpu_benchmark_summary.csv`
- **O que verificar:**
  1. Na `NeuralStoppingPolicy` (`1.490` parâmetros), verificar se o `stop_F1 = 0,9979` (GSM8K) e `0,9976` (MATH-500) em `val_calibration` reflete aprendizado real ou desbalanceamento/trivialidade dos rótulos de parada nos traços históricos.
  2. Confirmar se a correção `_EXPLICIT_ANSWER_CUE_RE` eliminou vazamento de números intermediários e se o diagnóstico de *domain shift* no piloto GPU (`n=10`, `Qwen/Qwen2.5-1.5B-Instruct`) está tecnicamente correto.

### Bloco 4 — Auditoria da Fase 4 (Trilhas Reais e Causalidade)
- **Arquivos:**
  - `src/models/real_trace_policy.py`
  - `scripts/05a_prepare_real_inputs.py`, `scripts/05_collect_real_traces.py`
  - `scripts/06_train_real_policy.py`, `scripts/06b_eval_phase4_online.py`
  - `docs/08_Protocolo_Fase4.md`, `docs/09_Relatorio_Fase4_Resultados.md`
  - `results/phase4/replay_summary.csv`, `online_gpu_summary.csv`, `audits.jsonl`
- **O que verificar:**
  1. Confirmar causalidade estrita em `make_window` (24 tokens, apenas prefixo e tokens novos, `extract_last_boxed(..., require_closed=True)`).
  2. Verificar pareamento de sementes e intervalos bootstrap em `replay_summary.csv` (`n=192`) e `online_gpu_summary.csv` (`n=96`).
  3. Validar a conclusão da Fase 4: em `Qwen2.5-1.5B-Instruct`, `\boxed{}` surge quase sempre apenas no fim da geração, explicando por que `gru` e `consensus2` empatam em acurácia (`55,21%` online / `57,81%` replay) com diferença de `< 1` token.

### Bloco 5 — Auditoria da Fase 5 (Controlador Inter-Lotes `2x2` e Critérios Pré-Registrados)
- **Arquivos:**
  - `scripts/08_prepare_phase5.py`, `scripts/08_collect_phase5.py`
  - `scripts/09_train_phase5.py`, `src/phase5_policy.py` (ou módulos equivalentes usados em `09_train_phase5.py`)
  - `scripts/10_benchmark_phase5_online.py`, `scripts/11_analyze_phase5_online.py`
  - `docs/10_Proposta_Fase5_Treinamento_Controlador_de_Orcamento.md`, `docs/11_Diario_Fase5.md`, `docs/12_Resultados_Fase5.md`
  - `results/phase5/{CLOSED.json, allocation.json, development_report.json, frozen_policy.json, frozen_policy.sha256, replay_summary.json, online_analysis.json, audits.jsonl}`
- **O que verificar:**
  1. Verificar o hash SHA-256 de `frozen_policy.json` (`0956e681...`) e por que `logistic` e `mlp` foram marcados como inelegíveis na calibração (`development_report.json`).
  2. Auditar as contas do replay (`n=200`/base): `one_valid` (`70,00%` GSM8K, `1` ganho / `4` perdas vs. `consensus2`, limite binomial unilateral 97,5% `5,04%`; `31,50%` MATH, `0` ganhos / `0` perdas, limite `1,83%`).
  3. Auditar a medição online (`n=48`/base): confirmar paridade de questões e sementes entre `consensus2`, `sc4_2x2` e `selected` (`one_valid`), e se as razões de latência (`0,86` [IC 95% `0,80–0,93`] no GSM8K; `0,93` [IC 95% `0,87–0,97`] no MATH) incluem o tempo completo ponta a ponta.
  4. Avaliar a gravidade da censura do teto de `384` tokens no MATH (`503/800` trilhas truncadas no holdout) e se isso compromete ou apenas delimita o escopo das conclusões.

### Bloco 6 — Auditoria do Novo Artigo IEEE (`fase_5/`) e Suíte de Testes
- **Arquivos:**
  - `fase_5/artigo_fase5_ieee/artigo_fase5_lc_sc.tex` e `.pdf`
  - `docs/06_Acompanhamento_Progressao_Projeto_2.tex` e `.pdf`
  - `fase_5/documentacao/13_Checklist_Revisao_Cientifica_Fase5.md`
  - `tests/*.py`
- **O que verificar:**
  1. Executar a suíte completa de testes (`pytest tests/ -v`) e apontar exatamente o status de cada arquivo (incluindo `test_deliverables_and_cross_doc_consistency.py`, que ainda pode estar ligado ao antigo `artigo_ieee/main.tex`).
  2. Conferir se `artigo_fase5_lc_sc.tex` tem **0 referências a aulas/slides** (`Aula`, `Slide`, `BORGES, 2026`, `Notas de Aula`, `Projeto Individual 1`) e cita corretamente os artigos revisados por pares e os 4 do ICLR 2026 (`WU`, `HUANG`, `HAO`, `FENG`).
  3. Conferir se **todos os números** no texto e tabelas de `artigo_fase5_lc_sc.tex` batem com os JSONs/CSVs reais e se **não há exageros ou omissões** sobre as diferenças metodológicas entre Fases 1–2 e Fases 4–5.
  4. Avaliar a qualidade científica da **Seção V (Discussão, Limitações e Conclusão)** sob a ótica de um revisor de conferência (ICLR / IEEE).

### Bloco 7 — Decisão Estratégica Final: Precisa Treinar Mais ou Só Ajustar Texto?
Responder explicitamente com evidência técnica:
1. **Há alguma falha crítica que invalide os resultados ou exija nova coleta/treinamento em GPU?**
   - Avaliar o custo-benefício científico de extensões opcionais já previstas em `docs/10_Proposta_Fase5_Treinamento_Controlador_de_Orcamento.md` (ex.: amostra com teto de `768` tokens no MATH, ou avaliação em um modelo estilo `<think>` como `DeepSeek-R1-Distill-Qwen-1.5B`) versus manter o escopo fechado com rigor e transparência no texto.
2. **Se o projeto experimental estiver completo**, listar exatamente o que precisa ser ajustado no texto/repositório antes do envio final da disciplina (ex.: migrar/atualizar testes de entrega para `fase_5/`, alinhar `relatorio_ia/` e `apresentacao/` se necessário, corrigir eventuais ressalvas de redação no artigo).

---

## 2. Formato Obrigatório do Parecer Final (`docs/15_Parecer_Revisao_Codex.md`)

Ao concluir a varredura, o CODEX deverá registrar o parecer completo em `docs/15_Parecer_Revisao_Codex.md` com as seguintes seções:

1. **Veredito Executivo:** `[PROJETO COMPLETO — APENAS AJUSTES DE TEXTO/ENTREGA]` ou `[REQUER NOVA ETAPA EXPERIMENTAL/CORREÇÃO DE CÓDIGO]` com justificativa objetiva.
2. **Tabela de Achados por Severidade:** (`CRÍTICO`, `MODERADO`, `MENOR`, `OK`) indicando arquivo, linha/função, evidência observada e impacto científico.
3. **Auditoria de Vazamento e Reprodutibilidade (Fases 1–5):** resultado de cada checagem do Bloco 1 ao Bloco 5 e resultado exato do `pytest`.
4. **Auditoria do Artigo (`artigo_fase5_lc_sc.tex`) vs. Dados Reais:** lista de eventuais divergências numéricas, exageros interpretativos ou melhorias de clareza científica.
5. **Plano de Ação Final Priorizado:** passos exatos (1, 2, 3...) para fechar o projeto com segurança máxima para submissão.
