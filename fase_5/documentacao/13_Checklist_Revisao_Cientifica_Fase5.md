# Checklist de Revisão Científica — Fase 5 e Novo Artigo IEEE

**Artefato principal:** `fase_5/artigo_fase5_ieee/artigo_fase5_lc_sc.tex` $\rightarrow$ `artigo_fase5_lc_sc.pdf` (**8 páginas**, `IEEEtran.cls`)  
**Artefatos complementares:** `fase_5/documentacao/12_Resultados_Fase5.pdf` (**2 páginas**), `docs/06_Acompanhamento_Progressao_Projeto_2.pdf` (**6 páginas**, copiado para `fase_5/documentacao/`).

---

## 1. Limpeza de Referências (Zero Citações de Sala de Aula)
- [x] **Verificação por `grep` / `Select-String`:** Nenhuma ocorrência de `Aula 10`, `Aula 11`, `Aula 12`, `Slide`, `BORGES, 2026`, `Notas de Aula` ou `Projeto Individual 1` em `fase_5/artigo_fase5_ieee/artigo_fase5_lc_sc.tex` e `docs/06_Acompanhamento_Progressao_Projeto_2.tex`.
- [x] **Substituição por literatura revisada por pares:**
  - *Chain-of-Thought*: `(WEI et al., 2022)`
  - *Standard Self-Consistency*: `Standard SC (WANG et al., 2023)`
  - *Adaptive-Consistency*: `(AGGARWAL et al., 2023)`
  - *Calibração / ECE*: `(GUO et al., 2017)`
  - *Benchmarks & Modelos*: `(COBBE et al., 2021)`, `(HENDRYCKS et al., 2021)`, `(LIGHTMAN et al., 2024)`, `(DEEPSEEK-AI, 2025)`, `(YANG et al., 2024)`
  - *4 Artigos Base ICLR 2026*: `(WU et al., 2026)`, `(HUANG et al., 2026)`, `(HAO et al., 2026)`, `(FENG et al., 2026)`.

## 2. Cobertura Completa da Evolução (Fases 1 $\rightarrow$ 2 $\rightarrow$ 3 $\rightarrow$ 4 $\rightarrow$ 5)
- [x] **Fases 1–2:** Coleta de `8.960` trilhas (`DeepSeek-R1-Distill-Qwen-1.5B`), `85,0% -> 97,0%` (GSM8K, `-80,9%` tokens, ECE `2,50%`, Brier `0,0017`) e `85,5% -> 94,5%` (MATH-500, `-77,5%` tokens, ECE `2,68%`, Brier `0,0028`), ablações (`NoLStop`, `NoNStop`, `lambda=0`) e comparação direta com `WU et al., 2026` e `HUANG et al., 2026`.
- [x] **Fase 3:** `NeuralStoppingPolicy` (`1.490` parâmetros, 5-Fold $\times$ 5-Seed CV: `stop_F1=0,9979/0,9976`, `ROC-AUC=0,9739/0,9821`) + GPU online (`70,0%` GSM8K, diagnóstico honesto de *domain shift*).
- [x] **Fase 4:** `416` trilhas reais em domínio (`Qwen2.5-1.5B-Instruct`), janelas causais de `24` tokens, replay pareado (`n=192`: `57,81%`, `-14,4%` tokens, ECE `20,90%`) e GPU online (`n=96`: `55,21%`, `0,878x`–`0,890x` latência, `4087,5 MB` VRAM).
- [x] **Fase 5:** `560` questões inéditas deduplicadas (`48` train / `32` cal / `200` holdout por base), política congelada `one_valid` (SHA-256 `0956e681119555e72e3ba79c46d1b5ecf5762be1343e2e3014bfd3c81f68cf42`), replay (`n=400`: `-15,21%` GSM8K / `-6,52%` MATH com `0` perdas e limite binomial `1,83%`), e GPU online contrabalanceada (`n=96`: `0,86x` `[0,80–0,93]` GSM8K `36/48`; `0,93x` `[0,87–0,97]` MATH `14/48`).

## 3. Aprimoramento da Discussão e Conclusão (Seção V)
- [x] **Subseção V-A:** Síntese dos dois regimes distintos de *Test-Time Scaling* (modelos verbosos `<think>` vs.\ SLMs instruídos concisos).
- [x] **Subseção V-B:** Explicação estatística de por que regras discretas (`one_valid`) superam controladores parametrizados (`MLP <= 1.362` params, `LogReg`) quando eventos de recuperação no 2º lote são esparsos (`4/44` GSM8K, `0/25` MATH).
- [x] **Subseção V-C:** Limitações e ameaças à validade (censura de `384` tokens em `503/800` traços do MATH, variância de *batching* `4x1`, escala de modelos `1,5B`).
- [x] **Subseção V-D:** Conclusões científicas consolidadas e trabalhos futuros acionáveis.

## 4. Verificação Numérica e Integridade de Arquivos
- [x] Todos os números conferidos contra `results/benchmark_results.json`, `results/phase3_deep_training/`, `results/phase4/`, e `fase_5/resultados_e_figuras/`.
- [x] `artigo_ieee/main.tex`, `apresentacao/slides_projeto2.tex` e `relatorio_ia/relatorio_ia.tex` mantidos intocados para rastreabilidade histórica.
- [x] `pytest` (`35/35 PASSED`) e `results/phase5/deps/` excluído do rastreamento Git.
