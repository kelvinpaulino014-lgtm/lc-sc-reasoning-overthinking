# Fase 5 · Resultados da execução

[Protocolo](10_Proposta_Fase5_Treinamento_Controlador_de_Orcamento.md) · [Diário](11_Diario_Fase5.md) · [Manifesto de perguntas](../results/phase5/split_manifest.json)

## Cobertura e integridade

| Base | Treino novo | Calibração nova | Avaliação por replay |
| --- | ---: | ---: | ---: |
| gsm8k | 48 | 32 | 200 |
| math | 48 | 32 | 200 |

O tamanho online foi fixado em 48 por base com base na vazão do desenvolvimento. [Alocação registrada](../results/phase5/allocation.json).

Foram registradas 21 inspeções, 0 com alertas no momento da inspeção. [Auditorias](../results/phase5/audits.jsonl).

| Horário de Brasília | Perguntas de desenvolvimento | Replay | Online completo | Alertas |
| --- | ---: | ---: | ---: | --- |
| 30/11 21:13:43 | 0 | 0 | 0 | 0 |
| 30/11 21:15:28 | 0 | 0 | 0 | 0 |
| 30/11 21:32:04 | 40 | 0 | 0 | 0 |
| 30/11 21:52:04 | 93 | 0 | 0 | 0 |
| 30/11 22:12:04 | 147 | 0 | 0 | 0 |
| 30/11 22:32:04 | 160 | 38 | 0 | 0 |
| 30/11 22:52:04 | 160 | 74 | 0 | 0 |
| 30/11 23:12:04 | 160 | 105 | 0 | 0 |
| 30/11 23:32:04 | 160 | 154 | 0 | 0 |
| 30/11 23:52:04 | 160 | 205 | 0 | 0 |
| 01/12 00:12:04 | 160 | 255 | 0 | 0 |
| 01/12 00:32:04 | 160 | 307 | 0 | 0 |
| 01/12 00:52:04 | 160 | 358 | 0 | 0 |
| 01/12 01:12:04 | 160 | 400 | 1 | 0 |
| 01/12 01:32:04 | 160 | 400 | 15 | 0 |
| 01/12 01:52:04 | 160 | 400 | 30 | 0 |
| 01/12 02:12:04 | 160 | 400 | 43 | 0 |
| 01/12 02:32:04 | 160 | 400 | 59 | 0 |
| 01/12 02:52:04 | 160 | 400 | 74 | 0 |
| 01/12 03:12:04 | 160 | 400 | 90 | 0 |
| 01/12 03:19:18 | 160 | 400 | 96 | 0 |

## Avaliação por replay

Política escolhida na calibração: `one_valid`. lowest calibration tokens among eligible policies

SHA-256 do arquivo congelado: `0956e681119555e72e3ba79c46d1b5ecf5762be1343e2e3014bfd3c81f68cf42`.

[Ajuste e seleção](../results/phase5/development_report.json) · [Política congelada](../results/phase5/frozen_policy.json)

| Base | Método | Acurácia (%) | Tokens médios | Acertos ganhos / perdidos vs. consenso |
| --- | --- | ---: | ---: | ---: |
| gsm8k | sc4_2x2 | 71,50 | 1162,6 | 0 / 0 |
| gsm8k | sc2 | 63,00 | 580,2 | 3 / 20 |
| gsm8k | consensus2 | 71,50 | 903,8 | 0 / 0 |
| gsm8k | one_valid | 70,00 | 766,3 | 1 / 4 |
| gsm8k | confidence | 71,50 | 903,8 | 0 / 0 |
| gsm8k | selected | 70,00 | 766,3 | 1 / 4 |
| gsm8k | oracle_preserve_sc4 | 73,00 | 712,1 | 3 / 0 |
| gsm8k | phase4_gru | 71,50 | 902,7 | 0 / 0 |
| gsm8k | phase4_first_box | 71,50 | 902,6 | 0 / 0 |
| math | sc4_2x2 | 31,50 | 1408,8 | 0 / 0 |
| math | sc2 | 29,50 | 701,5 | 1 / 5 |
| math | consensus2 | 31,50 | 1308,7 | 0 / 0 |
| math | one_valid | 31,50 | 1223,4 | 0 / 0 |
| math | confidence | 31,50 | 1308,7 | 0 / 0 |
| math | selected | 31,50 | 1223,4 | 0 / 0 |
| math | oracle_preserve_sc4 | 32,00 | 1172,9 | 1 / 0 |
| math | phase4_gru | 31,50 | 1308,5 | 0 / 0 |
| math | phase4_first_box | 31,50 | 1308,5 | 0 / 0 |
| overall | sc4_2x2 | 51,50 | 1285,7 | 0 / 0 |
| overall | sc2 | 46,25 | 640,9 | 4 / 25 |
| overall | consensus2 | 51,50 | 1106,2 | 0 / 0 |
| overall | one_valid | 50,75 | 994,8 | 1 / 4 |
| overall | confidence | 51,50 | 1106,2 | 0 / 0 |
| overall | selected | 50,75 | 994,8 | 1 / 4 |
| overall | oracle_preserve_sc4 | 52,50 | 942,5 | 4 / 0 |
| overall | phase4_gru | 51,50 | 1105,6 | 0 / 0 |
| overall | phase4_first_box | 51,50 | 1105,6 | 0 / 0 |

[Resultados por método e intervalos pareados](../results/phase5/replay_summary.json).

- gsm8k · 200 questões. Economia de tokens frente ao consenso 15,21% e frente à primeira candidata quando as respostas não discordam 0,00%. Contra o consenso, 1 acertos ganhos e 4 perdidos. Probabilidade máxima conservadora de perder acerto: 5,04% (limite unilateral de 97,5%).
- math · 200 questões. Economia de tokens frente ao consenso 6,52% e frente à primeira candidata quando as respostas não discordam 0,00%. Contra o consenso, 0 acertos ganhos e 0 perdidos. Probabilidade máxima conservadora de perder acerto: 1,83% (limite unilateral de 97,5%).

| Primeira dupla | Base | Questões | Acertos recuperados com mais duas | Acertos perdidos |
| --- | --- | ---: | ---: | ---: |
| agree | gsm8k | 96 | 0 | 0 |
| disagree | gsm8k | 34 | 10 | 2 |
| none | gsm8k | 26 | 6 | 0 |
| one | gsm8k | 44 | 4 | 1 |
| agree | math | 35 | 0 | 0 |
| disagree | math | 17 | 1 | 1 |
| none | math | 123 | 4 | 0 |
| one | math | 25 | 0 | 0 |

[Figura de acurácia e custo](../results/phase5/figures/acuracia_custo_replay.pdf) · [Figura de ganhos e perdas](../results/phase5/figures/ganhos_perdas_segundo_lote.pdf).

## Medição online

Latência ponta a ponta, incluindo extração, decisão e voto. Cada linha usa as mesmas questões daquela base. A coleta valida a identidade das continuações compartilháveis dos braços 2×2.

| Base | Método | Acertos | Tokens médios | Latência média (s) | p50 (s) | p95 (s) | Pico alocado (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gsm8k | consensus2 | 35/48 | 888,2 | 17,61 | 14,01 | 28,52 | 3004,8 |
| gsm8k | sc4_2x2 | 35/48 | 1208,2 | 23,81 | 24,45 | 29,00 | 3004,8 |
| gsm8k | sc4_4x1 | 38/48 | 1194,5 | 12,88 | 13,24 | 15,31 | 3088,5 |
| gsm8k | selected | 36/48 | 761,4 | 15,21 | 12,53 | 28,30 | 3004,8 |
| math | consensus2 | 14/48 | 1356,2 | 25,98 | 27,34 | 30,69 | 3039,0 |
| math | sc4_2x2 | 14/48 | 1419,6 | 27,12 | 27,89 | 30,20 | 3039,0 |
| math | sc4_4x1 | 11/48 | 1375,2 | 14,04 | 14,32 | 16,05 | 3123,0 |
| math | selected | 14/48 | 1259,4 | 24,04 | 27,27 | 31,91 | 3039,0 |

Métodos e alias da política congelada estão no [manifesto online](../results/phase5/online_manifest.json). Braços medidos: sc4_2x2, sc4_4x1, consensus2, selected.

- gsm8k · `sc4_2x2` frente ao consenso. Razão de latências 1,35 (IC 95% 1,23–1,50). 0 acertos ganhos e 0 perdidos.
- gsm8k · `sc4_4x1` frente ao consenso. Razão de latências 0,73 (IC 95% 0,66–0,82). 5 acertos ganhos e 2 perdidos.
- gsm8k · `selected` frente ao consenso. Razão de latências 0,86 (IC 95% 0,80–0,93). 1 acertos ganhos e 0 perdidos.
- math · `sc4_2x2` frente ao consenso. Razão de latências 1,04 (IC 95% 1,00–1,10). 0 acertos ganhos e 0 perdidos.
- math · `sc4_4x1` frente ao consenso. Razão de latências 0,54 (IC 95% 0,52–0,57). 1 acertos ganhos e 4 perdidos.
- math · `selected` frente ao consenso. Razão de latências 0,93 (IC 95% 0,87–0,97). 0 acertos ganhos e 0 perdidos.

[Registros pareados](../results/phase5/observations.jsonl) · [Intervalos e métricas](../results/phase5/online_analysis.json) · [Figura de latência e acurácia](../results/phase5/figures/latencia_acuracia_online.pdf)

## Horários de execução

- 30/11 21:17:25 · waiting_for_development
- 30/11 21:18:35 · waiting_for_development
- 30/11 21:20:40 · waiting_for_development
- 30/11 21:21:37 · waiting_for_development
- 30/11 22:17:12 · allocation
- 30/11 22:17:12 · training
- 30/11 22:17:12 · holdout_generation
- 30/11 22:17:18 · training · código de saída 0
- 01/12 01:08:33 · holdout_generation · código de saída 0
- 01/12 01:08:34 · online
- 01/12 03:18:43 · online · código de saída 0
- 01/12 03:18:43 · replay
- 01/12 03:19:11 · replay · código de saída 0
- 01/12 03:19:11 · online_analysis
- 01/12 03:19:18 · online_analysis · código de saída 0
- 01/12 03:19:18 · stages_finished
- 01/12 03:19:18 · report
