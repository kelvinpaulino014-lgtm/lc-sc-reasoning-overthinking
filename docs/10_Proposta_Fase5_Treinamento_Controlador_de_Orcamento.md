# Fase 5 · Controlador de orçamento para self-consistency

**Proposta para aprovação · 30 de novembro de 2026 · Base Git `01307ec`**

## 1. Decisão a aprender

Treinar um controlador leve que, após receber as duas primeiras respostas, estima se gerar mais duas pode corrigir a resposta atual. Ele usa apenas as duas gerações e os sinais observados até aquele momento. Se o risco estimado for baixo, devolve a resposta atual. Caso contrário, chama o segundo lote. A política pode interromper casos de resposta única ou de desacordo quando houver suporte nos dados e pode continuar apesar do consenso quando houver sinais de erro compartilhado.

**Hipótese primária.** A decisão aprendida economiza computação frente ao consenso simples, mantendo uma margem de perda de acurácia de até 2 pontos percentuais por base. **Hipótese de implantação.** Essa economia reduz a latência ponta a ponta depois de incluir o custo do controlador. SC com quatro amostras em lote único será medido como referência de latência. O teste pode apoiar apenas parte dessas hipóteses.

Na Fase 4, tanto o consenso simples quanto a GRU obtiveram 53 acertos em 96 questões online. A GRU poupou 0,8 token por questão frente ao consenso e levou em média 20,11 s, contra 19,84 s do consenso. O lote único com quatro amostras levou 12,37 s. Nos rastros de coleta anteriores, atingiram o teto de geração 155/832 trilhas do GSM8K e 593/832 trilhas do MATH-500. Isso orienta dois testes diferentes: medir o valor de ligar um segundo lote e auditar o efeito do teto de geração. [Resumo online da Fase 4](../results/phase4/online_gpu_summary.csv) · [Manifesto da coleta](../results/phase4/collection_manifest.json)

## 2. Modelo e rótulos

**Gerador fixo.** Qwen2.5-1.5B-Instruct FP16, snapshot `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, já em cache. Fixar o prompt da Fase 4, teto de 384 tokens, temperatura 0,7, top-p 0,95, top-k 20 e penalidade de repetição 1,1. Reproduzir a configuração congelada em todas as comparações primárias. No conjunto adicional MATH, o teto pode restringir o resultado, por isso haverá diagnóstico específico e o resultado reportará explicitamente esse orçamento.

**Controlador proposto.** MLP compartilhado entre bases com até 24 atributos, camadas ocultas de 32 e 16 unidades e duas saídas, até 1.362 parâmetros nas camadas densas. Treinamento em CPU com regressão logística regularizada como controle e opção de implantação. A GRU da Fase 4 entra como referência dentro da trilha. Manter o modelo gerador congelado permite investir a janela em amostras reais e avaliação independente.

Para cada questão de desenvolvimento, executar os dois lotes completos de duas amostras e obter as respostas `a₂` e `a₄` com a mesma regra de extração, normalização e voto. Só após gravar as gerações, comparar ambas com o gabarito.

| Alvo supervisionado | Definição por questão | Como orienta a decisão |
| --- | --- | --- |
| Benefício de continuar | `a₂` errada ou ausente e `a₄` correta | Estima o risco de perder um acerto ao parar |
| Dano de continuar | `a₂` correta e `a₄` errada ou ausente | Permite identificar casos em que mais votos podem piorar o resultado |

O modelo recebe quantidade de respostas válidas, acordo e margem de voto, sinais de confiança no trecho da resposta, logprob e entropia em janelas finais, dispersão desses sinais entre as duas trilhas, comprimento, EOS e indicação de teto. Fixar o esquema de atributos antes do teste final. Gabarito, segunda dupla, dificuldade extraída da solução e identidade da questão ficam fora dos atributos. Se ambas as respostas estiverem ausentes, executar o segundo lote. Usar a diferença dos dois escores como hipótese secundária de ablação. A regra primária minimiza risco de perder acertos e aceita encerrar cedo apenas se houver ao menos uma candidata válida.

No caso de empate, usar a primeira candidata válida pela ordem de geração em todos os braços. Auditar respostas textuais, simbólicas e equivalentes no desenvolvimento. Fixar o comparador matemático e a unidade de normalização antes da avaliação. Toda abstenção conta como erro. [Math-Verify, referência para a auditoria do avaliador](https://github.com/huggingface/Math-Verify)

### 2.1 Diagnóstico feito para esta proposta

Reapliquei o extrator e o voto da Fase 4 às **224 questões históricas de desenvolvimento**, sem treinar. Comparei a votação das duas primeiras trilhas armazenadas com a das quatro. São trilhas da coleta em lote único, portanto os números são diagnósticos e serão reestimados com a nova coleta 2×2.

| Estado após duas amostras | GSM8K · questões / acertos ganhos com mais duas | MATH-500 · questões / acertos ganhos com mais duas |
| --- | ---: | ---: |
| Duas válidas concordantes | 67 / 0 | 15 / 0 |
| Duas válidas discordantes | 15 / 3 | 4 / 0 |
| Uma válida | 20 / 0 | 20 / 0 |
| Nenhuma válida | 10 / 5 | 73 / 2 |

Observei **10 casos em que a segunda dupla recuperou um acerto e zero casos em que o desfez**. Sete recuperações ocorreram sem candidata válida na primeira dupla. Entre as 40 questões com apenas uma candidata válida, não houve mudança de correção. Isso estabelece um controle forte para a nova rodada: **continuar em caso de desacordo ou ausência de resposta e retornar a candidata quando houver uma só ou duas iguais**. O MLP precisa mostrar valor frente a essa regra também. Com rótulos raros, a segunda cabeça só poderá influenciar a decisão se a coleta nova registrar eventos suficientes para avaliá-la. A execução do diagnóstico emitiu aviso de dependência ANTLR ausente no parser LaTeX opcional do avaliador histórico. Os números devem ser rechecados com o comparador congelado.

## 3. Dados e treinamento

1. **Treino histórico.** Reaproveitar até 160 questões de treino e 64 de calibração da Fase 4 como dados de desenvolvimento auxiliares. Elas foram geradas em lote de quatro. Marcar essa diferença de geração, reservar a seleção de limiar para a nova calibração em dois lotes de duas e comparar ajuste com e sem o acervo histórico. Não promover retroativamente as 192 questões de avaliação da Fase 4 a um novo conjunto de teste.
2. **Desenvolvimento novo.** Planejar 160 questões, sendo 48 de treino e 32 de calibração por base. Usar treino oficial do GSM8K e treino do MATH completo. Congelar IDs por origem, estratificar por assunto e nível quando disponíveis e remover duplicatas de enunciado contra todas as partições. A calibração nova é pequena e serve para selecionar o ponto de operação, sem certificação estatística.
3. **Avaliação nova.** Planejar 200 questões do teste oficial do GSM8K e 200 do teste oficial do MATH completo. A inspeção do cache encontrou **943 questões inéditas disponíveis no teste do GSM8K** e apenas **12 no MATH-500** após exclusão de enunciados das fases anteriores. Para o segundo estrato, excluir todo o MATH-500 e o histórico. Nomear os resultados como `MATH test (excl. MATH-500)`. Fixar revisão, divisão oficial e lista de IDs antes de coletar. Validar a disponibilidade, os campos e a deduplicação da revisão do MATH completo durante a preparação. Esses controles tratam reaproveitamento local. Contaminação do pré-treino permanece uma limitação. [GSM8K](https://huggingface.co/datasets/openai/gsm8k) · [MATH completo](https://huggingface.co/datasets/EleutherAI/hendrycks_math) · [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/math-500)
4. **Ajuste.** Usar validação cruzada sobre o treino, agrupada por questão e estratificada por base quando possível. Testar uma grade curta de regularização, comparar regressão e MLP com os mesmos atributos e usar cinco sementes predefinidas para estimar variabilidade do MLP. Selecionar pela média dos folds, sem escolher a melhor semente observada. Treinar o modelo final com semente estabelecida antes do ajuste e repetir as demais como análise de estabilidade. Reportar quantidade de positivos e negativos, Brier, precisão-revocação e desempenho por base para cada saída. Considerar prevalência como controle. Se uma saída tiver poucos eventos ou não melhorar a decisão em calibração, reduzir a complexidade ou descartar seu uso na implantação.
5. **Seleção.** Em nova calibração, escolher dentro de uma grade registrada o ponto com menor custo estimado de gerar lotes, sob a restrição de nenhum acerto perdido frente ao consenso simples por base e acurácia observada pelo menos igual à do SC completo. Uma perda em 32 questões já equivale a 3,125 p.p. Esse filtro serve para seleção. A avaliação independente fornece a estimativa de risco. Reportar pontos da curva inteira e as discordâncias. A regra que aceita uma candidata também pode concorrer nessa seleção. Congelar família, atributos, coeficientes, limiar, prompt, snapshot, IDs e comparadores com hashes antes de abrir os desfechos da avaliação. Se o controlador não for selecionado, o quarto braço online é a regra simples escolhida na calibração. Se essa regra coincidir com um dos três braços já definidos, medir só os braços distintos.

## 4. Comparações que identificam o efeito do treinamento

| Política | Replay | Medição real na GPU |
| --- | --- | --- |
| SC4 em dois lotes de duas | Referência de quatro continuações | Sim |
| SC4 em um lote de quatro | Custo de tokens e acurácia no braço online, com geração própria | Sim |
| Consenso após duas respostas válidas iguais | Comparador primário | Sim |
| Retorno após duas amostras e regra que aceita uma candidata válida ou duas iguais | Mede o valor da segunda dupla e o ganho sobre o melhor controle baseado em contagem simples | Rodar o controle adicional em amostra online se forem atendidas as metas de cobertura dos quatro braços principais |
| Limiar simples de confiança ou margem | Controle adicional para avaliar o valor do treinamento | Replay |
| Regressão logística e MLP | Comparar complexidade e estabilidade | Somente a família selecionada |
| GRU da Fase 4 e primeira resposta completa | Controle da parada dentro da trilha | Opcional, depois dos quatro braços principais |
| Oráculo retrospectivo | Mede quanta economia seria possível se soubéssemos quais segundos lotes mudariam a correção | Sem medição online |

As estratégias que agem entre lotes recebem as mesmas primeiras duas continuações, com sementes pareadas por questão e lote. Para replay, todos os casos têm a segunda dupla registrada e disponível apenas quando a política pede. Para o benchmark, executar de fato cada política, com preparação, geração, decisão e voto no cronômetro. Auditar a identidade das gerações compartilháveis. O braço lote único tem trajetória estocástica própria, comparável por questão, com diferenças de realização registradas. Aquecer a GPU, contrabalançar a ordem e medir p50/p95, média, tokens úteis, amostras, tempo do controlador, prefill/decode quando disponível e pico de VRAM por braço. Guardar pausas térmicas e retomar pelo registro já concluído.

**Ablações de prioridade alta.** Usar a regressão com os mesmos atributos para medir o efeito da arquitetura. Remover família de atributos de cada vez em desenvolvimento: evidência de voto, entropia/logprob ou comprimento e término. Comparar dados históricos com o treino exclusivamente em 2×2. Medir ganho por condição de primeira dupla (concorda, discorda, uma válida, nenhuma válida) e por taxa de censura. Congelar as versões usadas no teste ou marcar as comparações pós-hoc.

**Extensões condicionadas ao orçamento.** Se o teto de 384 dominar as falhas no MATH, testar 768 tokens em uma pequena amostra de desenvolvimento, com o mesmo orçamento para todos os braços e logs de VRAM. É uma análise de sensibilidade separada. Se surgir oportunidade real de ganho dentro da trilha, avaliar um filtro inspirado no DeepConf em desenvolvimento. Outro caminho é medir extração de resposta provisória antes da primeira caixa, contabilizando as chamadas extras e a sobrecarga. Um segundo gerador como DeepSeek-R1-Distill-Qwen-1.5B é útil para transferência, mas exige download, novo piloto de memória, coleta real, calibração e teste próprios. Priorizar esse segundo gerador em rodada posterior ou após completar o núcleo. [DeepConf](https://arxiv.org/abs/2508.15260) · [DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B)

## 5. Critérios para decidir ao final

- **Requisito de validade.** As quatro continuações do replay são geradas realmente. Testar a ausência de acesso ao ouro, a igualdade dos prefixos compartilhados, o custo até o último token processado, a extração e a retomada sem duplicação. Reportar por base acertos ganhos, acertos perdidos, respostas ausentes e perguntas completas para cada braço.
- **Acurácia.** Frente ao consenso simples, testar margem de não inferioridade de 2 p.p. em cada base. Reportar a diferença de acurácia com intervalo pareado e um limite superior unilateral binomial exato para a fração de perguntas corretas no comparador e erradas com o controlador. Esse limite conservador não depende de compensar perdas com ganhos. Se houver zero perdas em 200 casos, o limite é cerca de 1,83% com nível unilateral de 97,5% por base, usando Bonferroni para as duas bases. Com poucos eventos, o desenho tem potência limitada. O bootstrap sozinho pode produzir um intervalo enganoso quando não há discordâncias.
- **Custo.** Em cada base, estimar por bootstrap pareado, reamostrando perguntas, a economia de tokens no replay. Considerar **5% de redução relativa frente ao consenso** como referência de relevância prática, além de relatar o intervalo. Na GPU, usar o mesmo procedimento sobre latência ponta a ponta. Um ganho estimado de pelo menos 5% e limite superior do IC da razão de latências abaixo de 1 sustentam melhora de velocidade para o comparador medido. Publicar a comparação com lote único separadamente. O subconjunto online de 48 por base mede velocidade, utilidade e possíveis regressões, com precisão insuficiente para confirmar sozinho a margem de 2 p.p.
- **Decisão.** Tratar uma redução de tokens no replay como evidência de economia de geração. A conclusão sobre implantação exige a medição online. Restringir cada afirmação à base e ao comparador para os quais os critérios foram cumpridos. Se a política empatar com a regra simples, reportar o limite de ganho do oráculo, a distribuição de risco e o custo por arranjo de lote. Esse desenho gera uma conclusão testável inclusive se o MLP perder da regressão, ou se o lote único continuar mais rápido.

## 6. Hardware, sequência e orçamento da noite

Máquina verificada em 30/11/2026 com RTX 3050 Laptop de 6.144 MiB e 5.660 MiB livres no momento da inspeção, 16 processadores lógicos e aproximadamente 24 GB de RAM física. Ambiente local: Python 3.10.11, PyTorch 2.5.1+cu121, CUDA disponível e Transformers 4.48.3. A Fase 4 reportou pico de cerca de 4.088 MiB no benchmark. Revalidar o consumo no início e preservar o mesmo motor para as comparações primárias.

| Etapa após a aprovação | Plano | Tempo indicativo |
| --- | --- | ---: |
| Preparar e validar | Fixar revisões/IDs, implementar coleta e política, testes de causalidade, piloto e estimativa de vazão. Separar tempo de engenharia do cronômetro do benchmark | Variável, mais 15–30 min de piloto |
| Ampliar desenvolvimento | Coletar 160 questões com quatro continuações reais, mantendo 2×2 | 1 h–1 h 20 |
| Ajustar e congelar | Regressão, MLP, ablações curtas, análise de eventos e limiar | 15–40 min, parte em CPU paralela à geração cega |
| Replay de avaliação | Até 400 questões inéditas, com previsão pré-registrada e saída por questão | 2 h 30–3 h 10 |
| Benchmark de GPU | 96 questões, 48 por base, quatro braços fixados, ordem alternada | 1 h 45–2 h 15 |
| Auditoria e análise | Checar pares, gráficos, intervalos e registro final | 20–35 min |

A referência antiga de **22,6 s** por pergunta para SC 2×2 equivale a 1 h para 160 e 2 h 31 para 400 só de inferência. O benchmark de quatro braços por 96 questões, projetado a partir das médias reais de 22,60, 12,37, 19,84 e 20,11 s, soma cerca de 2 horas de GPU. As estimativas excluem tempos imprevisíveis de implementação e downloads. **Planejar uma janela operacional de 6–8 horas após o preparo e a aprovação.** Se a vazão do piloto exigir redução, remover extensões primeiro. Manter a lista inteira de replay como objetivo e fixar antecipadamente prefixos balanceados e alternados de 24, 36 e 48 por base para a medição online. Escolher a cobertura por tempo medido no piloto, sem consultar desfechos. Ao atingir o limite, completar o registro em andamento, salvar estado e reportar a cobertura real. Sem 200 por base, recalcular a precisão e limitar as alegações.

## 7. Referências que definem os controles

- **Wu et al., ICLR 2026.** Comprimento ótimo e filtragem pós-geração motivam medir a censura e separar custo já gasto de custo evitado. Uma curva em U invertido será hipótese exploratória em dados reais. [When More is Less](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ce916251b4fe04f54f99c8d304d68877-Abstract-Conference.html)
- **Huang et al., ICLR 2026.** O CaTS original aprende confiança no gerador para escalonar amostras. A regressão de baixo custo será descrita como comparador inspirado em confiança calibrada quando usada com esse fim. [CaTS](https://openreview.net/pdf/c8703a359933d4172e98d02209e8d77b978a10f0.pdf)
- **Hao et al., ICLR 2026.** O navegador leve motiva um controlador pequeno e ações adaptativas. Os rótulos pareados da nova fase permitem supervisão direta e um teste do ganho incremental. [RL of Thoughts](https://arxiv.org/abs/2505.14140)
- **Feng et al., ICLR 2026.** In-Place TTT adapta pesos em inferência. Nesta proposta, serve para delimitar a pergunta de intervenção com pesos fixos e não entra como comparador executável nesta janela. [In-Place Test-Time Training](https://arxiv.org/abs/2604.06169)
- **Controles recentes e próximos.** Adaptive-Consistency adapta o número de amostras. MARS aprende probabilidades de mudança de voto sob parada paralela. Dong et al. comparam política aprendida, orçamento fixo e risco sob custos de execução. O diferencial candidato da Fase 5 é o teste do **valor do segundo lote** com sinais observáveis e latência medida em uma GPU de 6 GB. Comparar à regra simples e ao lote único é indispensável para defender esse recorte. [Adaptive-Consistency](https://aclanthology.org/2023.emnlp-main.761/) · [MARS](https://arxiv.org/abs/2606.12935) · [When Does Learning to Stop Help?](https://arxiv.org/abs/2606.30852)

## 8. Diário e resultados a registrar após a aprovação

Criar uma pasta de execução com commit base, arquivos alterados, comando e duração por etapa, revisões e licenças dos dados, métricas, falhas, decisões e hashes. Registrar checkpoints, previsões por questão, traces de geração, dependências, logs de CUDA e resultados por semente. Preservar os artefatos da Fase 4. Auditar a cada 20 minutos a integridade das partições, acesso ao gabarito, campos esperados, erros, cobertura, VRAM e projeção de tempo. Se um cálculo for corrigido depois do acesso ao teste, registrar o desvio e sua consequência para a interpretação.

Gráficos previstos: curva de acurácia e custo com incerteza, curva entre cobertura e risco, histograma de ganhos e perdas do segundo lote, latência por arranjo de lote e curva de aprendizado por quantidade de questões de treino. Reconstruir figuras a partir dos registros por questão. Este documento registra a proposta e a inspeção de artefatos existentes. A nova coleta e o ajuste serão executados após aprovação.
