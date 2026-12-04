# Respostas aos comentários da banca: artigo IEEE Access (versão PT)

- **Comentários:** Prof. Guilherme Werneck de Oliveira, no arquivo `Artigo IEEE Access - PT-2- correções -solicitadas.pdf` (38 marcações).
- **Versão corrigida:** `docs/artigo/Artigo IEEE Access - PT.docx` e `.pdf`.
- **Números de páginas, seções, tabelas e figuras:** as páginas indicadas são as do PDF comentado. As seções, tabelas e figuras citadas na resposta seguem a numeração da versão corrigida.

## Comentários gerais

| Comentário | O que foi feito |
|---|---|
| Usar a terceira pessoa e revisar o restante do texto | O texto inteiro foi reescrito na terceira pessoa, impessoal: "foi construída", "foram ajustados", "este trabalho avalia". Também foram retiradas as formas informais restantes: "dá para", "rende pouco", "valiam", "sem gastar muito tempo", "cabe na GPU". |
| Não usar "rodar"; ajustar as demais ocorrências | Todas as ocorrências viraram "ser executado" ou "executar", e nenhuma ficou no texto. |
| Aumentar o formalismo (resumo e "dá para treinar") | O resumo, a introdução e as frases apontadas foram reescritos em registro formal. |

## Comentários específicos

| # | Pág. | Trecho | Comentário | O que foi feito |
|---|---|---|---|---|
| 1 | 1 | Abertura do resumo | Aumentar o formalismo | A frase foi reescrita: "A superlotação dos serviços de urgência e emergência no Brasil e a dificuldade de muitos pacientes em identificar o especialista adequado contribuem para encaminhamentos incorretos…". O abstract em inglês foi ajustado da mesma forma. |
| 2–3 | 1 | "montamos", "rodam" | Terceira pessoa; "são executados" | Feito. Ver os comentários gerais. |
| 4 | 2 | "Os modelos mais fortes" | O que são? | Agora o texto diz que são modelos proprietários ou abertos com dezenas a centenas de bilhões de parâmetros. Para quantificar: um modelo de 70 bilhões ocupa cerca de 140 GB em 16 bits, mais que uma GPU de datacenter de 80 GB, e por isso eles são usados como serviço em nuvem. |
| 5 | 2 | "rodar" | Usar "serem executados" | Feito no texto todo. |
| 6 | 2 | "um corpus grande" | Quantificar | Trocado por "um corpus com 384.095 perguntas reais de pacientes respondidas por médicos". |
| 7 | 2 | "dá para treinar" | Formalismo | Trocado por "esses modelos podem ser treinados". |
| 8 | 2 | "placa de vídeo de consumo" | Existem placas que não são de consumo? | O termo foi definido: GPU de uso doméstico, vendida para jogos e estações pessoais, com 8 a 24 GB, em contraste com as GPUs de datacenter (NVIDIA A100 e H100, com 40 a 80 GB). |
| 9 / 36 | 2 / 6 | "A pergunta deste trabalho é se…" e "hipótese" na Discussão | Não é uma pergunta; seria a hipótese? Qual hipótese? | A introdução agora traz a questão de pesquisa, em forma de pergunta, e a hipótese, explícita. A Discussão diz que os resultados "confirmam a hipótese apresentada na Seção I" e a retoma. |
| 10 | 2 | "infraestrutura grande" | Quantificar ou dar complementos reais | Trocado por "sem a necessidade de infraestrutura dedicada, como servidores com GPUs de datacenter ou serviços de nuvem". |
| 11 | 2 | Contribuições (só destaque) | n/a | O parágrafo foi reescrito. Agora inclui a comparação com os modelos sem ajuste. |
| 12 | 2 | "pesa no resultado" | "Influencia" | Trocado por "influencia o resultado". |
| 13 | 2 | Trabalhos relacionados | Qual o diferencial? Fazer uma tabela comparativa | Foram acrescentados a subseção II-D, "Síntese e diferencial deste trabalho", e a **Tabela I**. A tabela compara idioma, tarefa, modelo e ajuste e execução local com os 6 trabalhos mais próximos. A seção agora também discute o benchmark do próprio MedPT: o Qwen3 1.7B chega a F1 macro de 0,96 com 10 classes. A discussão explica por que esses números não são diretamente comparáveis: a construção dos rótulos é diferente. |
| 14 | 2 | "Mais perto da nossa tarefa" | "Mais próximo deste trabalho" | Feito. |
| 15 | 2 | Antes de Materiais e Métodos | Seção explicando os modelos: funcionamento, vantagens, desvantagens e limitações | Foi criada a **Seção III, "Modelos de linguagem compactos"**, com quatro subseções: (A) arquitetura transformer e funcionamento; (B) as famílias Qwen3.5 (híbrida, com Gated DeltaNet) e Gemma 3 (atenção local e global); (C) quantização e LoRA; (D) vantagens, desvantagens e limitações. |
| 16 | 3 | "Usamos" | (só destaque) | Terceira pessoa. |
| 17 | 3 | "usamos o texto inteiro como rótulo, sem separá-lo" | O que é isso? | O trecho foi reescrito com exemplos. O campo de especialidade às vezes combina duas áreas ("Psicólogo, Psicanalista"), e cada valor distinto foi tratado como uma classe própria. O texto também justifica a escolha: separar exigiria escolher uma especialidade ou fazer classificação com vários rótulos. |
| 18 | 3 | "sem gastar muito tempo" | (só destaque) | Trocado por "com menor custo computacional". |
| 19 | 3 | Formulação da tarefa | E se a pessoa digitar uma especialidade, como "Preciso de um cardiologista!"? | **Foi feito um teste novo** (`scripts/11_sonda_especialidade_citada.py`): os 4 modelos finais receberam 12 frases que citam uma especialidade de fora das nove, de dentro delas, ou em conflito com o sintoma. Os resultados estão na nova subseção V-F, e a limitação foi registrada na Seção VI-A.<br><br>**Resultados:**<ul><li>Especialidade citada que está entre as nove, sem sintoma: 18 de 20 respostas corretas. Os dois erros foram dos Gemma, que responderam Psicólogo para "psiquiatra".</li><li>Especialidade fora das nove ("Preciso de um cardiologista!", "neurologista", "pediatra"): as 12 respostas foram Psicólogo ou Psiquiatra. O sistema não reconhece pedidos fora do seu escopo.</li><li>Especialidade citada em conflito com o sintoma: 13 de 16 respostas seguiram o sintoma.</li></ul>Os dados estão em `results/sonda_especialidade_citada.json`. |
| 20 | 3 | Qwen sem raciocínio: "entrava em laço infinito" | Qual o motivo? | A explicação agora está no texto, com fonte. O modo com raciocínio gera uma cadeia de tokens antes da resposta, desnecessária para responder só o nome da especialidade. Além disso, o próprio model card do Qwen3.5-0.8B registra que esse modelo entra em laços de raciocínio com mais frequência que os outros da família [10]. |
| 21 | 3 | "escolhemos" | (só destaque) | Terceira pessoa. |
| 22 | 3 | "já vêm ajustados para seguir instruções" | Quais? | O texto agora explica que, nos Qwen3.5, foram usados os checkpoints pós-treinados (instruct) e, nos Gemma 3, as versões base (-pt), sem pós-treinamento. Também diz por que a combinação foi escolhida e remete à nova Seção III-A, que explica o que é pós-treinamento. |
| 23 | 3 | NF4 e LoRA em q, k, v, o, gate, up, down | Por quê? | A justificativa foi acrescentada com a referência da QLoRA [13]. A NF4 é o formato proposto para pesos de distribuição aproximadamente normal e reduz a memória dos pesos a ¼, o que permite treinar o 4B em 12 GB e o 1B em 8 GB. Aplicar a LoRA a todas as camadas lineares foi necessário, nos experimentos da QLoRA, para igualar o ajuste fino completo. |
| 24 | 3 | "cabe na GPU" | (só destaque) | Trocado por "o uso de memória respeitasse o limite de cada GPU". |
| 25 | 3 | Avaliação | Um fluxograma ajudaria o leitor | Foi acrescentada a **Fig. 1**, um fluxograma do método, com um parágrafo de abertura na Seção IV que descreve as três etapas experimentais. |
| 26 | 4 | "dá" | (só destaque) | Removido. |
| 27 | 4 | Acurácia em %, F1 macro não | Por quê? | A justificativa foi acrescentada na Seção IV-E. A acurácia é uma proporção de queixas, por isso vem em porcentagem. O F1 macro é uma média de médias harmônicas, não uma proporção, por isso vem na escala de 0 a 1. É a mesma convenção do MedPT [8]. |
| 28 | 4 | Perda de validação "0,601 → 0,513" | Colocar em pontos percentuais | A perda é uma entropia cruzada, não uma porcentagem, e o texto agora diz isso. A variação foi acrescentada como queda relativa: **redução de 14,6%**. |
| 29 | 4 | Desempenho por especialidade (Fig. 2) | Por que não avaliar o piloto aqui? | **Feito.** A Fig. 2 agora mostra o F1 por especialidade do piloto e do conjunto completo lado a lado, e o texto analisa a diferença. No piloto, as queixas de Psicólogo iam para "Psicólogo, Psicanalista". No completo, aconteceu o inverso. |
| 30–31 | 5 | "quais arquiteturas valiam", "rende pouco" | (só destaque) | Trocados por "quais arquiteturas seriam treinadas" e "trouxe ganho marginal". |
| 32 | 5 | Juiz com nota 0,344 | Por quê? | O texto agora explica a causa. A primeira versão da rubrica mandava penalizar "se o caso for urgente", sem definir urgência. Como as especialidades são todas ambulatoriais, o juiz (LLaMA 3.1 8B) penalizava muitas queixas comuns. O texto também corrige que essa rodada foi um teste preliminar com **10 queixas**. |
| 33 | 5 | Modelos finais | Foram ajustados? Por que não há comparação zero-shot? | Sim, os modelos da tabela são os ajustados, e agora o texto diz isso. **Experimento novo** (`scripts/10_zeroshot_completo.py`). Os 4 modelos sem ajuste foram avaliados em zero-shot numa amostra estratificada de 2.000 queixas do teste completo. Resultado: sem ajuste, a acurácia foi de 18,0% no Qwen3.5-0.8B, 40,4% no Qwen3.5-2B, 0,0% no Gemma 3 1B e 1,4% no Gemma 3 4B, contra 88,3% a 90,8% dos mesmos modelos ajustados nas mesmas 2.000 queixas (os ajustados fazem 89,1% a 91,4% no teste inteiro). Os dados estão em `results/<modelo>/medpt-top10-merged/zeroshot_completo_amostra2000/`. A coluna "Sem ajuste" foi acrescentada à Tabela VII, junto com um parágrafo novo na Seção V-E. |
| 34 | 6 | "o juiz varia tanto quanto os modelos" | Qual seria a alternativa? | Três alternativas foram acrescentadas: média de várias execuções, painel com juízes de famílias diferentes e validação com profissionais de saúde. Agora o texto também diz que a ordenação dos modelos se apoia nas métricas automáticas. |
| 35 | 6 | "A queixa não sai do computador do usuário" | Como assim? | O texto agora explica. A página e o modelo são baixados uma vez e ficam no cache. A inferência acontece no processador ou na GPU do usuário, então o texto da queixa não trafega pela rede nem passa por um servidor. |
| 37 | 6 | "Este estudo tem limitações." | Todos têm; remover | Removida. |
| 38 | 6 | Linha de base só no piloto (só destaque) | n/a | Atualizado: a linha de base no conjunto completo agora existe, medida na amostra de 2.000 queixas. |

## Outras correções feitas na revisão

- **Parâmetros treináveis do Qwen3.5-0.8B:** passou a ser 0,84% do modelo. O texto antigo dizia 1,1%, o que estava errado.
- **Escrita do artigo:** a versão corrigida é gerada por `aplicar_correcoes.py` a partir do docx original. O script altera apenas o XML do original, de modo que o template da IEEE (cabeçalhos, estilos e banner) fica preservado. Ele tem 11 páginas, contra 7 da versão anterior.
- **Ganho do piloto para o completo:** o texto agora informa que o dropout da LoRA também mudou entre as duas execuções (0,05 → 0). Por isso o ganho não é atribuído inteiramente ao volume de dados.
- **Referências novas:** Vaswani et al. (transformer) e Yang et al. (Gated DeltaNet). Todas as referências foram renumeradas pela ordem de citação.
