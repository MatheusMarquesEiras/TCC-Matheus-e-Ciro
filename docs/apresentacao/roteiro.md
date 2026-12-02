# Roteiro da apresentação — Triagem de Especialidade Médica com LLMs

Defesa: 02/12/2026, 17:20, IFPR Pinhais. Banca: Guilherme Werneck de Oliveira e William Simão de Deus. Orientador: Prof. João Paulo Orlando.

Divisão sugerida (ajustar no ensaio): **Matheus** abre e apresenta o método; **Ciro** apresenta os resultados; **Matheus** faz a demonstração; **Ciro** fecha. Tempos pensados para cerca de 20 minutos. Se o limite for outro, cortar primeiro nos slides 4, 13 e 14.

Regra geral: falar a ideia, não ler o slide. Cada fala abaixo é o que precisa sair; o resto é opcional.

---

## Parte 1 — Contexto e método (Matheus, ~8 min)

**1. Capa (30 s)**
- Boa tarde. Apresentar a dupla, o orientador e a banca.
- Em uma frase: ensinamos modelos de linguagem pequenos, que rodam numa placa de vídeo doméstica, a ler a queixa do paciente e dizer para qual especialista encaminhar.

**2. Motivação (1 min)**
- A espera por especialista no SUS chega a 57 dias em média.
- No Espírito Santo, em um milhão de encaminhamentos, a espera subiu de 419 para 1.077 dias entre 2014 e 2016.
- Parte disso é encaminhamento errado: quem entra na fila errada ocupa a vaga de outra pessoa.

**3. Objetivo (45 s)**
- Verificar se um modelo compacto, ajustado numa GPU de consumo, acerta a especialidade a partir da queixa em português.
- Por que compacto: modelos grandes são caros, dependem de nuvem, e dado de saúde não deveria sair do serviço.

**4. Trabalhos relacionados (45 s)**
- Já se previa departamento a partir da queixa, mas em chinês e com BERT.
- Em português, o MedPT trouxe o primeiro corpus grande.
- QLoRA torna o treino viável numa GPU só.
- A lacuna que atacamos: roteamento de especialidade em português com modelos que rodam em hardware de consumo.

**5. A tarefa (30 s)**
- Classificação fechada: entra a queixa em texto livre, sai só o nome da especialidade.
- 9 especialidades nos modelos finais; 10 no começo. Já explico a diferença.
- "Esse exemplo do dente é o que vamos rodar na demonstração."

**6. Por que 10 classes (1 min)**
- O MedPT tem 384 mil perguntas e 1.278 rótulos. O rótulo é a especialidade de quem respondeu.
- Ficamos com as 10 mais frequentes: 181 mil queixas, 47% do corpus.
- O resto é ruído ou tem pouco dado: 583 rótulos têm 10 queixas ou menos, e 1.182 são combinações ("Cardiologista, Médico clínico geral").

**7. Antes e depois (45 s)**
- 1.278 rótulos, depois 10 classes, depois 9.
- Nos finais juntamos Psicólogo e "Psicólogo, Psicanalista": as queixas eram iguais e o primeiro modelo nunca acertava a segunda.
- Divisão 80/10/10 estratificada, mantendo o desbalanceamento real.

**8. QLoRA (1 min)**
- O modelo base fica congelado em 4 bits; só treinamos os adaptadores, os blocos verdes.
- No Qwen 0.8B são 6,4 milhões de parâmetros treináveis, 0,84%, **menos de 1% do modelo**.
- É isso que faz caber numa placa de 12 GB, e o Gemma 1B até num notebook de 8 GB.

**9. Os quatro modelos (45 s)**
- Dois Qwen3.5 (0.8B e 2B), já ajustados a instruções, e dois Gemma 3 (1B e 4B) na versão base.
- Mesma receita para todos: 3 épocas, lote efetivo 32, AdamW 8 bits.
- Gemma 4B: limite de 512 tokens, descartando só 0,06% do treino.

**10. Como medimos (45 s)**
- Acurácia e F1 macro, que dá o mesmo peso a classes raras e frequentes.
- Sempre comparando com o mesmo modelo sem ajuste.
- Um LLM como juiz, com rubrica estilo HealthBench, em 100 queixas, para ver se a resposta faz sentido clínico.

> Transição para o Ciro: "Agora o Ciro mostra o que saiu disso."

---

## Parte 2 — Resultados (Ciro, ~8 min)

**11. Três etapas (45 s)**
- Etapa 1: só o Qwen 0.8B, primeiro no piloto e depois no dataset completo, com 10 classes.
- Etapa 2: os quatro modelos no piloto, para comparar arquiteturas antes do treino longo.
- Etapa 3: os quatro no dataset completo, já com 9 classes.
- Cada etapa tem um teste diferente: compara-se dentro da etapa.

**12. Etapa 1 (1 min)**
- Piloto: 66,8%, e o modelo nunca previa Psicólogo.
- Dataset completo: 85% de acurácia, F1 macro 0,79, umas 7 horas numa RTX 4070.
- O principal limite eram os dados (o dropout também mudou, de 0,05 para 0). Colocar exemplos no prompt piorou o modelo pequeno.

**13. F1 por especialidade (45 s)**
- Sintoma bem delimitado fica perto do perfeito: oftalmologia 1,00, dentista 0,97.
- Ponto fraco é saúde mental: "Psicólogo, Psicanalista" com F1 zero, porque o modelo responde Psicólogo.
- Isso motivou a fusão nos modelos finais.

**14. O juiz na etapa 1 (45 s)**
- Primeira nota: 0,344, num teste rápido com 10 queixas. O problema era a rubrica: penalizava subtriagem até em queixa de rotina.
- Restringimos a penalidade aos casos com sinal de emergência explícito: 0,951.
- Lição: nota de LLM juiz depende muito da redação da rubrica.

**15. Etapa 2, os quatro no piloto (45 s)**
- Sem ajuste, os Gemma base quase nunca respondem uma especialidade.
- Depois do ajuste, todos passam de 67%.
- O Qwen 2B empatou com o Gemma 4B treinando quase sete vezes mais rápido.

**16. Tabela geral (1 min)**
- Colunas: piloto (10 classes), completo com 10 classes (só o 0.8B) e finais (9 classes).
- Nos finais, todos passam de 89%.
- Ler dentro de cada coluna: os testes têm 500, 200 e 18.166 queixas.

**17. 91,4% (45 s)**
- Gemma 3 4B: 91,4% de acurácia e F1 macro 0,901.
- Mas são só 0,2 ponto acima do Qwen 2B, umas 38 queixas em 18 mil, com uma execução cada.
- Sem teste estatístico, não dá para dizer que um é melhor.

**18. Psiquiatra × Psicólogo (45 s)**
- Quase metade dos erros de cada modelo é essa confusão; ninguém passa de 0,63 de F1 em Psiquiatra.
- As duas recebem queixas com o mesmo vocabulário. O limite parece estar nos rótulos, não no modelo.

**19. Juiz nos finais (45 s)**
- Notas entre 0,94 e 0,97; nos casos com sinal de alerta, 13 a 15 acertos de 15.
- O juiz tem ruído: a mesma resposta certa recebeu 1,00 numa avaliação e 0,36 em outra.
- A nota serve para entender erros, não para ranquear modelos tão próximos.

> Transição: "Agora o Matheus mostra os modelos funcionando."

---

## Parte 3 — Demonstração (Matheus, ~2 min)

**20. Demo**
- Os quatro modelos rodam no navegador, com llama.cpp em WebAssembly: a queixa não sai do computador.
- Rodar o exemplo do dente, e se der tempo uma queixa de saúde mental.
- As respostas batem com a avaliação em 195 a 200 de 200 queixas de teste.
- **Antes de começar a defesa:** abrir a página e carregar o modelo, para ele já estar em cache. Ter prints de reserva caso a internet falhe.

---

## Parte 4 — Fechamento (Ciro, ~2 min)

**21. O que aprendemos (1 min)**
- Dados pesaram mais que tamanho: cerca de 18 pontos com mais dados, contra 0,2 ponto ao passar o modelo de 2 para 4,3 bilhões de parâmetros.
- O ajuste fino resolve até o modelo base.
- O erro que sobra está nos rótulos.
- Recomendação prática: Qwen3.5-2B, quase o mesmo resultado por bem menos custo.

**22. Limitações e próximos passos (45 s)**
- Limitações:
  - a confusão Psiquiatra × Psicólogo;
  - uma execução por modelo;
  - poucos casos urgentes;
  - juiz sem revisão médica;
  - o rótulo não é decisão de triagem.
- Próximos passos:
  - outras sementes e teste estatístico;
  - revisão por profissionais de saúde;
  - mais casos urgentes.

**23. Obrigado (os dois)**
- Agradecer à banca e ao orientador e abrir para perguntas. O QR code leva à demonstração.

---

## Perguntas prováveis da banca

| Pergunta | Resposta curta |
|---|---|
| Por que parar em 10 classes? | Foi um corte por frequência e uma escolha nossa. Neurologista e Pediatra (~7 mil cada) poderiam entrar. Cobrir 47% das queixas é uma limitação que reconhecemos. |
| O rótulo é confiável? | Não é decisão de triagem: é a especialidade de quem respondeu no fórum. Por isso tratamos como limitação, e parte do erro em saúde mental vem daí. |
| Por que não comparar piloto com final diretamente? | Os testes são diferentes (500 balanceadas, 200 e 18.166) e o número de classes mudou. A comparação válida é dentro de cada etapa. |
| O 66,8% → 85% prova que é efeito dos dados? | Indica fortemente, mas os testes não são o mesmo e o piloto usou dropout 0,05 contra 0 no completo. Por isso falamos "indica". |
| O Gemma 4B é o melhor? | Teve a maior acurácia, mas 0,2 ponto com uma execução não é diferença comprovada. Recomendamos o Qwen 2B pelo custo. |
| Quanto vale o juiz? | Serve para análise qualitativa. Ele tem ruído (1,00 vs 0,36 na mesma resposta) e não teve revisão médica. |
| E casos urgentes? | São poucos (15 na amostra do juiz). Os modelos acertaram de 13 a 15, mas é pouco para concluir. Está nos próximos passos. |
| Por que QLoRA e não treino completo? | Cabe numa GPU de 8–12 GB e treina menos de 1% dos parâmetros. Esse é o cenário de um serviço de saúde sem infraestrutura grande. |
| Isso substitui o médico? | Não. É apoio ao encaminhamento, só com 9 especialidades, e sem validação clínica. |
| Por que rodar no navegador? | Privacidade: a queixa não sai do computador, e não precisa de servidor com GPU. |
