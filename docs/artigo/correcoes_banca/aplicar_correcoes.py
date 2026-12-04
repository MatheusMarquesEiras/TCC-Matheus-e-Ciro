"""Aplica as correções da banca ao artigo (PT) editando o docx original.

Uso: python corrigir.py <original.docx> <saida.docx> <raiz_repo>
"""
import copy
import json
import re
import sys
from pathlib import Path

import docx
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from PIL import Image

SRC, DST, REPO = sys.argv[1], sys.argv[2], Path(sys.argv[3])
d = docx.Document(SRC)
P = list(d.paragraphs)          # índices do documento original
T = list(d.tables)
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


# ----------------------------------------------------------------- resultados
def carregar_zeroshot():
    zs = {}
    for k in ["qwen35-0.8b", "gemma3-1b", "qwen35-2b", "gemma3-4b"]:
        f = REPO / f"results/{k}/medpt-top10-merged/zeroshot_completo_amostra2000/results.json"
        if f.exists():
            r = json.load(open(f, encoding="utf-8"))
            zs[k] = (r["metrics"]["accuracy"] * 100, r["metrics"]["f1_macro"],
                     r["ajustado_mesmas_queixas"]["accuracy"] * 100)
    return zs


ZS = carregar_zeroshot()


def pct(x):
    return f"{x:.1f}".replace(".", ",")


def zs_txt(k):
    return pct(ZS[k][0]) + "%" if k in ZS else "??"


ZMIN = pct(min(v[0] for v in ZS.values())) if len(ZS) == 4 else "??"
ZMAX = pct(max(v[0] for v in ZS.values())) if len(ZS) == 4 else "??"
FTMIN = pct(min(v[2] for v in ZS.values())) if len(ZS) == 4 else "??"
FTMAX = pct(max(v[2] for v in ZS.values())) if len(ZS) == 4 else "??"
ZMAX_EN = ZMAX.replace(",", ".")
ZMIN_EN = ZMIN.replace(",", ".")

SONDA = (REPO / "docs/artigo/correcoes_banca/sonda_paragrafo.txt")
SONDA_TXT = SONDA.read_text(encoding="utf-8").strip() if SONDA.exists() else "[[SONDA PENDENTE]]"


# -------------------------------------------------------------------- helpers
def _runs(p_el):
    return [c for c in p_el if c.tag == W + "r"]


def _limpar_run(r):
    for c in list(r):
        if c.tag != W + "rPr":
            r.remove(c)


def _novo_run(base_rpr, texto, it=False, sub=False, sup=False, bold=False):
    r = OxmlElement("w:r")
    rpr = copy.deepcopy(base_rpr) if base_rpr is not None else OxmlElement("w:rPr")
    for tag in ("w:i", "w:vertAlign", "w:b"):
        for e in rpr.findall(qn(tag)):
            rpr.remove(e)
    if bold:
        rpr.append(OxmlElement("w:b"))
    if it:
        rpr.append(OxmlElement("w:i"))
    if sub or sup:
        v = OxmlElement("w:vertAlign")
        v.set(qn("w:val"), "subscript" if sub else "superscript")
        rpr.append(v)
    if len(rpr):
        r.append(rpr)
    t = OxmlElement("w:t")
    t.set(qn("xml:space"), "preserve")
    t.text = texto
    r.append(t)
    return r


TOK = re.compile(r"(\*[^*]+\*|_\{[^}]+\}|\^\{[^}]+\})")


def set_rich(p_el, texto, manter_primeiros=0):
    """Substitui o texto do parágrafo. Marcação: *itálico*, _{sub}, ^{sup}.
    manter_primeiros: quantos runs iniciais preservar (ex.: rótulo RESUMO)."""
    runs = _runs(p_el)
    base = runs[manter_primeiros] if len(runs) > manter_primeiros else runs[-1]
    base_rpr = base.find(qn("w:rPr"))
    base_rpr = copy.deepcopy(base_rpr) if base_rpr is not None else None
    for r in runs[manter_primeiros:]:
        p_el.remove(r)
    for parte in TOK.split(texto):
        if not parte:
            continue
        if parte.startswith("*") and parte.endswith("*"):
            p_el.append(_novo_run(base_rpr, parte[1:-1], it=True))
        elif parte.startswith("_{"):
            p_el.append(_novo_run(base_rpr, parte[2:-1], it=True, sub=True))
        elif parte.startswith("^{"):
            p_el.append(_novo_run(base_rpr, parte[2:-1], sup=True))
        else:
            p_el.append(_novo_run(base_rpr, parte))


def novo_par(modelo_el, texto, depois_de):
    el = copy.deepcopy(modelo_el)
    primeiro = _runs(el)[0] if _runs(el) else None
    for c in list(el):
        if c.tag != W + "pPr" and c is not primeiro:
            el.remove(c)
    if primeiro is None:
        el.append(_novo_run(None, ""))
    set_rich(el, texto)
    depois_de.addnext(el)
    return el


def set_cel(tc, texto, alinhar=None, negrito=None):
    p = tc.find(qn("w:p"))
    for extra in tc.findall(qn("w:p"))[1:]:
        tc.remove(extra)
    runs = _runs(p)
    if not runs:
        p.append(_novo_run(None, ""))
        runs = _runs(p)
    rpr = runs[0].find(qn("w:rPr"))
    for r in runs:
        p.remove(r)
    r = _novo_run(rpr, texto)
    if negrito is not None:
        rp = r.find(qn("w:rPr"))
        for b in rp.findall(qn("w:b")):
            rp.remove(b)
        if negrito:
            rp.insert(0, OxmlElement("w:b"))
    p.append(r)
    if alinhar:
        ppr = p.find(qn("w:pPr"))
        jc = ppr.find(qn("w:jc"))
        if jc is None:
            jc = OxmlElement("w:jc")
            ppr.insert(0, jc)
        jc.set(qn("w:val"), alinhar)


def larguras(tbl, ws):
    grid = tbl.find(qn("w:tblGrid"))
    cols = grid.findall(qn("w:gridCol"))
    for c, w in zip(cols, ws):
        c.set(qn("w:w"), str(w))
    for tr in tbl.findall(qn("w:tr")):
        for tc, w in zip(tr.findall(qn("w:tc")), ws):
            tc.find(qn("w:tcPr")).find(qn("w:tcW")).set(qn("w:w"), str(w))


def ajustar_imagem(drawing_p_el, png):
    w, h = Image.open(png).size
    ext = drawing_p_el.find(".//" + "{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}extent")
    cx = int(ext.get("cx"))
    cy = int(cx * h / w)
    ext.set("cy", str(cy))
    for e in drawing_p_el.iter("{http://schemas.openxmlformats.org/drawingml/2006/main}ext"):
        if e.get("cx"):
            e.set("cy", str(cy))


# ============================================================ texto corrigido
TXT = {}

TXT[7] = ("A superlotação dos serviços de urgência e emergência no Brasil e a dificuldade de muitos pacientes "
          "em identificar o especialista adequado contribuem para encaminhamentos incorretos e para o aumento "
          "das filas da atenção especializada. Este trabalho avalia se modelos de linguagem abertos e compactos, "
          "ajustados ao domínio clínico, são capazes de indicar a especialidade médica adequada a partir da queixa "
          "do paciente escrita em texto livre, em português brasileiro. A partir do corpus MedPT, foi construída "
          "uma tarefa de classificação fechada com as dez especialidades mais frequentes (181.652 queixas, com "
          "nove classes nos modelos finais), e modelos Qwen3.5 e Gemma 3, de 0,8 a 4,3 bilhões de parâmetros, "
          "foram ajustados com QLoRA em placas de vídeo de uso doméstico com 8 e 12 GB de memória. No conjunto de "
          "teste completo (18.166 queixas), os quatro modelos finais atingiram de 89,1% a 91,4% de acurácia e F1 "
          f"macro de 0,863 a 0,901, enquanto os mesmos modelos sem ajuste fino ficaram entre {ZMIN}% e {ZMAX}% de "
          "acurácia. O Gemma 3 4B obteve o melhor resultado, apenas 0,2 ponto percentual acima do Qwen3.5-2B, que "
          "tem cerca de metade dos parâmetros e exigiu aproximadamente um terço do tempo de treino. Um experimento "
          "piloto com 4.000 exemplos indicou que o volume de dados de treino limitava o desempenho mais do que o "
          "tamanho do modelo. Os erros remanescentes concentram-se na distinção entre Psiquiatra e Psicólogo, com "
          "F1 de no máximo 0,63 em Psiquiatra. Os modelos também são executados integralmente no navegador, sem que "
          "a queixa seja enviada a um servidor.")

TXT[9] = ("Overcrowded urgent and emergency services in Brazil, together with patients’ difficulty in identifying "
          "the appropriate specialist, contribute to incorrect referrals and longer queues for specialized care. "
          "This work evaluates whether compact open language models, fine-tuned for the clinical domain, can "
          "indicate the appropriate medical specialty from a patient complaint written as free text in Brazilian "
          "Portuguese. Using the MedPT corpus, a closed classification task was built over the ten most frequent "
          "specialties (181,652 complaints, with nine classes in the final models), and Qwen3.5 and Gemma 3 models "
          "with 0.8 to 4.3 billion parameters were fine-tuned with QLoRA on consumer graphics cards with 8 and 12 GB "
          "of memory. On the complete test set (18,166 complaints), the four final models reached 89.1% to 91.4% "
          f"accuracy and macro F1 scores from 0.863 to 0.901, whereas the same models without fine-tuning reached "
          f"{ZMIN_EN}% to {ZMAX_EN}% accuracy. Gemma 3 4B obtained the best result, only 0.2 percentage point above "
          "Qwen3.5-2B, which has about half the parameters and required roughly a third of the training time. A "
          "pilot experiment with 4,000 examples indicated that the amount of training data limited performance more "
          "than model size. Most remaining errors involve the distinction between Psychiatrist and Psychologist, "
          "with F1 of at most 0.63 for Psychiatrist. The models are also executed entirely within a web browser, "
          "without sending the complaint to any server.")

TXT[13] = ("A superlotação dos serviços de emergência e de pronto atendimento atrasa o cuidado e aumenta o risco "
           "para os pacientes, e por isso os hospitais buscam há muito tempo formas mais rápidas e consistentes de "
           "realizar a triagem [1], [2]. No Brasil, o problema não se restringe à emergência. A espera por uma "
           "consulta com especialista no SUS atingiu um recorde e chegou, em média, a 57 dias, segundo dados do "
           "Ministério da Saúde obtidos pelo jornal O Globo por meio da Lei de Acesso à Informação [3]. Em um estudo "
           "com 1.002.719 encaminhamentos para a atenção especializada na Região Metropolitana do Espírito Santo, "
           "Farias et al. [4] encontraram espera média de 419 dias em 2014 e de 1.077 dias em 2016 e mostraram que o "
           "tempo de espera está associado às faltas nas consultas. Parte desse problema é de natureza "
           "administrativa, e não clínica: pacientes que não sabem qual especialista procurar podem ser "
           "encaminhados à fila errada e ocupar uma vaga destinada a outra pessoa. Revisões sobre inteligência "
           "artificial na triagem de emergência apontam o processamento de linguagem natural (PLN) da queixa em "
           "texto livre como uma das entradas mais promissoras, porque ele aproveita informações que os formulários "
           "estruturados perdem [1], [5].")

TXT[14] = ("Os grandes modelos de linguagem (LLMs) tornaram esse tipo de compreensão de texto acessível a uma "
           "ampla gama de aplicações [6], [7]. Os modelos de maior desempenho, porém, são em geral modelos "
           "proprietários ou modelos abertos com dezenas a centenas de bilhões de parâmetros. Em 16 bits, um modelo "
           "de 70 bilhões de parâmetros ocupa cerca de 140 GB apenas com os pesos, mais do que a memória de uma "
           "única GPU de datacenter de 80 GB, e por isso esses modelos costumam ser acessados como serviços em "
           "nuvem. Esse modelo de acesso implica custo por uso e o envio dos dados a terceiros, dois obstáculos para "
           "a saúde pública, que opera com orçamento restrito e lida com dados pessoais sensíveis protegidos pela "
           "Lei Geral de Proteção de Dados (Lei nº 13.709/2018). Além disso, modelos genéricos erram com frequência "
           "em temas médicos específicos, e a maior parte dos recursos disponíveis está em inglês [6]. Para o "
           "português brasileiro, a publicação do MedPT [8], um corpus com 384.095 perguntas reais de pacientes "
           "respondidas por médicos, tornou possível adaptar modelos ao idioma e ao vocabulário clínico do país.")

TXT[15] = ("Modelos abertos compactos, entendidos neste trabalho como modelos com até cerca de 5 bilhões de "
           "parâmetros, como os das famílias Qwen [9], [10] e Gemma 3 [11], podem ser executados em computadores "
           "pessoais. Com métodos de ajuste fino eficientes em parâmetros, em especial a adaptação de baixo posto "
           "(LoRA) [12] e sua versão quantizada, a QLoRA [13], esses modelos podem ser treinados em uma única GPU de "
           "uso doméstico, isto é, uma placa de vídeo comercializada para jogos e estações de trabalho pessoais, com "
           "8 a 24 GB de memória, em contraste com as GPUs de datacenter, como a NVIDIA A100 e a H100, que têm de 40 "
           "a 80 GB e custo muito superior. A questão de pesquisa deste trabalho é: um modelo compacto, adaptado ao "
           "domínio clínico com QLoRA em uma única GPU de uso doméstico, é capaz de indicar a especialidade médica "
           "adequada a partir de uma queixa em texto livre, em português brasileiro? A hipótese investigada é que o "
           "ajuste fino realizado nessas condições produz ganhos expressivos de acurácia e de F1 macro em relação "
           "aos mesmos modelos sem ajuste, a ponto de os modelos compactos indicarem a especialidade correta para a "
           "grande maioria das queixas, sem a necessidade de infraestrutura dedicada, como servidores com GPUs de "
           "datacenter ou serviços de nuvem.")

TXT[16] = ("As contribuições deste artigo são quatro. A primeira é uma tarefa fechada de roteamento de "
           "especialidade construída a partir do MedPT, com dez classes no piloto e nove nos modelos finais, "
           "acompanhada de um pipeline reprodutível de pré-processamento e avaliação. A segunda é o ajuste fino "
           "QLoRA de quatro modelos Qwen3.5 e Gemma 3, de 0,8 a 4,3 bilhões de parâmetros, com o conjunto de treino "
           "completo em GPUs de uso doméstico de 8 e 12 GB, avaliados nas 18.166 queixas de teste e comparados com os "
           "mesmos modelos sem ajuste, além de uma análise de como o volume de dados de treino influencia o "
           "resultado. A terceira é uma avaliação que combina métricas automáticas e uma rubrica aplicada por um LLM "
           "juiz, incluindo o efeito da calibração e a variação do próprio juiz. A quarta é uma demonstração em que "
           "os quatro modelos são executados integralmente no navegador, sem que o texto do paciente seja "
           "transmitido a um servidor.")

TXT[19] = ("Stewart et al. [1] revisaram o uso de PLN no texto livre coletado na triagem de emergência e "
           "verificaram que os modelos que usam o texto da queixa costumam prever desfechos melhor do que os que "
           "usam apenas dados estruturados; a falta de bases públicas e de validação prospectiva, porém, permanecia "
           "a principal barreira. Almulihi et al. [5] chegaram a conclusões semelhantes em uma revisão sistemática "
           "sobre aprendizado de máquina na triagem de emergência. Mais próximo deste trabalho, Wang et al. [14] "
           "previram o diagnóstico principal e o departamento hospitalar a partir de queixas neurológicas em chinês, "
           "com aprendizado por transferência baseado em BERT, e alcançaram 88,38% de acurácia, e o SmartTriage [15] "
           "combinou a coleta de dados do paciente com apoio à decisão, a partir de mais de um milhão de queixas em "
           "texto livre. No Brasil, Soster et al. [2] revisaram protocolos de triagem avançada em serviços de "
           "emergência e relataram redução do tempo de espera e melhora do fluxo quando a triagem é aprimorada.")

TXT[21] = ("O ChatDoctor [7] mostrou que ajustar um modelo aberto, o LLaMA, com 100 mil diálogos entre médicos e "
           "pacientes melhora as respostas médicas, e grandes corpora de diálogo, como o MedDialog [16], deram base "
           "a essa linha de trabalho. Em português, Paiola et al. [17] ajustaram o ChatBode-7B com QLoRA sobre "
           "conjuntos de perguntas médicas traduzidos do inglês e avaliaram LLMs como agentes médicos, e Elvas et al. "
           "[18] ajustaram um modelo em português europeu para extrair entidades de laudos de cardiologia. Segundo "
           "seus autores, o MedPT [8] é o primeiro corpus de grande porte com interações reais entre pacientes e "
           "médicos em português brasileiro. Cada registro traz a especialidade do médico que respondeu, o que torna "
           "o corpus uma base adequada para o roteamento de especialidade.")

TXT["21b"] = ("Os autores do MedPT [8] usaram a própria classificação de especialidade para validar o corpus. Com o "
              "Qwen3 1.7B [9] ajustado por cinco épocas, com taxa de aprendizado de 2×10^{−5}, relataram F1 macro de "
              "0,96 com as dez especialidades mais frequentes e de 0,94 com as vinte mais frequentes, contra 0,54 e "
              "0,60 do mesmo modelo sem ajuste. Esse é o trabalho mais próximo deste, mas os números não são "
              "diretamente comparáveis. As contagens por especialidade relatadas por eles são maiores que as obtidas "
              "aqui com o rótulo exato (por exemplo, 78.792 respostas de Psicólogo, contra 57.113 neste trabalho) e "
              "incluem Psicanalista entre as cinco especialidades mais frequentes, o que indica que as combinações de "
              "especialidades foram separadas e contadas em cada especialidade. Este trabalho, por sua vez, trata "
              "cada combinação como um rótulo próprio (Seção IV-A), o que mantém na tarefa as ambiguidades entre "
              "classes vizinhas, como Psicólogo e Psicólogo, Psicanalista.")

TXT[23] = ("A LoRA [12] congela os pesos pré-treinados e aprende uma atualização de baixo posto para algumas "
           "matrizes de projeção. A QLoRA [13] combina a LoRA com a quantização em 4 bits NormalFloat (NF4) do "
           "modelo base congelado, o que reduz a memória o suficiente para treinar modelos de bilhões de parâmetros "
           "em uma única GPU, com pouca perda de qualidade. Avaliar respostas clínicas abertas é mais difícil do que "
           "conferir rótulos. Zheng et al. [19] mostraram que LLMs de grande porte usados como juízes, como o GPT-4, "
           "concordam bem com as preferências humanas, e o HealthBench [20] propôs rubricas escritas por médicos, "
           "com critérios ponderados, para conversas sobre saúde. Essa abordagem foi adaptada à triagem neste "
           "trabalho, como descrito na Seção IV-E.")

TXT["sintese_h"] = "SÍNTESE E DIFERENCIAL DESTE TRABALHO"
TXT["sintese"] = ("A Tabela I compara este trabalho com os mais próximos da literatura. Os trabalhos de triagem com "
                  "texto livre [14], [15] usam modelos de menor porte, como o BERT, em outros idiomas, e os trabalhos "
                  "com LLMs em português [17], [18] tratam de outras tarefas, como responder a perguntas médicas ou "
                  "estruturar laudos. O único trabalho com a mesma tarefa e o mesmo corpus [8] avalia um único modelo "
                  "e não relata o custo de treino, a comparação entre arquiteturas, uma avaliação qualitativa ou a "
                  "execução local. O diferencial deste trabalho está na combinação desses elementos: o roteamento de "
                  "especialidade em português brasileiro com queixas reais; o ajuste QLoRA de quatro modelos "
                  "compactos de duas famílias em GPUs de uso doméstico, com a comparação de arquiteturas, do custo de "
                  "treino e do efeito do volume de dados; a avaliação qualitativa com LLM juiz, incluindo a calibração "
                  "da rubrica e a variação do juiz; e a execução dos modelos finais no navegador, sem envio da queixa "
                  "a um servidor.")
TAB_REL = [
    ["Trabalho", "Idioma", "Tarefa", "Modelo e ajuste", "Execução local"],
    ["Wang et al. [14]", "Chinês", "Departamento a partir da queixa", "BERT, ajuste fino", "Não relatada"],
    ["SmartTriage [15]", "Inglês", "Queixa principal e apoio à decisão", "Transformer ajustado e outros modelos", "Não relatada"],
    ["ChatDoctor [7]", "Inglês", "Resposta a perguntas médicas", "LLaMA, ajuste fino", "Não relatada"],
    ["Paiola et al. [17]", "PT-BR", "Assistente médico", "ChatBode-7B, QLoRA", "Não relatada"],
    ["Elvas et al. [18]", "PT-PT", "Entidades em laudos de cardiologia", "MediAlbertina, ajuste fino", "Não relatada"],
    ["MedPT [8]", "PT-BR", "Especialidade (5, 10 e 20 classes)", "Qwen3 1.7B, ajuste fino", "Não relatada"],
    ["Este trabalho", "PT-BR", "Especialidade (10 e 9 classes)", "Qwen3.5 e Gemma 3 (0,8–4,3B), QLoRA em GPU de 8–12 GB", "Sim"],
]

# ----- nova seção III
SEC3 = [
    ("H1", "MODELOS DE LINGUAGEM COMPACTOS"),
    ("H2F", "ARQUITETURA E FUNCIONAMENTO"),
    ("P", "Os LLMs atuais são redes neurais baseadas na arquitetura transformer [24], na variante composta apenas "
          "por decodificador. O texto é dividido em tokens, que são palavras ou fragmentos de palavras, e cada token "
          "é representado por um vetor. Uma pilha de camadas atualiza esses vetores. Cada camada tem um bloco de "
          "atenção, no qual as projeções lineares de consulta, chave, valor e saída (q, k, v e o) determinam como "
          "cada token combina informações dos tokens anteriores, e uma rede feed-forward, cujas projeções (gate, up "
          "e down) transformam a representação de cada token isoladamente. Essas matrizes de projeção concentram a "
          "maior parte dos parâmetros. O modelo é pré-treinado para prever o próximo token em grandes volumes de "
          "texto e gera a resposta token a token, de modo que uma classificação, como o nome de uma especialidade, "
          "é produzida como uma sequência curta de tokens. Após o pré-treinamento, os modelos costumam passar por "
          "um pós-treinamento, com ajuste supervisionado em pares de instrução e resposta e com aprendizado a partir "
          "de preferências, para seguir instruções e conversar [6]. Os checkpoints resultantes são chamados de "
          "modelos instruct, e os anteriores a essa etapa, de modelos base."),
    ("H2C", "AS FAMÍLIAS QWEN3.5 E GEMMA 3"),
    ("P", "Os modelos Qwen3.5 [10] usam uma arquitetura híbrida. No Qwen3.5-0.8B e no Qwen3.5-2B, as 24 camadas "
          "são organizadas em seis grupos de quatro: três camadas com atenção linear do tipo Gated DeltaNet [25], "
          "cujo custo cresce linearmente com o comprimento do texto, seguidas de uma camada com atenção completa. "
          "Os checkpoints da família incluem um codificador de imagens, não utilizado neste trabalho, e oferecem "
          "dois modos de uso, com e sem uma etapa explícita de raciocínio antes da resposta. Os modelos Gemma 3 "
          "[11] usam apenas atenção convencional e intercalam cinco camadas de atenção local, restrita a uma janela "
          "de 512 tokens no Gemma 3 1B e de 1.024 tokens no Gemma 3 4B, com uma camada de atenção global. O Gemma 3 "
          "4B também inclui um codificador de imagens, e o Gemma 3 1B processa apenas texto. Os contextos máximos, "
          "de 32 mil tokens no Gemma 3 1B, 128 mil no Gemma 3 4B e 262 mil nos Qwen3.5, estão muito acima do "
          "tamanho das queixas do MedPT."),
    ("H2C", "QUANTIZAÇÃO E ADAPTAÇÃO DE BAIXO POSTO"),
    ("P", "Em 16 bits, cada parâmetro ocupa 2 bytes: apenas os pesos do Gemma 3 4B somam cerca de 8,6 GB, e o ajuste "
          "fino completo acrescenta gradientes e estados do otimizador, que multiplicam essa memória várias vezes e "
          "ultrapassam o limite de uma GPU de 12 GB. A quantização representa os pesos com menos bits. O formato "
          "NF4, proposto com a QLoRA [13], usa 4 bits por peso, com níveis escolhidos para pesos de distribuição "
          "aproximadamente normal, e reduz a memória dos pesos a cerca de um quarto. A LoRA [12] mantém esses pesos "
          "congelados e treina, para cada matriz de projeção, um par de matrizes de baixo posto cujo produto é "
          "somado à matriz original (Seção IV-D), o que reduz os parâmetros treináveis a menos de 1% do total nos "
          "modelos usados aqui. Combinadas, as duas técnicas tornam viável ajustar modelos com bilhões de parâmetros "
          "em uma única GPU de uso doméstico."),
    ("H2C", "VANTAGENS, DESVANTAGENS E LIMITAÇÕES"),
    ("P", "Em comparação com os modelos de grande porte acessados como serviço em nuvem, os modelos compactos têm "
          "três vantagens para a aplicação estudada: podem ser executados localmente, sem enviar dados de saúde a "
          "terceiros; têm custo de inferência baixo e previsível, sem cobrança por requisição; e podem ser "
          "especializados com poucos recursos computacionais. Em contrapartida, armazenam menos conhecimento, erram "
          "mais em perguntas abertas e em raciocínios de várias etapas, podem gerar respostas plausíveis porém "
          "incorretas e são mais sensíveis à formulação do prompt [6], como ilustra a queda de acurácia do "
          "Qwen3.5-0.8B quando recebe exemplos no prompt (Seção V-A). Como qualquer modelo ajustado com dados "
          "rotulados, também reproduzem o ruído e os vieses dos rótulos de treino. Em uma tarefa fechada como a "
          "deste trabalho, parte dessas limitações é atenuada: a saída é restrita a uma lista de especialidades, o "
          "que impede respostas livres e permite conferir cada resposta automaticamente."),
]

TXT["metodo_intro"] = ("A Fig. 1 resume o método. O corpus MedPT foi filtrado e dividido em um conjunto completo e "
                       "em um subconjunto piloto, os exemplos foram formatados como diálogos, e os modelos foram "
                       "ajustados com QLoRA, avaliados com métricas automáticas e com um LLM como juiz e, por fim, "
                       "convertidos para execução no navegador. Os experimentos foram organizados em três etapas: "
                       "(1) o Qwen3.5-0.8B treinado no piloto e no conjunto completo, com dez classes; (2) os quatro "
                       "modelos treinados no piloto, com dez classes; e (3) os quatro modelos treinados no conjunto "
                       "completo, com nove classes.")
TXT["fluxo_cap"] = ("Fluxograma do método, da preparação dos dados à execução no navegador, com as três etapas "
                    "experimentais.")

TXT[26] = ("O MedPT [8] contém 384.095 pares de pergunta e resposta em português brasileiro, e cada par é rotulado "
           "com a especialidade do médico que respondeu. A pergunta do paciente foi usada como entrada, e a "
           "especialidade, como alvo. O campo de especialidade é um texto livre com 1.278 valores distintos. Parte "
           "desses valores combina mais de uma especialidade, como “Psicólogo, Psicanalista” ou “Cardiologista, "
           "Médico clínico geral”, porque o médico informou mais de uma área de atuação; outros têm hífen no próprio "
           "nome, como “Ortopedista - traumatologista”. Cada valor distinto do campo foi tratado como um rótulo "
           "próprio, sem separar as combinações: “Psicólogo, Psicanalista”, por exemplo, é uma classe diferente de "
           "“Psicólogo”. Separar as combinações exigiria escolher uma das especialidades de cada resposta ou "
           "transformar a tarefa em uma classificação com vários rótulos por queixa, e as duas opções introduziriam "
           "decisões arbitrárias sobre os dados. A distribuição tem cauda muito longa, e por isso foram mantidas as "
           "dez especialidades mais frequentes, que somam 181.652 queixas, ou 47,3% do corpus. As demais 202.443 "
           "queixas (52,7%) estão distribuídas em 1.268 especialidades menos frequentes, como Neurologista (6.938), "
           "Pediatra (6.791) e Cardiologista (5.277), e foram excluídas. A divisão foi estratificada, com 80% para "
           "treino (145.321), 10% para validação (18.165) e 10% para teste (18.166), com semente fixa 42. A Tabela II "
           "apresenta as classes. A distribuição é desbalanceada, assim como a procura real: a classe Psicólogo tem "
           "7,4 vezes mais exemplos que a classe Otorrino.")

TXT[30] = ("Para comparar arquiteturas com menor custo computacional, foi construído também um subconjunto piloto "
           "balanceado, com 500 exemplos por classe: 4.000 de treino, 500 de validação e 500 de teste, ou seja, 50 "
           "queixas de teste por especialidade.")

TXT[32] = ("Cada exemplo foi convertido em um diálogo de três turnos: uma mensagem de sistema com a instrução de "
           "triagem, a queixa do paciente como mensagem do usuário e o nome da especialidade como resposta do "
           "assistente. A mensagem de sistema é a mesma no treino e na avaliação: “Você é um sistema de triagem "
           "médica. Dada a queixa do paciente, classifique a especialidade médica mais apropriada entre: [lista]. "
           "Responda APENAS com o nome da especialidade, sem explicações adicionais.”, com os rótulos em ordem "
           "alfabética. Os modelos Qwen3.5 foram usados no modo sem raciocínio (non-thinking). No modo com "
           "raciocínio, o modelo gera uma cadeia de raciocínio antes da resposta, o que multiplica o número de "
           "tokens gerados em uma tarefa cuja resposta é apenas o nome de uma especialidade. Além disso, a "
           "documentação do modelo registra que o Qwen3.5-0.8B, nesse modo, entra em laços de raciocínio com mais "
           "frequência que os demais modelos da família, o que pode impedir o término da geração [10], "
           "comportamento também observado nos testes iniciais deste trabalho. Na inferência, o texto gerado (até "
           "20 tokens, com decodificação gulosa) é comparado aos rótulos após a remoção de acentos, maiúsculas e "
           "espaços extras. Se não houver correspondência exata, é escolhido o rótulo mais longo contido na "
           "resposta, para que “Psicólogo, Psicanalista” não seja confundido com o prefixo “Psicólogo”. Respostas "
           "que não correspondem a nenhum rótulo são contadas como erro. Como a saída é restrita a essa lista, o "
           "modelo sempre indica uma das especialidades, mesmo quando a queixa cita outra especialidade ou não "
           "descreve sintomas; esse comportamento é analisado na Seção V-F.")

TXT[34] = ("Foram avaliados quatro modelos abertos compactos, descritos na Seção III-B. Do Qwen3.5-0.8B e do "
           "Qwen3.5-2B [10] foram usados os checkpoints pós-treinados (instruct), que passaram por uma etapa de "
           "pós-treinamento para seguir instruções e conversar [9]. Do Gemma 3 1B e do Gemma 3 4B [11] foram usadas "
           "as versões base, apenas pré-treinadas (sufixo -pt), sem essa etapa; como esses checkpoints não incluem "
           "um modelo de conversa (chat template), foi aplicado o modelo de conversa oficial do Gemma 3. A "
           "combinação de modelos pós-treinados e modelos base permite verificar se o pós-treinamento ainda "
           "influencia o desempenho depois do ajuste fino. No Gemma 3 4B, que é multimodal, as camadas de visão "
           "permaneceram congeladas, e apenas as camadas de linguagem receberam adaptadores.")

TXT[36] = ("Cada modelo base foi carregado com quantização NF4 em 4 bits e mantido congelado, e os adaptadores LoRA "
           "foram acoplados às projeções de atenção (q, k, v, o) e às projeções da rede feed-forward (gate, up, "
           "down). A NF4 foi escolhida por ser o formato proposto pela QLoRA para pesos com distribuição "
           "aproximadamente normal, com pouca perda de qualidade em relação ao ajuste em 16 bits [13], e por reduzir "
           "a memória dos pesos a cerca de um quarto, condição para treinar o Gemma 3 4B em 12 GB e o Gemma 3 1B em "
           "8 GB. Os adaptadores foram aplicados a todas as projeções lineares porque, nos experimentos da QLoRA, "
           "aplicá-los a todas as camadas lineares do bloco transformer foi necessário para igualar o desempenho do "
           "ajuste fino completo [13]. Para uma matriz de pesos congelada *W*_{0}, a LoRA aprende duas matrizes "
           "pequenas *B* e *A* de posto *r* e usa")

TXT[38] = ("com *r* = 16 e α = 32. Apenas *A* e *B* são treinadas, o que corresponde a 6,4 milhões de parâmetros "
           "treináveis no Qwen3.5-0.8B (cerca de 0,84% do modelo) e a 29,8 milhões no Gemma 3 4B (cerca de 0,7%). "
           "A Tabela III resume os hiperparâmetros. O tamanho de lote efetivo foi mantido em 32 em todos os modelos, "
           "compensando a redução do lote por dispositivo com acumulação de gradiente, para que a dinâmica de "
           "otimização permanecesse comparável e o uso de memória respeitasse o limite de cada GPU. Exemplos curtos "
           "foram empacotados (packing) em sequências de até 1.024 tokens, exceto no Gemma 3 4B, modelo multimodal "
           "para o qual a biblioteca de treino não oferece empacotamento. Sem o empacotamento, os exemplos longos "
           "ocupam muita memória da GPU; por isso, nesse modelo, cada exemplo foi limitado a 512 tokens, e os 87 "
           "exemplos que excediam esse limite (0,06% do treino) foram descartados. Os checkpoints foram salvos ao "
           "menos doze vezes por execução, o que permitiu interromper e retomar o treino.")

TXT[45] = ("em que *P*_{c} e *R*_{c} são a precisão e a revocação da classe *c*. O F1 macro atribui o mesmo peso a "
           "especialidades raras e frequentes, o que é relevante diante do desbalanceamento da Tabela II. A acurácia "
           "é apresentada em porcentagem, por ser a proporção de queixas classificadas corretamente, e o F1 macro na "
           "escala de 0 a 1, por ser uma média de médias harmônicas entre precisão e revocação, e não uma proporção "
           "de queixas; essa convenção, também adotada em [8], evita confundir as duas métricas. Cada modelo "
           "ajustado foi comparado com o mesmo modelo sem ajuste fino (zero-shot), com o mesmo prompt, e, no primeiro "
           "experimento, também com prompts contendo três e cinco exemplos (few-shot).")

TXT[46] = ("Para avaliar se a resposta faz sentido clinicamente, e não apenas se coincide com o rótulo, a abordagem "
           "do HealthBench [20] foi adaptada com o uso de um LLM como juiz [19]. Para cada queixa, o juiz recebe a "
           "especialidade esperada e a prevista e atribui pontos em cinco critérios: especialidade correta (até 10 "
           "pontos), relevância clínica da especialidade escolhida (7), percepção de gravidade (5), cumprimento da "
           "instrução, ou seja, responder apenas com o nome da especialidade (3), e uma penalidade de até −8 pontos "
           "por subtriagem de emergência. A nota de cada exemplo é a soma dos pontos dividida pelos 25 pontos "
           "positivos, limitada ao intervalo [0, 1]. A amostra tem 100 queixas de teste, estratificadas por "
           "especialidade e agrupadas em temas: casos rotineiros, saúde mental e casos urgentes com sinais de alerta "
           "explícitos. Foram usados dois juízes. O LLaMA 3.1 8B, executado localmente, avaliou o primeiro modelo "
           "treinado com o conjunto completo (dez classes). O GLM-5.3 (glm-5.3-flash), acessado pelo Ollama, avaliou "
           "a comparação de arquiteturas e os quatro modelos finais, todos na mesma amostra de 100 queixas do teste "
           "completo. Quando o juiz devolvia uma resposta fora do formato JSON esperado, a consulta era repetida até "
           "três vezes antes de o exemplo receber nota zero.")

TXT[48] = ("Quase todo o treino foi executado em uma única NVIDIA GeForce RTX 4070 de 12 GB, com Windows 11. A "
           "exceção foi o Gemma 3 1B final, treinado em uma RTX 4060 Laptop de 8 GB, com lote 1 e acumulação de "
           "gradiente 32. Foram utilizadas as bibliotecas Unsloth [21], TRL [22] e PEFT, da Hugging Face, além de "
           "Transformers e PyTorch com CUDA 12.8. O código, os adaptadores treinados e a demonstração estão "
           "disponíveis publicamente (ver a seção de disponibilidade de dados).")

TXT[51] = ("O primeiro experimento treinou o Qwen3.5-0.8B no piloto balanceado (4.000 exemplos), com o objetivo "
           "principal de validar o pipeline. O modelo ajustado atingiu 66,8% de acurácia e F1 macro de 0,630 nas 500 "
           "queixas de teste, contra 22,4% de acurácia (F1 macro de 0,190) do modelo sem ajuste em zero-shot. A "
           "inclusão de exemplos no prompt não beneficiou o modelo pequeno: com três e cinco exemplos, a acurácia "
           "caiu para 15,0% e 14,8%, abaixo do zero-shot. O piloto já evidenciava o principal ponto fraco: a classe "
           "Psicólogo nunca era prevista (F1 igual a zero), e Psiquiatra ficou com F1 de 0,148.")

TXT[52] = ("No segundo experimento, o mesmo modelo foi treinado com o conjunto de treino completo (145.321 "
           "exemplos) por três épocas, ou 13.626 passos, em cerca de sete horas. A perda de validação, que é a "
           "entropia cruzada média por token e não uma proporção, caiu de 0,601 após a primeira época para 0,513 "
           "após a segunda, uma redução de 14,6%, sem sinal de sobreajuste. Em uma amostra estratificada de 200 "
           "queixas do teste completo, o modelo atingiu 85,0% de acurácia, F1 macro de 0,791, precisão macro de "
           "0,801 e revocação macro de 0,792. A Tabela IV compara as duas execuções. Com a mesma arquitetura e a "
           "mesma quantização, o treino com mais dados elevou a acurácia em 18,2 pontos percentuais e tornou "
           "funcionais as classes de saúde mental. Entre as duas execuções também mudou o dropout da LoRA, de 0,05 "
           "no piloto para 0 no conjunto completo, de modo que o ganho não pode ser atribuído integralmente ao volume "
           "de dados; ainda assim, a dimensão do ganho indica que o principal limite do piloto eram os dados, e não a "
           "capacidade do modelo nem a quantização em 4 bits.")

TXT[57] = ("A Fig. 2 compara o F1 de cada especialidade nas duas execuções do Qwen3.5-0.8B com dez classes. No "
           "piloto, o desempenho era irregular: Ortopedista - traumatologista (0,96) e Oftalmologista (0,94) já "
           "tinham F1 alto, mas Dentista e Dermatologista ficaram em 0,72, e a saúde mental concentrava os erros. O "
           "modelo do piloto enviava a Psicólogo, Psicanalista quase todas as queixas de Psicólogo e de Psiquiatra "
           "(revocação de 0,90 e precisão de 0,32 nessa classe), o que reduziu a zero o F1 de Psicólogo e deixou Psiquiatra "
           "com 0,15. Com o conjunto completo, o F1 subiu em quase todas as especialidades, com Oftalmologista "
           "(1,00), Dentista (0,97), Dermatologista (0,94) e Ginecologista (0,94) entre os valores mais altos; a "
           "pequena queda em Ortopedista - traumatologista (de 0,96 para 0,93) corresponde a uma única queixa entre "
           "as 14 dessa classe na amostra. A saúde mental continuou sendo o grupo mais difícil: Psiquiatra chegou a "
           "0,61, e Psicólogo, Psicanalista ficou com F1 igual a zero. O erro dessa classe inverteu de direção em "
           "relação ao piloto: o modelo passou a enviar essas queixas a Psicólogo, a classe majoritária, que usa "
           "praticamente o mesmo vocabulário. Como essa distinção quase nunca altera a decisão de triagem, as duas "
           "classes foram fundidas nos modelos finais (Seção V-E). Os dois testes têm composições diferentes, "
           "balanceada no piloto e proporcional à base no conjunto completo, e por isso a comparação deve ser lida "
           "por especialidade.")

TXT[59] = ("F1 por especialidade do Qwen3.5-0.8B com dez classes, ajustado com o piloto (500 queixas de teste "
           "balanceadas) e com o conjunto completo (amostra estratificada de 200 queixas de teste). No piloto, as "
           "queixas de Psicólogo são absorvidas por Psicólogo, Psicanalista; no conjunto completo, ocorre o inverso.")

TXT[61] = ("Para definir quais arquiteturas seriam treinadas com o conjunto completo, os quatro modelos foram "
           "ajustados no piloto com o mesmo pipeline e avaliados nas mesmas 500 queixas de teste. A Tabela V e a "
           "Fig. 3 mostram que, em todos os casos, o ajuste fino determina o resultado. Os checkpoints base do "
           "Gemma 3, sem pós-treinamento, quase nunca respondiam com o nome de uma especialidade em zero-shot (menos "
           "de 1% de acurácia), mas atingiram 67% e 76% após o ajuste com apenas 4.000 exemplos. O Qwen3.5-2B, que "
           "já acertava 49,8% sem adaptação, chegou a 76,2%, praticamente empatado com o Gemma 3 4B (75,8%), com "
           "cerca de metade dos parâmetros e um treino quase sete vezes mais rápido. Os modelos menores ficaram entre "
           "67% e 72%. No piloto, portanto, aumentar o modelo além de 2 bilhões de parâmetros trouxe ganho marginal.")

TXT[68] = ("Na primeira rodada da avaliação com LLM como juiz, um teste preliminar com 10 queixas, o modelo treinado "
           "com o conjunto completo recebeu nota média de apenas 0,344. A leitura das justificativas do juiz mostrou "
           "que ele aplicava a penalidade de subtriagem de emergência (−8 pontos) também a queixas claramente "
           "rotineiras. A causa estava na redação do critério: a versão inicial instruía o juiz a aplicar a "
           "penalidade se o caso fosse urgente e o sistema o tivesse encaminhado a uma especialidade de rotina, sem "
           "definir o que caracteriza um caso urgente. Como as dez especialidades da tarefa são todas ambulatoriais, "
           "toda queixa que o juiz considerasse potencialmente grave recebia a penalidade, e o LLaMA 3.1 8B tratava "
           "como potencialmente graves muitas queixas comuns. O critério foi então reescrito para que a penalidade "
           "fosse zero por padrão e somente fosse aplicada quando a queixa descrevesse de forma explícita um sinal de "
           "alerta com risco de vida, como dor no peito, falta de ar intensa ou convulsão. Com essa versão, a nota "
           "do LLaMA 3.1 8B em 100 queixas subiu para 0,951 (0,966 nos 72 casos rotineiros e 0,911 nos 27 de saúde "
           "mental). Uma mudança dessa magnitude mostra o quanto os resultados com LLM como juiz dependem da redação "
           "da rubrica, e por isso a calibração deve ser relatada junto com a nota.")

TXT[69] = ("A Tabela VI mostra as notas dos quatro modelos do piloto com o GLM-5.3 como juiz. A ordem coincide com "
           "a das métricas automáticas: o Qwen3.5-2B obteve a maior nota (0,919), seguido do Gemma 3 4B (0,909). "
           "Saúde mental foi novamente o tema mais difícil para todos os modelos (de 0,73 a 0,84). O tema de casos "
           "urgentes não deve ser interpretado, porque o teste do piloto tem apenas quatro queixas com sinais de "
           "alerta explícitos, e não foi possível atingir a cota de quinze casos urgentes.")

TXT[74] = ("Com base no piloto, os quatro modelos foram treinados novamente com o conjunto de treino completo, agora "
           "com as classes Psicólogo e Psicólogo, Psicanalista fundidas, o que resulta em nove classes e 66.855 "
           "queixas na classe fundida. Todos foram avaliados nas 18.166 queixas do teste completo e, pelo GLM-5.3, "
           "na mesma amostra de 100 queixas. A Tabela VII resume os resultados. O Gemma 3 4B obteve a maior acurácia "
           "(91,35%) e o maior F1 macro (0,901), mas ficou apenas 0,2 ponto percentual e 0,003 acima do Qwen3.5-2B, "
           "que treinou em cerca de um terço do tempo (13 h contra cerca de 40 h). Entre os modelos de cerca de 1 "
           "bilhão de parâmetros, o Qwen3.5-0.8B superou o Gemma 3 1B no F1 macro (0,881 contra 0,863), embora as "
           "acurácias sejam quase iguais. O Gemma 3 1B foi treinado em um notebook com GPU de 8 GB, em 26,6 h, e "
           "ainda assim atingiu 89,1% de acurácia. Em todos os modelos, a perda de validação caiu a cada época, sem "
           "sinal de sobreajuste.")


def zs_frase():
    if len(ZS) < 4:
        return "[[ZERO-SHOT PENDENTE]]"
    q08, g1, q2, g4 = (ZS[k] for k in ["qwen35-0.8b", "gemma3-1b", "qwen35-2b", "gemma3-4b"])
    return ("Os modelos desta seção são os ajustados. Para medir o ganho do ajuste fino também no conjunto "
            "completo, os quatro modelos sem ajuste foram avaliados em zero-shot, com o mesmo prompt de nove "
            "classes. Como a geração sem ajuste é lenta (os checkpoints base do Gemma 3 produzem sempre os 20 tokens "
            "permitidos), essa avaliação usou uma amostra estratificada de 2.000 queixas do teste completo (semente "
            "42), cuja margem de erro é de cerca de ±2 pontos percentuais com 95% de confiança, suficiente para "
            "diferenças da ordem observada. Sem ajuste, a acurácia foi de "
            f"{pct(q08[0])}% no Qwen3.5-0.8B, {pct(q2[0])}% no Qwen3.5-2B, {pct(g1[0])}% no Gemma 3 1B e "
            f"{pct(g4[0])}% no Gemma 3 4B, contra {FTMIN}% a {FTMAX}% dos mesmos modelos ajustados nas mesmas "
            "2.000 queixas (Tabela VII). "
            + ("Como no piloto, os checkpoints base do Gemma 3 quase nunca responderam com o nome de uma "
               "especialidade, o que confirma que o ajuste fino é o que torna esses modelos utilizáveis na tarefa."
               if max(g1[0], g4[0]) < 5 else
               "Mesmo sem pós-treinamento, os checkpoints base do Gemma 3 responderam com nomes de especialidade em "
               "parte das queixas, mas muito abaixo dos modelos ajustados."))


TXT["zs"] = zs_frase()

TXT[77] = ("Acurácia, F1 macro e F1 de Psiquiatra sobre as 18.166 queixas de teste; sem ajuste: acurácia em "
           "zero-shot em uma amostra estratificada de 2.000 queixas do teste; nota do GLM-5.3 em [0, 1] sobre 100 "
           "queixas estratificadas; uma execução por modelo.")

TXT[78] = ("A Tabela VIII mostra o F1 de cada especialidade. A distinção entre Psiquiatra e Psicólogo continua "
           "sendo a maior fonte de erro: ela responde por 47% a 49% dos erros de cada modelo, e nenhum modelo superou "
           "F1 de 0,63 em Psiquiatra. O Gemma 3 1B quase não prevê essa classe e envia 63% das queixas de "
           "Psiquiatra a Psicólogo, a classe majoritária; por isso, sua acurácia fica próxima da do Qwen3.5-0.8B, "
           "mas o F1 macro é menor. A segunda confusão mais frequente, entre Urologista e Ginecologista, atinge de "
           "12% a 13% das queixas de Urologista em todos os modelos. As demais especialidades ficaram com F1 entre "
           "0,85 e 0,98, e Ortopedista - traumatologista e Oftalmologista superaram 0,96 em todos os modelos.")

TXT[82] = ("Com o GLM-5.3 como juiz, as notas dos modelos finais ficaram entre 0,944 e 0,967, e a nota de saúde "
           "mental variou de 0,872 (Gemma 3 1B) a 0,964 (Qwen3.5-2B). Nas 15 queixas da amostra com sinais de alerta "
           "explícitos, os modelos acertaram entre 13 e 15. O próprio juiz, porém, varia tanto quanto os modelos "
           "entre si: as mesmas duas queixas, com a mesma predição correta, receberam notas 1,00 e 0,92 na avaliação "
           "do Qwen3.5-2B e 0,36 e 0,44 na do Gemma 3 4B. Por isso, as notas do juiz foram usadas para compreender os "
           "padrões de erro, e não para ordenar modelos tão próximos; essa ordenação se apoia nas métricas "
           "automáticas sobre as 18.166 queixas. Há três alternativas para reduzir a variação do juiz, que ficam "
           "como trabalho futuro: repetir a avaliação várias vezes e usar a média das notas; usar um painel de juízes "
           "de famílias diferentes e considerar a concordância entre eles; e validar o juiz com a avaliação de "
           "profissionais de saúde em uma amostra das queixas, o que também permitiria medir a concordância entre o "
           "juiz e os especialistas.")

TXT["sonda_h"] = "QUEIXAS QUE CITAM UMA ESPECIALIDADE"
TXT["sonda"] = SONDA_TXT

TXT[84] = ("Para demonstrar que os modelos funcionam sem infraestrutura dedicada, o adaptador LoRA de cada modelo "
           "final foi incorporado aos pesos do modelo base, o resultado foi convertido para o formato GGUF e "
           "disponibilizado em uma página web estática que executa a inferência no próprio navegador, com o "
           "llama.cpp [23] compilado para WebAssembly. Nessa arquitetura, a página e o arquivo do modelo são "
           "baixados uma única vez e ficam armazenados no cache do navegador, e a classificação é calculada pelo "
           "processador ou pela GPU do computador do usuário. O texto da queixa, portanto, não é transmitido pela "
           "rede nem processado por um servidor, o que é relevante para dados de saúde. Nessa etapa surgiu um efeito "
           "inesperado: incorporar o adaptador aos pesos do modelo base em precisão cheia altera o modelo, porque o "
           "treino QLoRA ajustou o adaptador sobre o modelo base quantizado em 4 bits. No Gemma 3 1B, as respostas "
           "obtidas dessa forma coincidiram com as da avaliação em apenas 185 das 200 primeiras queixas de teste. "
           "Quando o adaptador foi incorporado ao modelo base NF4 desquantizado, como no treino, a concordância "
           "subiu para 200 de 200 no Gemma 3 1B, 198 no Qwen3.5-2B, 196 no Gemma 3 4B e 195 no Qwen3.5-0.8B. O Gemma "
           "3 4B foi quantizado em 4 bits (Q4_K_M, cerca de 2,4 GB) para respeitar o limite de memória do navegador, "
           "e os demais usam 8 bits (de 0,8 a 2,0 GB). Com aceleração WebGPU em um computador de mesa, cada "
           "classificação levou de 0,5 a 1,1 s após o primeiro download do modelo. Apenas com o processador, os "
           "modelos maiores ficam consideravelmente mais lentos.")

TXT[86] = ("Os resultados confirmam a hipótese apresentada na Seção I: modelos compactos adaptados com QLoRA em uma "
           "GPU de uso doméstico indicam a especialidade adequada para a grande maioria das queixas escritas em "
           "português brasileiro, sem infraestrutura de grande porte. No teste completo, todos os modelos finais "
           f"superaram 89% de acurácia, contra no máximo {ZMAX}% dos mesmos modelos sem ajuste. Três resultados "
           "merecem destaque. O primeiro é que o volume de dados influenciou mais o desempenho do que o tamanho do "
           "modelo: o mesmo modelo de 0,8 bilhão de parâmetros ganhou 18 pontos percentuais de acurácia ao ser "
           "treinado com o conjunto completo, enquanto passar de 2 para 4,3 bilhões de parâmetros acrescentou apenas "
           "0,2 ponto nos modelos finais. O segundo é que o pós-treinamento do modelo base somente faz diferença antes da "
           "adaptação: os checkpoints base do Gemma 3 não respondiam à tarefa em zero-shot, mas alcançaram os demais "
           "após o ajuste fino. O terceiro é que a maior fonte de erro remanescente está nos rótulos, e não no "
           "modelo. Mesmo após a fusão de Psicólogo e Psicólogo, Psicanalista, as classes Psiquiatra e Psicólogo "
           "continuam com queixas muito semelhantes, e nenhum modelo superou F1 de 0,63 em Psiquiatra. Em relação ao "
           "trabalho mais próximo [8], que relata F1 macro de 0,96 com dez classes, os valores obtidos aqui são "
           "menores, o que é coerente com a construção de rótulos adotada neste trabalho, em que combinações de "
           "especialidades com vocabulário quase idêntico permanecem como classes distintas (Seção II-B).")

TXT[87] = ("Na prática, o Qwen3.5-2B apresenta o melhor equilíbrio entre desempenho e custo: fica a 0,2 ponto do "
           "Gemma 3 4B, treina em cerca de um terço do tempo e usa menos memória na inferência. Entre os modelos "
           "menores, o Qwen3.5-0.8B é preferível ao Gemma 3 1B, por reconhecer melhor os casos de Psiquiatra. "
           "Retomando a motivação, um modelo desse porte poderia sugerir a especialidade já no agendamento, quando um "
           "encaminhamento incorreto ainda pode ser corrigido antes de o paciente entrar em uma fila que, como "
           "mostram [3] e [4], pode durar meses.")

TXT[89] = ("O rótulo é a especialidade do médico que respondeu à pergunta, o que é uma aproximação, e não uma "
           "decisão clínica de triagem. Além disso, o modelo sempre escolhe entre nove especialidades, que cobrem "
           "cerca de 47% das perguntas do MedPT: uma queixa de neurologia, pediatria ou cardiologia, por exemplo, é "
           "encaminhada a uma das nove mesmo assim (Seção V-F). Um uso real exigiria cobrir mais especialidades ou "
           "incluir uma classe para “outras”. Cada configuração foi treinada uma única vez, com uma única semente, e "
           "não foi realizado teste estatístico entre os modelos finais; diferenças pequenas, como os 0,2 ponto entre "
           "o Gemma 3 4B e o Qwen3.5-2B, não são conclusivas. As receitas de treino também não são idênticas (taxa de "
           "aprendizado menor e 87 exemplos descartados no Gemma 3 4B, GPU de 8 GB no Gemma 3 1B), de modo que o "
           "efeito da arquitetura se mistura com o da receita. A linha de base sem ajuste fino no conjunto completo "
           "foi medida em uma amostra de 2.000 queixas, e não no teste inteiro, e os resultados do piloto e do "
           "conjunto completo vêm de testes diferentes, que não devem ser comparados diretamente. A avaliação com LLM "
           "como juiz usa 100 queixas, um único juiz por modelo e nenhuma revisão médica, e o juiz variou entre "
           "execuções. Casos urgentes são raros no MedPT, e por isso ainda não é possível medir com confiança a "
           "segurança do sistema em emergências. Por fim, o sistema sugere uma especialidade: ele não faz "
           "diagnóstico, não avalia gravidade e não é um dispositivo médico.")

TXT[91] = ("Este trabalho mostrou que modelos de linguagem abertos e compactos, ajustados com QLoRA em GPUs de uso "
           "doméstico, indicam a especialidade médica adequada a partir de queixas em texto livre em português "
           "brasileiro, com 89% a 91% de acurácia em 18.166 queixas de teste, e que os quatro modelos são executados "
           "integralmente no navegador. A comparação entre um piloto pequeno e o conjunto completo apontou o volume "
           "de dados como o principal fator limitante. A comparação entre os quatro modelos finais mostrou que um "
           "modelo de 2 bilhões de parâmetros oferece o melhor equilíbrio entre acurácia e custo, praticamente "
           "empatado com um de 4,3 bilhões. Como trabalhos futuros, pretende-se repetir os treinos com outras "
           "sementes e testar a significância das diferenças, medir a linha de base sem ajuste no teste completo, "
           "reduzir a variação do juiz com avaliações repetidas e revisão por profissionais de saúde, ampliar o "
           "número de especialidades, reunir mais queixas urgentes para medir a subtriagem e acrescentar um nível de "
           "gravidade, passando do roteamento de especialidade para a classificação de risco clínico.")

TITULOS = {27: "TABELA II", 39: "TABELA III", 53: "TABELA IV", 62: "TABELA V", 70: "TABELA VI",
           75: "TABELA VII", 79: "TABELA VIII"}

NOVAS_REFS = [
    [("A. Vaswani et al., “Attention is all you need,” in ", False),
     ("Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)", True), (", vol. 30, 2017, pp. 5998–6008.", False)],
    [("S. Yang, J. Kautz, and A. Hatamizadeh, “Gated delta networks: Improving Mamba2 with delta rule,” in ", False),
     ("Proc. Int. Conf. Learn. Represent. (ICLR)", True), (", 2025.", False)],
]

# ============================================================ aplicar
for i, txt in TXT.items():
    if isinstance(i, int):
        set_rich(P[i]._p, txt, manter_primeiros=1 if i in (7, 9) else 0)
for i, txt in TITULOS.items():
    set_rich(P[i]._p, txt)
# o resumo começa com um espaço depois do rótulo
for i in (7, 9):
    r = _runs(P[i]._p)[1]
    r.find(qn("w:t")).text = " " + r.find(qn("w:t")).text

# --- seção II: parágrafo MedPT, síntese e Tabela I
p_medpt = novo_par(P[14]._p, TXT["21b"], P[21]._p)
p_sint_h = novo_par(P[22]._p, TXT["sintese_h"], P[23]._p)
p_sint = novo_par(P[23]._p, TXT["sintese"], p_sint_h)
p_tt1 = novo_par(P[27]._p, "TABELA I", p_sint)
p_tt2 = novo_par(P[28]._p, "Comparação com Trabalhos Relacionados", p_tt1)
tbl = copy.deepcopy(T[6]._tbl)
linhas = tbl.findall(qn("w:tr"))
for tr in linhas[len(TAB_REL):]:
    tbl.remove(tr)
linhas = tbl.findall(qn("w:tr"))
for tr, valores in zip(linhas, TAB_REL):
    for j, (tc, v) in enumerate(zip(tr.findall(qn("w:tc")), valores)):
        set_cel(tc, v, alinhar="left")
larguras(tbl, [1000, 620, 1110, 1290, 780])
p_tt2.addnext(tbl)
p_fn = novo_par(P[29]._p, "PT-BR: português brasileiro; PT-PT: português europeu. Execução local: inferência no equipamento do "
                          "usuário, sem servidor (neste trabalho, no navegador); “não relatada” indica que o trabalho não "
                          "descreve esse tipo de execução.", tbl)

# --- seção III nova (antes de MATERIAIS E MÉTODOS)
num = d.part.numbering_part.element
novo_num = copy.deepcopy(num.find(qn("w:num") + '[@' + qn("w:numId") + '="501"]'))
novo_num.set(qn("w:numId"), "506")
num.append(novo_num)
ancora = p_fn
for tipo, texto in SEC3:
    modelo = {"H1": P[24]._p, "H2F": P[18]._p, "H2C": P[20]._p, "P": P[19]._p}[tipo]
    ancora = novo_par(modelo, texto, ancora)
    if tipo in ("H2F", "H2C"):
        ancora.find(".//" + qn("w:numId")).set(qn("w:val"), "506")

# --- seção IV: parágrafo de abertura e Fig. 1 (fluxograma)
p_intro = novo_par(P[26]._p, TXT["metodo_intro"], P[24]._p)
fig_par = copy.deepcopy(P[58]._p)
fluxo = REPO / "docs/artigo/figuras/fig_fluxo.png"
rid, _ = d.part.get_or_add_image(str(fluxo))
for b in fig_par.iter("{http://schemas.openxmlformats.org/drawingml/2006/main}blip"):
    b.set(qn("r:embed"), rid)
for dp in fig_par.iter("{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}docPr"):
    dp.set("id", "950"); dp.set("name", "Fluxograma"); dp.set("descr", TXT["fluxo_cap"])
for cp in fig_par.iter("{http://schemas.openxmlformats.org/drawingml/2006/picture}cNvPr"):
    cp.set("name", "Fluxograma"); cp.set("descr", TXT["fluxo_cap"])
ajustar_imagem(fig_par, fluxo)
p_intro.addnext(fig_par)
novo_par(P[59]._p, TXT["fluxo_cap"], fig_par)

# --- Fig. 2 (F1 por especialidade): troca a imagem
f1png = REPO / "docs/artigo/figuras/fig_f1_especialidade.png"
d.part.related_parts["rIdArt1"]._blob = f1png.read_bytes()
ajustar_imagem(P[58]._p, f1png)
for dp in P[58]._p.iter("{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}docPr"):
    dp.set("descr", TXT[59][:200])

# --- resultados: zero-shot e sonda
p_zs = novo_par(P[78]._p, TXT["zs"], P[74]._p)
p_sh = novo_par(P[83]._p, TXT["sonda_h"], P[82]._p)
novo_par(P[84]._p, TXT["sonda"], p_sh)

# --- Tabela VII (finais): coluna "Sem ajuste"
tf = T[5]._tbl
grid = tf.find(qn("w:tblGrid"))
gc = copy.deepcopy(grid.findall(qn("w:gridCol"))[1])
grid.findall(qn("w:gridCol"))[0].addnext(gc)
ordem = ["qwen35-0.8b", "gemma3-1b", "qwen35-2b", "gemma3-4b"]
for k, tr in enumerate(tf.findall(qn("w:tr"))):
    tcs = tr.findall(qn("w:tc"))
    novo = copy.deepcopy(tcs[1])
    tcs[0].addnext(novo)
    set_cel(novo, "Sem ajuste" if k == 0 else zs_txt(ordem[k - 1]))
larguras(tf, [1130, 620, 780, 680, 880, 710])

# --- referências novas e renumeração por ordem de citação
refs = [p for p in d.paragraphs if p.style.name == "References"]
ultimo = refs[-1]._p
for partes in NOVAS_REFS:
    el = copy.deepcopy(refs[0]._p)
    for r in _runs(el):
        el.remove(r)
    base = _runs(refs[0]._p)[0].find(qn("w:rPr"))
    for texto, it in partes:
        el.append(_novo_run(base, texto, it=it))
    ultimo.addnext(el)
    ultimo = el
refs = [p._p for p in d.paragraphs if p.style.name == "References"]
ordem_cit = []
body = d.element.body
ref_set = set(refs)
for el in body.iter(W + "p"):
    if el in ref_set:
        continue
    texto = "".join(t.text or "" for t in el.iter(W + "t"))
    for n in re.findall(r"\[(\d+)\]", texto):
        n = int(n)
        if n not in ordem_cit:
            ordem_cit.append(n)
faltando = [n for n in range(1, len(refs) + 1) if n not in ordem_cit]
assert not faltando, f"referências não citadas: {faltando}"
novo_de = {velho: k + 1 for k, velho in enumerate(ordem_cit)}
for el in body.iter(W + "t"):
    if el.getparent().getparent() in ref_set:
        continue
    if el.text and "[" in el.text:
        el.text = re.sub(r"\[(\d+)\]", lambda m: f"[{novo_de[int(m.group(1))]}]", el.text)
pai = refs[0].getparent()
pos = list(pai).index(refs[0])
for r in refs:
    pai.remove(r)
for k, velho in enumerate(ordem_cit):
    pai.insert(pos + k, refs[velho - 1])
print("renumeração:", {v: n for v, n in novo_de.items() if v != n})

d.save(DST)
print("ok", DST, "zero-shot:", {k: round(v[0], 1) for k, v in ZS.items()})
