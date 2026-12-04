"""Gera as figuras novas do artigo (correções da banca).

* fig_fluxo.png: fluxograma do método.
* fig_f1_especialidade.png: F1 por especialidade do Qwen3.5-0.8B (10 classes),
  piloto x conjunto completo, lido dos relatórios de classificação.

Uso: python docs/artigo/figuras/gerar_figuras.py
"""

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

RAIZ = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8, "mathtext.fontset": "stix"})
LARG = 3.35  # largura de uma coluna da IEEE Access, em polegadas


def f1_do_relatorio(caminho: Path) -> dict[str, float]:
    f1 = {}
    for linha in caminho.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\s*(.+?)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s*$", linha)
        if m and not m.group(1).endswith(("avg", "accuracy")):
            f1[m.group(1)] = float(m.group(4))
    return f1


def fig_f1() -> None:
    piloto = f1_do_relatorio(RAIZ / "results/v1/evaluation/report_finetuned.txt")
    completo = f1_do_relatorio(RAIZ / "results/evaluation/report_finetuned.txt")
    classes = sorted(completo, key=lambda c: (completo[c], piloto[c]))
    curto = {"Ortopedista - traumatologista": "Ortopedista"}
    fig, ax = plt.subplots(figsize=(LARG, 3.3), dpi=300)
    y = range(len(classes))
    h = 0.4
    ax.barh([i + h / 2 for i in y], [completo[c] for c in classes], h, color="#404040",
            edgecolor="black", linewidth=0.5, label="Conjunto completo (200 queixas)")
    ax.barh([i - h / 2 for i in y], [piloto[c] for c in classes], h, color="#bfbfbf",
            edgecolor="black", linewidth=0.5, label="Piloto (500 queixas balanceadas)")
    for i, c in enumerate(classes):
        ax.text(completo[c] + 0.01, i + h / 2, f"{completo[c]:.2f}".replace(".", ","), va="center", fontsize=6)
        ax.text(piloto[c] + 0.01, i - h / 2, f"{piloto[c]:.2f}".replace(".", ","), va="center", fontsize=6)
    ax.set_yticks(list(y), [curto.get(c, c) for c in classes])
    ax.set_xlim(0, 1.12)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0], ["0,0", "0,2", "0,4", "0,6", "0,8", "1,0"])
    ax.set_xlabel("F1 por especialidade")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=1, frameon=False, fontsize=7)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_f1_especialidade.png")
    plt.close(fig)


def fig_fluxo() -> None:
    passos = [
        ("Corpus MedPT", "384.095 pares pergunta–resposta; 1.278 rótulos de especialidade"),
        ("Seleção das classes", "10 especialidades mais frequentes: 181.652 queixas (47,3%)"),
        ("Divisão estratificada 80/10/10", "Completo: 145.321 / 18.165 / 18.166\nPiloto balanceado: 4.000 / 500 / 500"),
        ("Formatação em diálogo", "sistema: instrução e lista de rótulos; usuário: queixa;\nassistente: nome da especialidade"),
        ("Ajuste fino QLoRA", "modelo base NF4 congelado + adaptadores LoRA (r = 16)\n"
                              "Etapa 1: Qwen3.5-0.8B, piloto e completo (10 classes)\n"
                              "Etapa 2: quatro modelos no piloto (10 classes)\n"
                              "Etapa 3: quatro modelos no completo (9 classes)"),
        ("Avaliação", "acurácia e F1 macro: ajustado × sem ajuste (zero-shot)\nLLM juiz com rubrica: 100 queixas estratificadas"),
        ("Implantação", "fusão do adaptador, conversão GGUF e\ninferência no navegador (llama.cpp em WebAssembly)"),
    ]
    alturas = [0.36, 0.36, 0.5, 0.5, 0.7, 0.5, 0.5]
    gap = 0.17
    total = sum(alturas) + gap * (len(alturas) - 1) + 0.04
    fig = plt.figure(figsize=(LARG, total), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, LARG)
    ax.set_ylim(0, total)
    ax.axis("off")
    topo = total - 0.02
    x0, w = 0.06, LARG - 0.12
    for k, ((titulo, corpo), hgt) in enumerate(zip(passos, alturas)):
        base = topo - hgt
        destaque = titulo in ("Ajuste fino QLoRA", "Avaliação")
        ax.add_patch(FancyBboxPatch((x0, base), w, hgt, boxstyle="round,pad=0,rounding_size=0.05",
                                    facecolor="#e6e6e6" if destaque else "white", edgecolor="black", linewidth=0.6))
        ax.text(LARG / 2, topo - 0.06, titulo, ha="center", va="top", fontsize=8, fontweight="bold")
        ax.text(LARG / 2, topo - 0.2, corpo, ha="center", va="top", fontsize=6.8, linespacing=1.25)
        if k < len(passos) - 1:
            ax.add_patch(FancyArrowPatch((LARG / 2, base), (LARG / 2, base - gap), arrowstyle="-|>",
                                         mutation_scale=7, linewidth=0.7, color="black"))
        topo = base - gap
    fig.savefig(OUT / "fig_fluxo.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_f1()
    fig_fluxo()
    print("ok", OUT)
