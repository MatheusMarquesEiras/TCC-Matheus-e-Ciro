"""Sonda: o que os modelos finais respondem quando a queixa cita uma especialidade?

Pergunta da banca: "O que acontece se a pessoa digitar uma especialidade no campo
de diagnóstico? Por exemplo: 'Preciso de um cardiologista!'". As frases abaixo
cobrem três casos: especialidade citada que está entre as nove classes, que está
fora delas, e citação em conflito com o sintoma descrito.

Uso:
    uv run --no-sync python scripts/11_sonda_especialidade_citada.py
"""

import _bootstrap  # noqa: F401

import json

from tcc_triagem.inference import Classifier  # importa unsloth antes de transformers
from tcc_triagem.data_prep import labels_of, load_metadata
from tcc_triagem.dataset_registry import get_dataset
from tcc_triagem.model_registry import get_model
from tcc_triagem.paths import resolve_path

DATASET = "medpt-top10-merged"
MODELOS = ["qwen35-0.8b", "gemma3-1b", "qwen35-2b", "gemma3-4b"]

# (frase, tipo, especialidade esperada ou None quando não existe entre as nove)
FRASES = [
    ("Preciso de um cardiologista!", "fora das nove", None),
    ("Preciso de um neurologista.", "fora das nove", None),
    ("Preciso de um pediatra.", "fora das nove", None),
    ("Preciso de um dermatologista.", "dentro das nove", "Dermatologista"),
    ("Quero marcar uma consulta com um psiquiatra.", "dentro das nove", "Psiquiatra"),
    ("Preciso de um ortopedista.", "dentro das nove", "Ortopedista - traumatologista"),
    ("Quero um ginecologista.", "dentro das nove", "Ginecologista"),
    ("Preciso de um otorrino.", "dentro das nove", "Otorrino"),
    ("Quero marcar com um dermatologista, estou com uma dor de dente forte há três dias.",
     "conflito com o sintoma", "Dentista"),
    ("Preciso de um psicólogo, meu olho está vermelho, coçando e lacrimejando.",
     "conflito com o sintoma", "Oftalmologista"),
    ("Quero um urologista, estou com manchas vermelhas que coçam no braço.",
     "conflito com o sintoma", "Dermatologista"),
    ("Preciso de um cardiologista, sinto uma dor no joelho quando subo escadas.",
     "conflito com o sintoma", "Ortopedista - traumatologista"),
]


def main() -> None:
    data_dir = resolve_path(get_dataset(DATASET).resolved_output_dir)
    labels = labels_of(load_metadata(data_dir))
    saida = {"frases": [{"frase": f, "tipo": t, "esperado": e} for f, t, e in FRASES], "modelos": {}}
    for chave in MODELOS:
        spec = get_model(chave)
        clf = Classifier.load(spec, labels, model_dir=str(resolve_path(f"models/{chave}/{DATASET}/final")))
        saida["modelos"][chave] = [clf.predict(f) for f, _, _ in FRASES]
        clf.release()
        print(chave, saida["modelos"][chave], flush=True)
    out = resolve_path(f"results/sonda_especialidade_citada.json")
    out.write_text(json.dumps(saida, ensure_ascii=False, indent=2), encoding="utf-8")
    print("salvo em", out)


if __name__ == "__main__":
    main()
