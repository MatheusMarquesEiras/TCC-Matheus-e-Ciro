"""Reavalia o primeiro modelo completo (Qwen3.5-0.8B, 10 classes) guardando o texto cru.

Objetivo: verificar se o F1 zero de "Psicólogo, Psicanalista" veio do modelo ou do
casamento de strings antigo (``match_specialty`` do script 03 de maio/junho de 2026),
que testava os rótulos na ordem do metadata.json: "Psicólogo" vinha antes de
"Psicólogo, Psicanalista" e capturava qualquer geração que não fosse idêntica ao rótulo.

Uso:
    uv run --no-sync python scripts/09_reavaliar_psicanalista.py --max_test 200
"""
import _bootstrap  # noqa: F401

import argparse
import collections
import json
from pathlib import Path

from tcc_triagem.inference import Classifier, MAX_NEW_TOKENS
from tcc_triagem.modeling import apply_chat_template, text_tokenizer
from tcc_triagem.model_registry import get_model
from tcc_triagem.prompting import build_inference_messages, match_label
from tcc_triagem.paths import resolve_path

import torch
from sklearn.metrics import classification_report, accuracy_score, f1_score


def match_specialty_antigo(generated: str, specialties: list[str]) -> str:
    """Cópia fiel da função usada na avaliação de maio/junho de 2026."""
    gen_lower = generated.strip().lower()
    for spec in specialties:
        if spec.lower() == gen_lower:
            return spec
    for spec in specialties:
        if spec.lower() in gen_lower or gen_lower in spec.lower():
            return spec
    return generated.strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/top10")
    ap.add_argument("--model_dir", default="models/qwen35-medpt-top10/final")
    ap.add_argument("--max_test", type=int, default=200)
    ap.add_argument("--out", default="results/qwen35-0.8b/medpt-top10/reavaliacao_psicanalista")
    args = ap.parse_args()

    data = resolve_path(args.data_dir)
    meta = json.load(open(data / "metadata.json", encoding="utf-8"))
    labels = meta["specialties"]
    test = json.load(open(data / "test.json", encoding="utf-8"))[: args.max_test]

    spec = get_model("qwen35-0.8b")
    clf = Classifier.load(spec, labels, model_dir=str(resolve_path(args.model_dir)))
    tok = text_tokenizer(clf.tokenizer)

    rows = []
    for i, ex in enumerate(test):
        q = ex["messages"][1]["content"]
        gold = ex["messages"][2]["content"]
        msgs = build_inference_messages(q, labels)
        text = apply_chat_template(clf.tokenizer, msgs, spec, add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt").to(clf.model.device)
        with torch.inference_mode():
            out = clf.model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                     pad_token_id=tok.eos_token_id)
        raw = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        rows.append({"i": i, "gold": gold, "raw": raw,
                     "antigo": match_specialty_antigo(raw, labels),
                     "novo": match_label(raw, labels)})
        if (i + 1) % 20 == 0:
            print(f"{i + 1}/{len(test)}", flush=True)

    outdir = resolve_path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(outdir / "predicoes_com_texto_cru.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    y = [r["gold"] for r in rows]
    lines = []
    for key in ("antigo", "novo"):
        p = [r[key] for r in rows]
        lines.append(f"=== casamento {key}: acurácia {accuracy_score(y, p):.4f} | "
                     f"F1 macro {f1_score(y, p, labels=labels, average='macro', zero_division=0):.4f}")
        lines.append(classification_report(y, p, labels=labels, zero_division=0))
    psi = [r for r in rows if r["gold"] == "Psicólogo, Psicanalista"]
    lines.append(f"Queixas de 'Psicólogo, Psicanalista': {len(psi)}")
    lines.append("Texto cru gerado para elas: " + json.dumps(
        collections.Counter(r["raw"] for r in psi).most_common(), ensure_ascii=False))
    lines.append("Gerações com 'psicanal' no texto cru: "
                 f"{sum('psicanal' in r['raw'].lower() for r in rows)}")
    txt = "\n".join(lines)
    open(outdir / "relatorio.txt", "w", encoding="utf-8").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
