"""Linha de base zero-shot no conjunto de teste completo (9 classes).

O script 03 classifica uma queixa por vez, o que levaria horas por modelo nas
18.166 queixas. Aqui a geração é feita em lotes (padding à esquerda, decodificação
gulosa, até 20 tokens), com o mesmo prompt, o mesmo chat template e o mesmo
casamento de rótulos do script 03. A comparação de paridade (--paridade N) roda
as N primeiras queixas também no caminho do script 03 e conta as divergências.

Retomável: as predições vão para ``partial_zeroshot_lote.jsonl`` a cada lote.

Uso:
    uv run --no-sync python scripts/10_zeroshot_completo.py --model qwen35-0.8b
    uv run --no-sync python scripts/10_zeroshot_completo.py --model qwen35-0.8b --paridade 200
"""

import _bootstrap  # noqa: F401

import argparse
import json
import time

from tcc_triagem.modeling import apply_chat_template, load_model, text_tokenizer  # unsloth antes

import torch

from tcc_triagem.data_prep import label_of, labels_of, load_metadata, load_split, question_of
from tcc_triagem.dataset_registry import get_dataset
from tcc_triagem.evaluation.metrics import compute_metrics, save_classification_report
from tcc_triagem.inference import MAX_NEW_TOKENS
from tcc_triagem.model_registry import MODELS, get_model
from tcc_triagem.paths import resolve_path
from tcc_triagem.prompting import build_inference_messages, match_label


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--dataset", default="medpt-top10-merged")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max_test", type=int, default=None)
    ap.add_argument("--amostra", type=int, default=None,
                    help="Amostra estratificada por especialidade (semente 42) do teste completo")
    ap.add_argument("--paridade", type=int, default=0,
                    help="Compara as N primeiras predições com o caminho unitário do script 03")
    args = ap.parse_args()

    spec = get_model(args.model)
    data_dir = resolve_path(get_dataset(args.dataset).resolved_output_dir)
    out = resolve_path(f"results/{spec.key}/{args.dataset}/zeroshot_completo" + ("_amostra" + str(args.amostra) if args.amostra else ""))
    out.mkdir(parents=True, exist_ok=True)

    labels = labels_of(load_metadata(data_dir))
    test = load_split(data_dir, "test")
    indices = list(range(len(test)))
    if args.amostra:
        from sklearn.model_selection import train_test_split
        indices, _ = train_test_split(indices, train_size=args.amostra, random_state=42,
                                      stratify=[label_of(x) for x in test])
        indices = sorted(indices)
        sufixo = f"_amostra{args.amostra}"
    else:
        sufixo = ""
    if args.max_test:
        indices = indices[: args.max_test]
    test = [test[i] for i in indices]
    y_true = [label_of(x) for x in test]

    model, tokenizer = load_model(spec, model_dir=None, for_inference=True)
    tok = text_tokenizer(tokenizer)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    prompts = [
        apply_chat_template(tokenizer, build_inference_messages(question_of(x), labels), spec,
                            add_generation_prompt=True)
        for x in test
    ]

    @torch.inference_mode()
    def gerar(textos: list[str]) -> list[str]:
        enc = tok(textos, return_tensors="pt", padding=True).to(model.device)  # como no script 03
        saida = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                               pad_token_id=tok.pad_token_id)
        return [tok.decode(s[enc["input_ids"].shape[1]:], skip_special_tokens=True) for s in saida]

    partial = out / "partial_zeroshot_lote.jsonl"
    preds: dict[int, dict] = {}
    if partial.exists():
        for linha in partial.read_text(encoding="utf-8").splitlines():
            r = json.loads(linha)
            preds[r["i"]] = r
        print(f"Retomando: {len(preds)}/{len(test)} já feitas.")

    ordem = sorted((i for i in range(len(test)) if i not in preds), key=lambda i: len(prompts[i]))
    t0 = time.time()
    with open(partial, "a", encoding="utf-8") as f:
        for k in range(0, len(ordem), args.batch):
            idx = ordem[k:k + args.batch]
            for i, bruto in zip(idx, gerar([prompts[i] for i in idx])):
                preds[i] = {"i": i, "bruto": bruto, "pred": match_label(bruto, labels)}
                f.write(json.dumps(preds[i], ensure_ascii=False) + "\n")
            f.flush()
            if (k // args.batch) % 20 == 0:
                feito = len(preds)
                print(f"  {feito}/{len(test)}  {time.time() - t0:.0f}s", flush=True)

    y_pred = [preds[i]["pred"] for i in range(len(test))]
    m = compute_metrics(y_true, y_pred, labels)
    nenhum = sum(1 for i in range(len(test)) if match_label(preds[i]["bruto"], labels) not in labels)
    # Modelo ajustado nas mesmas queixas, a partir das predições do teste completo.
    ajustado = None
    arq = resolve_path(f"results/{spec.key}/{args.dataset}/evaluation/finetuned_predictions.json")
    if arq.exists():
        todas = json.load(open(arq, encoding="utf-8"))
        ft = [todas[i] for i in indices]
        ajustado = compute_metrics(y_true, ft, labels)
    payload = {
        "model_key": spec.key, "model_hf_id": spec.hf_id, "dataset": args.dataset,
        "n_test": len(test), "setup": "zeroshot", "batch": args.batch,
        "tempo_s": round(time.time() - t0, 1), "metrics": m, "indices_teste": indices,
        "ajustado_mesmas_queixas": ajustado,
        "respostas_sem_rotulo_valido": nenhum,
    }

    if args.paridade:
        from tcc_triagem.inference import Classifier
        tok.padding_side = "right"
        clf = Classifier(model, tokenizer, spec, labels)
        n = min(args.paridade, len(test))
        unit = [clf.predict(question_of(test[i])) for i in range(n)]
        dif = [i for i in range(n) if unit[i] != y_pred[i]]
        payload["paridade"] = {"n": n, "divergencias": len(dif), "indices": dif[:50]}
        print(f"Paridade lote x unitário: {n - len(dif)}/{n} iguais")

    (out / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    json.dump([preds[i]["bruto"] for i in range(len(test))],
              open(out / "respostas_brutas.json", "w", encoding="utf-8"), ensure_ascii=False)
    save_classification_report(y_true, y_pred, labels, out / "report_zeroshot.txt",
                               header=f"Modelo: {spec.label} ({spec.hf_id})\nSetup: zeroshot (teste completo)")
    if not args.max_test:
        partial.unlink(missing_ok=True)
    print(f"Acurácia {m['accuracy']:.4f}  F1 macro {m['f1_macro']:.4f}  -> {out}")


if __name__ == "__main__":
    main()
