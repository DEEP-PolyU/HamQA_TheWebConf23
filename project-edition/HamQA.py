"""Train or evaluate the PyTorch port of the public HamQA implementation."""
import argparse
import json
from pathlib import Path
import random


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def parser():
    main = argparse.ArgumentParser(description=__doc__)
    commands = main.add_subparsers(dest="mode", required=True)
    train = commands.add_parser("train", help="Train, select by validation accuracy and optionally evaluate once")
    evaluate = commands.add_parser("evaluate", help="Evaluate a saved run and write JSONL predictions")
    for p in (train, evaluate):
        p.add_argument("--run", type=Path, required=True, help="Run directory (must be new for training)")
        p.add_argument("--device", default="cpu", help="cpu or cuda[:index]")
        p.add_argument("--eval-batch", type=positive, default=8, help="Questions per evaluation batch")
    evaluate.add_argument("--input", type=Path, required=True)
    evaluate.add_argument("--predictions", type=Path, required=True, help="New .jsonl file")
    train.add_argument("--train", type=Path, required=True)
    train.add_argument("--dev", type=Path, required=True)
    test = train.add_mutually_exclusive_group()
    test.add_argument("--test", type=Path)
    test.add_argument("--inhouse-train-ids", type=Path, help="CommonsenseQA training IDs. Remaining training rows become the test set")
    train.add_argument("--encoder", required=True, help="Local BERT/RoBERTa directory or Hugging Face model ID")
    train.add_argument("--local-only", action="store_true", help="Load encoder and tokenizer from disk or local cache only")
    train.add_argument("--epochs", type=positive, default=30)
    train.add_argument("--patience", type=positive, default=10)
    train.add_argument("--unfreeze-epoch", type=int, default=4, help="First epoch with encoder updates, zero-based")
    train.add_argument("--batch-size", type=positive, default=128)
    train.add_argument("--mini-batch", type=positive, default=4)
    train.add_argument("--encoder-lr", type=float, default=1e-5)
    train.add_argument("--decoder-lr", type=float, default=1e-2)
    train.add_argument("--weight-decay", type=float, default=1e-3)
    train.add_argument("--max-grad-norm", type=float, default=1.0, help="0 disables clipping")
    train.add_argument("--optimizer", choices=("radam", "adamw", "adam", "sgd"), default="radam")
    train.add_argument("--schedule", choices=("fixed", "warmup-linear", "warmup-constant"), default="fixed")
    train.add_argument("--warmup", type=int, default=150)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--max-nodes", type=positive, default=32, help="Node limit including context. Values <=32 keep question/answer nodes only")
    train.add_argument("--max-length", type=positive, default=88)
    train.add_argument("-k", type=positive, default=2, help="Message passing steps")
    train.add_argument("--enc-dim", type=positive, default=32)
    train.add_argument("--fc-dim", type=positive, default=512)
    train.add_argument("--fc-layers", type=int, default=0)
    train.add_argument("--dropout", type=float, default=0.0)
    train.add_argument("--amp", action="store_true", help="Enable mixed precision on CUDA")
    return main


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8")


def predict(model, tokenizer, samples, length, batch_size, device, output=None):
    import torch
    from utils.data import collate
    model.eval()
    predictions, correct, labeled = [], 0, 0
    with torch.inference_mode():
        for start in range(0, len(samples), batch_size):
            items = samples[start:start + batch_size]
            inputs, _ = collate(items, tokenizer, length, device)
            logits = model(*inputs)
            if not torch.isfinite(logits).all():
                raise RuntimeError("Non-finite logits")
            for item, scores in zip(items, logits.tolist()):
                best = max(range(len(scores)), key=scores.__getitem__)
                if item["label"] >= 0:
                    labeled += 1
                    correct += int(best == item["label"])
                predictions.append(dict(id=item["qid"], prediction=item["keys"][best],
                                        logits=dict(zip(item["keys"], scores))))
    if output is not None:
        output.parent.mkdir(exist_ok=True, parents=True)
        with output.open("x", encoding="utf-8") as f:
            for row in predictions:
                print(json.dumps(row, ensure_ascii=False), file=f)
    return dict(total=len(samples), labeled=labeled, correct=correct,
                accuracy=correct / labeled if labeled else None)


def input_limit(encoder, tokenizer, requested):
    capacity = encoder.config.max_position_embeddings
    # RoBERTa starts non-padding positions immediately after the padding ID.
    if encoder.config.model_type == "roberta":
        capacity -= encoder.config.pad_token_id + 1
    length = min(requested, tokenizer.model_max_length, capacity)
    if length < 6:
        raise ValueError("The selected encoder cannot fit a question and an answer.")
    return length


def fit(args):
    import math
    import numpy as np
    import torch
    from torch import nn
    from transformers import AutoModel, AutoTokenizer
    from safetensors.torch import save_file
    from modeling.modeling_hamqa import LM_HamQA
    from utils.data import collate, dataset

    if args.run.exists():
        raise FileExistsError(f"Choose a new --run directory: {args.run}")
    if (args.max_nodes < 2 or args.max_length < 6 or args.fc_layers < 0
            or min(args.warmup, args.unfreeze_epoch, args.weight_decay, args.max_grad_norm) < 0
            or not 0 <= args.dropout < 1 or min(args.encoder_lr, args.decoder_lr) <= 0):
        raise ValueError("Check limits on model dimensions, training or learning rates")
    if args.amp and torch.device(args.device).type != "cuda":
        raise ValueError("--amp requires CUDA")
    rng = random.Random(args.seed)
    np.random.seed(args.seed % 2**32)
    torch.manual_seed(args.seed)

    train = dataset(args.train, args.max_nodes)
    dev = dataset(args.dev, args.max_nodes)
    test = []
    if args.inhouse_train_ids:
        ids = set(args.inhouse_train_ids.read_text(encoding="utf-8").split())
        if not ids or not ids < {e["qid"] for e in train}:
            raise ValueError("In-house training IDs must select a nonempty proper subset of training questions")
        test = [e for e in train if e["qid"] not in ids]
        train = [e for e in train if e["qid"] in ids]
    elif args.test:
        test = dataset(args.test, args.max_nodes, require_labels=False)

    tokenizer = AutoTokenizer.from_pretrained(args.encoder, local_files_only=args.local_only, trust_remote_code=False)
    encoder = AutoModel.from_pretrained(args.encoder, local_files_only=args.local_only,
                                        trust_remote_code=False, use_safetensors=True)
    config = dict(k=args.k, enc_dim=args.enc_dim, fc_dim=args.fc_dim, fc_layers=args.fc_layers,
                  dropout=args.dropout)
    model = LM_HamQA(encoder, **config).to(args.device)
    args.max_length = input_limit(encoder, tokenizer, args.max_length)
    args.run.mkdir(parents=True)
    write_json(args.run / "run.json", dict(args=vars(args), decoder=config,
               commit=getattr(encoder.config, "_commit_hash", None),
               sizes={"train": len(train), "dev": len(dev), "test": len(test)}))

    groups = []
    for module, lr in [(model.encoder, args.encoder_lr), (model.decoder, args.decoder_lr)]:
        for decay in (True, False):
            params = [p for name, p in module.named_parameters()
                      if (not name.endswith(("bias", "LayerNorm.weight"))) == decay]
            if params:
                groups.append(dict(params=params, lr=lr, weight_decay=args.weight_decay if decay else 0.0))
    optimizer_cls = {"radam": torch.optim.RAdam, "adamw": torch.optim.AdamW,
                     "sgd": torch.optim.SGD, "adam": torch.optim.Adam}[args.optimizer]
    optimizer = optimizer_cls(groups)
    total_steps = math.ceil(len(train) / args.batch_size) * args.epochs

    def schedule(step):
        if args.schedule == "fixed":
            return 1.0
        if step < args.warmup:
            return step / args.warmup
        if args.schedule == "warmup-linear":
            return max(0.0, (total_steps - step) / max(1, total_steps - args.warmup))
        return 1.0

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
    best = -1
    best_epoch = 0
    for epoch in range(args.epochs):
        model.train()
        model.encoder.requires_grad_(epoch >= args.unfreeze_epoch)
        rng.shuffle(train)
        total_loss = 0.0
        for start in range(0, len(train), args.batch_size):
            batch = train[start:start + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            for i in range(0, len(batch), args.mini_batch):
                mini = batch[i:i + args.mini_batch]
                inputs, labels = collate(mini, tokenizer, args.max_length, args.device)
                with torch.amp.autocast("cuda", enabled=args.amp):
                    scores = model(*inputs)
                    loss = nn.functional.cross_entropy(scores, labels, reduction="sum") / len(batch)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training loss")
                scaler.scale(loss).backward()
                total_loss += loss.item() * len(batch)
            if args.max_grad_norm > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                scheduler.step()
        dev_result = predict(model, tokenizer, dev, args.max_length, args.eval_batch, args.device)
        record = dict(epoch=epoch, train_loss=total_loss / len(train), dev=dev_result)
        with (args.run / "history.jsonl").open("a", encoding="utf-8") as f:
            print(json.dumps(record), file=f)
        print(json.dumps(record), flush=True)
        if dev_result["accuracy"] > best:
            best, best_epoch = dev_result["accuracy"], epoch
            model.encoder.save_pretrained(args.run / "encoder")
            tokenizer.save_pretrained(args.run / "encoder")
            save_file(model.decoder.state_dict(), args.run / "decoder.safetensors")
            write_json(args.run / "best.json", record)
        if epoch >= args.unfreeze_epoch and epoch - best_epoch >= args.patience:
            break

    if test:
        # Release optimizer state before loading the validation-selected model.
        del groups, params, module, encoder, scheduler, optimizer, model, tokenizer, loss, scores
        return evaluate(args.run, test, args.run / "test.jsonl", args.device, args.eval_batch)
    return dict(best_epoch=best_epoch, dev_accuracy=best)


def evaluate(run, test, output, device, batch_size):
    from transformers import AutoModel, AutoTokenizer
    from safetensors.torch import load_file
    from modeling.modeling_hamqa import LM_HamQA
    from utils.data import dataset
    settings = json.loads((run / "run.json").read_text(encoding="utf-8"))
    if isinstance(test, Path):
        test = dataset(test, settings["args"]["max_nodes"], require_labels=False)
    encoder = AutoModel.from_pretrained(run / "encoder", local_files_only=True,
                                        trust_remote_code=False, use_safetensors=True)
    tokenizer = AutoTokenizer.from_pretrained(run / "encoder", local_files_only=True, trust_remote_code=False)
    model = LM_HamQA(encoder, **settings["decoder"])
    model.decoder.load_state_dict(load_file(run / "decoder.safetensors"))
    model.to(device)
    length = input_limit(encoder, tokenizer, settings["args"]["max_length"])
    return predict(model, tokenizer, test, length, batch_size, device, output)


def main(argv=None):
    args = parser().parse_args(argv)
    if args.mode == "train":
        result = fit(args)
    else:
        result = evaluate(args.run, args.input, args.predictions, args.device, args.eval_batch)
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    main()
