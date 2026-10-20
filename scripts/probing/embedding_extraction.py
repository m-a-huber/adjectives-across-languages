import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
import transformers
from tqdm import tqdm
from transformers import AutoModel, PreTrainedTokenizerFast

from config import PROBING_OUT_DIR
from scripts.model_training.modernbert_training import (
    FINAL_MODEL_FILE,
    MAX_LENGTH,
    get_model_dir,
)
from scripts.probing.probe_loading import (
    ProbeSentence,
    check_binning_config,
    is_admissible,
    load_probe_sections,
    tracked_tags,
)
from scripts.utils.tokenizer_creation import SPECIAL_TOKENS

EMBEDDINGS_FILE = "embeddings.npy"
METADATA_FILE = "metadata.parquet"
CENTERING_FILE = "centering.npz"
# Written last; its presence marks a complete extraction
INFO_FILE = "extraction_info.json"
OUTPUT_FILES = (EMBEDDINGS_FILE, METADATA_FILE, CENTERING_FILE, INFO_FILE)


def get_embedding_dir(
    lang: str,
    corpus_size: int,
    min_freq: int,
    num_epochs: int,
    seed: int,
    epoch: int,
) -> Path:
    seed_dir = Path(
        f"{PROBING_OUT_DIR}/{lang}/embeddings_{lang}_{corpus_size:_}_min_freq_"
        f"{min_freq}_epochs_{num_epochs}/seed_{seed}"
    )
    return seed_dir if epoch == num_epochs else seed_dir / f"epoch_{epoch}"


@dataclass
class _Target:
    row: int
    sentence_index: int
    position: int


def _select_sentences_and_targets(
    sentences: list[ProbeSentence],
    vocab: set[str],
    tags: tuple[str, ...],
) -> tuple[list[ProbeSentence], list[_Target]]:
    """Admissible sentences, and their in-vocabulary tokens with a tracked
    tag, numbered in sentence order and then position order.
    """
    admissible = [
        sentence
        for sentence in sentences
        if is_admissible(sentence=sentence, train_vocab=vocab)
    ]
    targets = [
        _Target(row=-1, sentence_index=i, position=position)
        for i, sentence in enumerate(admissible)
        for position, (form, tag) in enumerate(
            zip(sentence.forms, sentence.tags)
        )
        if tag in tags and form in vocab
    ]
    for row, target in enumerate(targets):
        target.row = row
    return admissible, targets


def _metadata_frame(
    sentences: list[ProbeSentence],
    targets: list[_Target],
) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "row": [t.row for t in targets],
            "sentence_id": [
                sentences[t.sentence_index].sentence_id for t in targets
            ],
            # 0-based word index in the sentence ([CLS] not counted)
            "position": [t.position for t in targets],
            # Exact vocabulary string
            "form": [
                sentences[t.sentence_index].forms[t.position] for t in targets
            ],
            "tag": [
                sentences[t.sentence_index].tags[t.position] for t in targets
            ],
        },
        schema={
            "row": pl.Int64,
            "sentence_id": pl.String,
            "position": pl.Int64,
            "form": pl.String,
            "tag": pl.String,
        },
    )


def _load_model(
    checkpoint_dir: Path,
    attn_implementation: str,
    device: torch.device,
):
    model = AutoModel.from_pretrained(
        checkpoint_dir, attn_implementation=attn_implementation
    )
    return model.to(device).eval()


def extract_embeddings(
    lang: str,
    corpus_size: int,
    min_freq: int,
    num_epochs: int,
    seed: int,
    epoch: int | None,
    attn_implementation: str,
    batch_size: int,
    overwrite: bool,
    verbose: bool,
) -> None:
    epoch = num_epochs if epoch is None else epoch
    check_binning_config(lang)
    target_tags = tracked_tags(lang)
    model_dir = get_model_dir(
        lang=lang,
        corpus_size=corpus_size,
        min_freq=min_freq,
        num_epochs=num_epochs,
        seed=seed,
    )
    checkpoint_dir = (
        model_dir if epoch == num_epochs else model_dir / f"epoch_{epoch}"
    )
    if not (checkpoint_dir / FINAL_MODEL_FILE).exists():
        raise FileNotFoundError(
            f"No trained model at {checkpoint_dir} (intermediate models "
            "exist only for the robustness-check seed and epochs)"
        )
    out_dir = get_embedding_dir(
        lang=lang,
        corpus_size=corpus_size,
        min_freq=min_freq,
        num_epochs=num_epochs,
        seed=seed,
        epoch=epoch,
    )
    if (out_dir / INFO_FILE).exists() and not overwrite:
        if verbose:
            tqdm.write(f"Found embeddings at {out_dir}; not overwriting")
        return
    if attn_implementation == "flash_attention_2" and not (
        torch.cuda.is_available()
    ):
        raise RuntimeError("flash_attention_2 requires a CUDA GPU")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = PreTrainedTokenizerFast.from_pretrained(checkpoint_dir)
    vocab_ids = tokenizer.get_vocab()
    vocab = set(vocab_ids) - set(SPECIAL_TOKENS)
    sections = load_probe_sections(
        lang=lang,
        backend=tokenizer.backend_tokenizer,
        verbose=verbose,
    )
    all_sentences = [s for section in sections.values() for s in section]
    sentences, targets = _select_sentences_and_targets(
        sentences=all_sentences,
        vocab=vocab,
        tags=tuple(target_tags),
    )
    max_words = max(len(sentence.forms) for sentence in sentences)
    if max_words + 2 > MAX_LENGTH:
        raise ValueError(
            f"Longest admissible sentence has {max_words} words, more than "
            f"the model's maximum length of {MAX_LENGTH} tokens allows"
        )
    if verbose:
        tqdm.write(
            f"{len(sentences):_} of {len(all_sentences):_} sentences "
            f"admissible; {len(targets):_} target tokens"
        )

    model = _load_model(
        checkpoint_dir=checkpoint_dir,
        attn_implementation=attn_implementation,
        device=device,
    )
    num_layers = model.config.num_hidden_layers + 1
    hidden_size = model.config.hidden_size

    out_dir.mkdir(parents=True, exist_ok=True)
    for name in OUTPUT_FILES:
        (out_dir / name).unlink(missing_ok=True)
    tmp_embeddings_path = out_dir / f"{EMBEDDINGS_FILE}.tmp"
    try:
        embeddings = np.lib.format.open_memmap(
            tmp_embeddings_path,
            mode="w+",
            dtype=np.float16,
            shape=(num_layers, len(targets), hidden_size),
        )
        # Running sums over all in-vocabulary word tokens, for centering
        layer_sum = torch.zeros(
            num_layers, hidden_size, dtype=torch.float64, device=device
        )
        layer_sum_sq = torch.zeros_like(layer_sum)
        token_count = 0

        targets_by_sentence: dict[int, list[_Target]] = {}
        for target in targets:
            targets_by_sentence.setdefault(target.sentence_index, []).append(
                target
            )
        # Batching by length only affects speed; outputs are written by row
        order = sorted(
            range(len(sentences)), key=lambda i: len(sentences[i].forms)
        )
        unk_id = tokenizer.unk_token_id
        for start in tqdm(
            range(0, len(order), batch_size),
            desc="Extracting embeddings",
            unit=" batches",
            disable=not verbose,
        ):
            batch = order[start : start + batch_size]
            seq_len = max(len(sentences[i].forms) for i in batch) + 2
            input_ids = torch.full(
                (len(batch), seq_len), tokenizer.pad_token_id
            )
            attention_mask = torch.zeros(len(batch), seq_len, dtype=torch.long)
            # In-vocabulary word positions ([CLS], [SEP], [PAD], [UNK] out)
            word_mask = torch.zeros(len(batch), seq_len, dtype=torch.bool)
            for b, i in enumerate(batch):
                ids = [
                    vocab_ids.get(form, unk_id) for form in sentences[i].forms
                ]
                n = len(ids)
                input_ids[b, : n + 2] = torch.tensor(
                    [tokenizer.cls_token_id, *ids, tokenizer.sep_token_id]
                )
                attention_mask[b, : n + 2] = 1
                word_mask[b, 1 : n + 1] = torch.tensor(ids) != unk_id
            with (
                torch.no_grad(),
                torch.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=device.type == "cuda",
                ),
            ):
                outputs = model(
                    input_ids=input_ids.to(device),
                    attention_mask=attention_mask.to(device),
                    output_hidden_states=True,
                )
            # (layers, batch, seq_len, hidden): layer 0 = embedding output,
            # last = residual stream before the final LayerNorm
            hidden = torch.stack(outputs.hidden_states).float()
            if hidden.shape[0] != num_layers:
                raise RuntimeError(
                    f"Expected {num_layers} hidden states, got "
                    f"{hidden.shape[0]}"
                )
            words = hidden[:, word_mask.to(device)].double()
            layer_sum += words.sum(dim=1)
            layer_sum_sq += (words**2).sum(dim=1)
            token_count += words.shape[1]

            batch_targets = [
                (b, target)
                for b, i in enumerate(batch)
                for target in targets_by_sentence.get(i, [])
            ]
            if batch_targets:
                b_index = torch.tensor([b for b, _ in batch_targets])
                # +1 for [CLS]
                p_index = torch.tensor(
                    [t.position + 1 for _, t in batch_targets]
                )
                rows = np.array([t.row for _, t in batch_targets])
                values = hidden[:, b_index, p_index].cpu().numpy()
                values16 = values.astype(np.float16)
                if not np.isfinite(values16).all():
                    raise RuntimeError(
                        "Embedding values overflow float16 storage"
                    )
                embeddings[:, rows] = values16
        embeddings.flush()
        del embeddings
        tmp_embeddings_path.rename(out_dir / EMBEDDINGS_FILE)
    except BaseException:
        tmp_embeddings_path.unlink(missing_ok=True)
        raise

    mean = layer_sum / token_count
    variance = (layer_sum_sq / token_count - mean**2).clamp(min=0.0)
    np.savez(
        out_dir / CENTERING_FILE,
        mean=mean.cpu().numpy(),
        var=variance.cpu().numpy(),
        count=np.array(token_count),
    )
    _metadata_frame(sentences=sentences, targets=targets).write_parquet(
        out_dir / METADATA_FILE
    )
    info = {
        "language": lang,
        "seed": seed,
        "epoch": epoch,
        "checkpoint": str(checkpoint_dir),
        "attn_implementation": attn_implementation,
        "autocast_dtype": "bfloat16" if device.type == "cuda" else None,
        "stored_dtype": "float16",
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "sentence_count": len(all_sentences),
        "admissible_sentence_count": len(sentences),
        "centering_token_count": token_count,
        "target_count": len(targets),
        "extraction_tags": sorted(target_tags),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
    }
    with open(out_dir / INFO_FILE, "w", encoding="utf-8") as f_out:
        json.dump(info, f_out, indent=2)
    if verbose:
        tqdm.write(f"Saved embeddings to {out_dir}")
