import os
import shutil
from pathlib import Path

import torch
from datasets import Dataset, DatasetDict, load_dataset
from tqdm import tqdm
from transformers import (
    DataCollatorForLanguageModeling,
    ModernBertConfig,
    ModernBertForMaskedLM,
    PreTrainedTokenizerFast,
    Trainer,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
    set_seed,
)
from transformers.modeling_outputs import MaskedLMOutput
from transformers.models.modernbert.modeling_modernbert import (
    _unpad_modernbert_input,  # ruff: ignore[import-private-name]
)

from config import (
    CORPUS_OUT_DIR,
    MODERNBERT_MODEL_OUT_DIR,
    MODERNBERT_ROBUSTNESS_EPOCHS,
    ROBUSTNESS_SEED,
)
from scripts.utils.tokenizer_creation import get_tokenizer

# Architecture
NUM_LAYERS = 8
HIDDEN_SIZE = 512
NUM_ATTENTION_HEADS = 8
INTERMEDIATE_SIZE = 768
MAX_LENGTH = 512
# RoPE base for sequences of at most MAX_LENGTH tokens (ModernBERT's default
# of 160,000 is meant for long-context training)
ROPE_THETA = 10_000.0
# FlashAttention 2's backward pass is non-deterministic unless this is set;
# off for speed, as retraining a seed is not meant to reproduce its weights
DETERMINISTIC_FLASH_ATTN = False

# Training
MLM_PROBABILITY = 0.3
LEARNING_RATE = 5e-4
ADAM_BETAS = (0.9, 0.98)
ADAM_EPSILON = 1e-6
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0
WARMUP_RATIO = 0.06
EFFECTIVE_BATCH_SIZE = 256

# Validation split, fixed per language (independent of the model seed)
VALIDATION_FRACTION = 0.005
VALIDATION_SPLIT_SEED = 0

FINAL_MODEL_FILE = "model.safetensors"


def get_model_dir(
    lang: str,
    corpus_size: int,
    min_freq: int,
    num_epochs: int,
    seed: int,
) -> Path:
    return Path(
        f"{MODERNBERT_MODEL_OUT_DIR}/{lang}/models_{lang}_{corpus_size:_}_"
        f"min_freq_{min_freq}_epochs_{num_epochs}/seed_{seed}"
    )


class NoDecayOnEmbeddingsTrainer(Trainer):
    """Trainer that also excludes the (tied) token embeddings from weight
    decay; norms and biases are already excluded by the default.
    """

    def get_decay_parameter_names(self, model) -> list[str]:
        return [
            name
            for name in super().get_decay_parameter_names(model)
            if "embeddings" not in name
        ]


class EpochModelSaver(TrainerCallback):
    """Saves the model weights (no optimizer state) after selected epochs."""

    def __init__(
        self,
        epochs: tuple[int, ...],
        model_dir: Path,
        tokenizer: PreTrainedTokenizerFast,
    ) -> None:
        self.epochs = set(epochs)
        self.model_dir = model_dir
        self.tokenizer = tokenizer

    def on_epoch_end(
        self,
        args: TrainingArguments,  # ruff: ignore[unused-method-argument]
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        epoch = round(state.epoch or 0)
        if epoch in self.epochs and state.is_world_process_zero:
            epoch_dir = self.model_dir / f"epoch_{epoch}"
            kwargs["model"].save_pretrained(epoch_dir)
            self.tokenizer.save_pretrained(epoch_dir)
        return control


def _load_paragraph_splits(
    corpus_path: Path,
    tokenizer: PreTrainedTokenizerFast,
    num_proc: int,
) -> DatasetDict:
    # One training sequence per paragraph (non-empty line of a document)
    documents = load_dataset(
        "json", data_files=str(corpus_path), split="train"
    )
    assert isinstance(documents, Dataset)
    paragraphs = documents.map(
        lambda batch: {
            "text": [
                line
                for text in batch["text"]
                for line in text.split("\n")
                if line.strip()
            ]
        },
        batched=True,
        remove_columns=documents.column_names,
        num_proc=num_proc,
        desc="Splitting documents into paragraphs",
    )
    splits = paragraphs.train_test_split(
        test_size=VALIDATION_FRACTION,
        seed=VALIDATION_SPLIT_SEED,
    )
    return splits.map(
        lambda batch: tokenizer(
            batch["text"],
            truncation=True,
            max_length=MAX_LENGTH,
            return_token_type_ids=False,
            return_special_tokens_mask=True,
        ),
        batched=True,
        remove_columns=["text"],
        num_proc=num_proc,
        desc="Tokenizing paragraphs",
    )


class SparseModernBertForMaskedLM(ModernBertForMaskedLM):
    """ModernBertForMaskedLM whose training forward pass works with
    FlashAttention 2 and sparse prediction.

    In transformers 4.57, the FlashAttention 2 path of
    `ModernBertForMaskedLM.forward` re-pads the logits to the full padded
    batch shape. With sparse prediction, logits exist only for the masked
    positions, so re-padding fails with a shape mismatch (and without sparse
    prediction it would materialize a (batch, seq_len, vocab) tensor). This
    forward pass computes the loss on the masked positions and returns their
    logits without re-padding. All other calls (no labels, other attention
    implementations) use the original forward pass. The weights and the saved
    model are identical to those of `ModernBertForMaskedLM`.
    """

    def forward(  # ty: ignore[invalid-mutable-override]
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        **kwargs,
    ):
        if (
            labels is None
            or input_ids is None
            or not self.sparse_prediction
            or self.config._attn_implementation != "flash_attention_2"
        ):
            return super().forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                **kwargs,
            )
        # The Trainer passes `num_items_in_batch` for the loss normalization
        num_items_in_batch = kwargs.pop("num_items_in_batch", None)
        self._maybe_set_compile()
        batch_size, seq_len = input_ids.shape[:2]
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        with torch.no_grad():
            input_ids, indices, cu_seqlens, max_seqlen, _, labels = (
                _unpad_modernbert_input(
                    inputs=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
            )
        hidden_states = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            indices=indices,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            batch_size=batch_size,
            seq_len=seq_len,
        )[0]
        assert labels is not None
        masked = labels != self.sparse_pred_ignore_index
        hidden_states = hidden_states[masked]
        logits = (
            self.compiled_head(hidden_states)
            if self.config.reference_compile
            else self.decoder(self.head(hidden_states))
        )
        loss = self.loss_function(
            logits,
            labels[masked],
            vocab_size=self.config.vocab_size,
            num_items_in_batch=num_items_in_batch,
        )
        return MaskedLMOutput(
            loss=loss,
            logits=logits,  # ty: ignore[invalid-argument-type]
        )


def _make_model(
    tokenizer: PreTrainedTokenizerFast,
    attn_implementation: str,
):
    config = ModernBertConfig(
        vocab_size=len(tokenizer),
        hidden_size=HIDDEN_SIZE,
        intermediate_size=INTERMEDIATE_SIZE,
        num_hidden_layers=NUM_LAYERS,
        num_attention_heads=NUM_ATTENTION_HEADS,
        max_position_embeddings=MAX_LENGTH,
        global_attn_every_n_layers=1,
        global_rope_theta=ROPE_THETA,
        attention_dropout=0.0,
        embedding_dropout=0.0,
        mlp_dropout=0.0,
        tie_word_embeddings=True,
        sparse_prediction=True,
        deterministic_flash_attn=DETERMINISTIC_FLASH_ATTN,
        # The config defaults are ModernBERT's own vocabulary ids
        pad_token_id=tokenizer.pad_token_id,
        cls_token_id=tokenizer.cls_token_id,
        sep_token_id=tokenizer.sep_token_id,
        bos_token_id=tokenizer.cls_token_id,
        eos_token_id=tokenizer.sep_token_id,
    )
    model = SparseModernBertForMaskedLM._from_config(
        config, attn_implementation=attn_implementation
    )
    # Transformers picks the loss function from the class name; a name not
    # containing "ForMaskedLM" would silently get the causal LM loss
    if model.loss_type != "ForMaskedLM":
        raise RuntimeError(f"Unexpected loss type {model.loss_type!r}")
    return model


def train_model(
    lang: str,
    corpus_size: int,
    min_freq: int,
    num_epochs: int,
    seed: int,
    attn_implementation: str,
    per_device_batch_size: int,
    num_proc: int | None,
    overwrite: bool,
    verbose: bool,
) -> None:
    if num_epochs < 1:
        raise ValueError("`num_epochs` must be >= 1")
    if EFFECTIVE_BATCH_SIZE % per_device_batch_size:
        raise ValueError(
            f"`per_device_batch_size` must divide {EFFECTIVE_BATCH_SIZE}"
        )
    # With several visible GPUs, the Trainer silently switches to data
    # parallelism, multiplying the effective batch size by the GPU count
    if torch.cuda.device_count() != 1:
        raise RuntimeError(
            f"Expected exactly one visible GPU, found "
            f"{torch.cuda.device_count()}; select one with "
            "CUDA_VISIBLE_DEVICES=<index>"
        )
    model_dir = get_model_dir(
        lang=lang,
        corpus_size=corpus_size,
        min_freq=min_freq,
        num_epochs=num_epochs,
        seed=seed,
    )
    if (model_dir / FINAL_MODEL_FILE).exists() and not overwrite:
        if verbose:
            tqdm.write(f"Found trained model at {model_dir}; not overwriting")
        return
    if overwrite and model_dir.exists():
        shutil.rmtree(model_dir)
    corpus_path = Path(
        f"{CORPUS_OUT_DIR}/{lang}/corpus_{lang}_{corpus_size:_}.jsonl"
    )
    if not corpus_path.exists():
        raise FileNotFoundError(f"Training corpus not found at {corpus_path}")
    # Never retrain the tokenizer here: the vocabulary must match the one
    # used for the coverage computation and probing
    tokenizer = get_tokenizer(
        lang=lang,
        corpus_size=corpus_size,
        min_frequency=min_freq,
        overwrite=False,
        verbose=verbose,
    )
    if num_proc is None:
        num_proc = min(8, os.cpu_count() or 1)
    splits = _load_paragraph_splits(
        corpus_path=corpus_path,
        tokenizer=tokenizer,
        num_proc=num_proc,
    )
    if verbose:
        tqdm.write(
            f"{len(splits['train']):_} training and {len(splits['test']):_} "
            "validation paragraphs"
        )
    # Seeds model initialization; data order and masking are seeded by the
    # Trainer from `args.seed`
    set_seed(seed)
    model = _make_model(
        tokenizer=tokenizer, attn_implementation=attn_implementation
    )
    if verbose:
        n_params = sum(p.numel() for p in model.parameters())
        tqdm.write(f"Model with {n_params:_} parameters")
    args = TrainingArguments(
        output_dir=str(model_dir),
        num_train_epochs=num_epochs,
        per_device_train_batch_size=per_device_batch_size,
        per_device_eval_batch_size=per_device_batch_size,
        gradient_accumulation_steps=EFFECTIVE_BATCH_SIZE
        // per_device_batch_size,
        learning_rate=LEARNING_RATE,
        adam_beta1=ADAM_BETAS[0],
        adam_beta2=ADAM_BETAS[1],
        adam_epsilon=ADAM_EPSILON,
        weight_decay=WEIGHT_DECAY,
        max_grad_norm=MAX_GRAD_NORM,
        lr_scheduler_type="linear",
        warmup_ratio=WARMUP_RATIO,
        bf16=True,
        seed=seed,
        eval_strategy="epoch",
        # Only the validation loss is needed; gathering the logits would hold
        # (masked tokens, vocab) arrays for the whole validation set
        prediction_loss_only=True,
        # The latest checkpoint is kept (with optimizer state) only to resume
        # an interrupted run; it is deleted after training
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=False,
        logging_strategy="steps",
        logging_steps=100,
        report_to="tensorboard",
        dataloader_num_workers=num_proc,
        disable_tqdm=not verbose,
    )
    callbacks = (
        [
            EpochModelSaver(
                # Epochs at or beyond the last one would duplicate the
                # final model
                epochs=tuple(
                    e
                    for e in MODERNBERT_ROBUSTNESS_EPOCHS
                    if e < num_epochs
                ),
                model_dir=model_dir,
                tokenizer=tokenizer,
            )
        ]
        if seed == ROBUSTNESS_SEED
        else []
    )
    trainer = NoDecayOnEmbeddingsTrainer(
        model=model,
        args=args,
        train_dataset=splits["train"],
        eval_dataset=splits["test"],
        data_collator=DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm_probability=MLM_PROBABILITY,
        ),
        callbacks=callbacks,
    )
    resume = any(model_dir.glob("checkpoint-*"))
    if verbose and resume:
        tqdm.write(f"Resuming from the latest checkpoint in {model_dir}")
    trainer.train(resume_from_checkpoint=resume or None)
    trainer.save_model(str(model_dir))
    tokenizer.save_pretrained(model_dir)
    # trainer_state.json holds the per-epoch validation loss
    trainer.save_state()
    for checkpoint_dir in model_dir.glob("checkpoint-*"):
        shutil.rmtree(checkpoint_dir)
    if verbose:
        tqdm.write(f"Saved model to {model_dir}")
