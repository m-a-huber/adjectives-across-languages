from dataclasses import dataclass
from pathlib import Path

from config import (
    MODERNBERT_NUM_EPOCHS,
    MODERNBERT_ROBUSTNESS_EPOCHS,
    W2V_ARCHITECTURES,
    W2V_NUM_EPOCHS,
    W2V_ROBUSTNESS_EPOCHS,
)
from scripts.analysis.subsampling import get_analysis_dir, get_w2v_analysis_dir
from scripts.probing.embedding_extraction import get_embedding_dir
from scripts.probing.word2vec_extraction import get_w2v_embedding_dir

MODEL_FAMILIES = ("modernbert", "word2vec")


@dataclass(frozen=True)
class ModelSetup:
    """One analysed model configuration: the model family with its
    hyperparameters and the subsampling parameters. Locates its embeddings
    and its analysis outputs (subsamples and separation metrics).
    """

    family: str
    corpus_size: int
    min_freq: int
    num_epochs: int
    subsample_size: int
    type_cap: int
    num_subsamples: int
    # word2vec only
    arch: str | None = None
    window: int | None = None

    def __post_init__(self) -> None:
        if self.family not in MODEL_FAMILIES:
            raise ValueError(f"Unknown model family {self.family!r}")
        if self.family == "word2vec":
            if self.arch not in W2V_ARCHITECTURES or self.window is None:
                raise ValueError(
                    "word2vec setups need an architecture and a window size"
                )
        elif self.arch is not None or self.window is not None:
            raise ValueError("Only word2vec setups have arch and window")

    @property
    def robustness_epochs(self) -> tuple[int, ...]:
        """Shorter training lengths of the robustness check."""
        if self.family == "word2vec":
            return W2V_ROBUSTNESS_EPOCHS
        return MODERNBERT_ROBUSTNESS_EPOCHS

    def embedding_dir(
        self,
        lang: str,
        seed: int,
        epoch: int,
    ) -> Path:
        if self.family == "word2vec":
            assert self.arch is not None and self.window is not None
            return get_w2v_embedding_dir(
                lang=lang,
                corpus_size=self.corpus_size,
                min_freq=self.min_freq,
                arch=self.arch,
                window=self.window,
                num_epochs=self.num_epochs,
                seed=seed,
                epoch=epoch,
            )
        return get_embedding_dir(
            lang=lang,
            corpus_size=self.corpus_size,
            min_freq=self.min_freq,
            num_epochs=self.num_epochs,
            seed=seed,
            epoch=epoch,
        )

    def analysis_dir(
        self,
        lang: str,
    ) -> Path:
        if self.family == "word2vec":
            assert self.arch is not None and self.window is not None
            return get_w2v_analysis_dir(
                lang=lang,
                corpus_size=self.corpus_size,
                min_freq=self.min_freq,
                arch=self.arch,
                window=self.window,
                num_epochs=self.num_epochs,
                subsample_size=self.subsample_size,
                type_cap=self.type_cap,
                num_subsamples=self.num_subsamples,
            )
        return get_analysis_dir(
            lang=lang,
            corpus_size=self.corpus_size,
            min_freq=self.min_freq,
            num_epochs=self.num_epochs,
            subsample_size=self.subsample_size,
            type_cap=self.type_cap,
            num_subsamples=self.num_subsamples,
        )


def make_setup(
    family: str,
    corpus_size: int,
    min_freq: int,
    num_epochs: int | None,
    subsample_size: int,
    type_cap: int,
    num_subsamples: int,
    arch: str | None = None,
    window: int | None = None,
) -> ModelSetup:
    """`ModelSetup` with the family's configured number of epochs unless
    `num_epochs` is given.
    """
    if num_epochs is None:
        num_epochs = (
            W2V_NUM_EPOCHS
            if family == "word2vec"
            else MODERNBERT_NUM_EPOCHS
        )
    return ModelSetup(
        family=family,
        corpus_size=corpus_size,
        min_freq=min_freq,
        num_epochs=num_epochs,
        subsample_size=subsample_size,
        type_cap=type_cap,
        num_subsamples=num_subsamples,
        arch=arch,
        window=window,
    )
