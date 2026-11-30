# Adjectives across Languages

Code for the experiments in the paper *Adjectives between Nouns and Verbs: A Cross-Linguistic Study of Word Class Separation in Language Models*.
It trains modernBERT and word2vec models on news corpora in English, Chinese, and Basque, extracts the representations of adjectives, nouns, and verbs from part-of-speech-annotated treebanks, and measures how well these word classes are separated and where adjectives lie relative to nouns and verbs.

## Setup

The project is managed with [uv](https://docs.astral.sh/uv/) (Python 3.10):

```bash
uv sync
bash third_party/build_koan.sh   # builds kōan, used for the CBOW models
```

The modernBERT models are trained and probed on a single CUDA GPU with FlashAttention 2 (the locked `torch` and `flash-attn` wheels are built for CUDA 12.8); the word2vec models run on CPU.
All experimental settings (seeds, corpus size, vocabulary threshold, epochs, window sizes, subsample sizes, word-class bucketings, number of permutations) are set in `config.py`.

## Data

- **Training corpora**: the WMT News Crawl (English, Chinese) and EusCrawl (Basque) files are downloaded automatically in step 1 below.
- **Probing corpora**: these have to be placed manually under `data/eval/`:
  - Universal Dependencies r2.18: `data/eval/en/UD_English-EWT/en_ewt-ud-{train,dev,test}.conllu` and `data/eval/eu/UD_Basque-BDT/eu_bdt-ud-{train,dev,test}.conllu`;
  - Penn Chinese Treebank 9.0 (LDC2016T13, requires an LDC license): the release directory as `data/eval/zh/ctb_9.0` (the POS-tagged files are read from its `data/postagged/`).

## Running the experiments

The commands below run every step for all languages, seeds, architectures, and window sizes used in the paper (as set in `config.py`).
All scripts skip outputs that already exist, so they can simply be rerun after an interruption.
Throughout, the robustness check of training length uses the models with seed 42 trained for 5 and 10 epochs, which are selected with the non-default argument `--epoch`.
The scripts computing the separation metrics and the permutation tests accept `--n-jobs` for parallelization (the results do not depend on it).

```bash
LANGS="en zh eu"; SEEDS="42 69 420 1337 80085"; ARCHS="sgns cbow"; WINDOWS="2 4 8 16"
```

1. **Training corpora**:
   ```bash
   for lang in $LANGS; do uv run run_corpus_creation.py --lang $lang; done
   ```
2. **Vocabulary and probing-corpus statistics**:
   ```bash
   for lang in $LANGS; do uv run run_coverage_computation.py --lang $lang --min-freq 15; done
   ```
   Note that `--min-freq 15` is required here (the default is `1`): it builds the word-level tokenizer used by all models and produces the statistics of the probing corpora reported in the paper.
3. **modernBERT training** (select a single GPU with `CUDA_VISIBLE_DEVICES`; for seed 42, the models after epochs 5 and 10 are saved as well):
   ```bash
   for lang in $LANGS; do for seed in $SEEDS; do
     uv run run_modernbert_training.py --lang $lang --seed $seed
   done; done
   ```
4. **word2vec training** (the shorter runs for the robustness check are trained separately):
   ```bash
   for lang in $LANGS; do for arch in $ARCHS; do for window in $WINDOWS; do
     for seed in $SEEDS; do
       uv run run_word2vec_training.py --lang $lang --arch $arch --window $window --seed $seed
     done
     for epoch in 5 10; do
       uv run run_word2vec_training.py --lang $lang --arch $arch --window $window --seed 42 --epoch $epoch
     done
   done; done; done
   ```
5. **Extraction of representations**:
   ```bash
   for lang in $LANGS; do
     for seed in $SEEDS; do uv run run_embedding_extraction.py --lang $lang --seed $seed; done
     for epoch in 5 10; do uv run run_embedding_extraction.py --lang $lang --seed 42 --epoch $epoch; done
     for arch in $ARCHS; do for window in $WINDOWS; do
       for seed in $SEEDS; do
         uv run run_word2vec_extraction.py --lang $lang --arch $arch --window $window --seed $seed
       done
       for epoch in 5 10; do
         uv run run_word2vec_extraction.py --lang $lang --arch $arch --window $window --seed 42 --epoch $epoch
       done
     done; done
   done
   ```
6. **Subsampling** (the models trained for 5 and 10 epochs reuse the subsamples of seed 42):
   ```bash
   for lang in $LANGS; do for seed in $SEEDS; do
     uv run run_subsampling.py --lang $lang --seed $seed
     for arch in $ARCHS; do for window in $WINDOWS; do
       uv run run_subsampling.py --model word2vec --arch $arch --window $window --lang $lang --seed $seed
     done; done
   done; done
   ```
7. **Separation metrics** (spectral clustering ARI, linear separability, neighborhood purity, and energy distance):
   ```bash
   for lang in $LANGS; do for metric in spectral_ari linsep knn_purity energy; do
     for seed in $SEEDS; do
       uv run run_separation_metrics.py --metric $metric --lang $lang --seed $seed
     done
     for epoch in 5 10; do
       uv run run_separation_metrics.py --metric $metric --lang $lang --seed 42 --epoch $epoch
     done
     for arch in $ARCHS; do for window in $WINDOWS; do
       for seed in $SEEDS; do
         uv run run_separation_metrics.py --model word2vec --arch $arch --window $window --metric $metric --lang $lang --seed $seed
       done
       for epoch in 5 10; do
         uv run run_separation_metrics.py --model word2vec --arch $arch --window $window --metric $metric --lang $lang --seed 42 --epoch $epoch
       done
     done; done
   done; done
   ```
8. **Permutation tests** against chance:
   ```bash
   for lang in $LANGS; do for seed in $SEEDS; do
     uv run run_permutation_tests.py --lang $lang --seed $seed
     for arch in $ARCHS; do for window in $WINDOWS; do
       uv run run_permutation_tests.py --model word2vec --arch $arch --window $window --lang $lang --seed $seed
     done; done
   done; done
   uv run run_permutation_summary.py
   ```
9. **Tables and figures**:
   ```bash
   uv run run_result_plotting.py --skip-point-clouds
   uv run run_result_plotting.py --model word2vec --skip-point-clouds
   uv run run_paper_figures.py
   uv run run_combined_plotting.py
   uv run run_triangle_map_plotting.py
   ```

In steps 6–8, `--model word2vec` (together with `--arch` and `--window`) selects a word2vec model, and in step 9, it selects the word2vec results; the default is `modernbert`.

## Where to find the results of the paper

| Paper | Output |
| --- | --- |
| Tables of the ARI, linear separability, and neighborhood purity, and their significance | `outfiles_permutation_tests/summary_B_99_S_1.csv` (columns `table` and `p_value`) |
| Figure on the position and distinctness of A | `outfiles_figures_combined/triangle_map.pdf` (values in `outfiles_figures_combined/*/*_triangle_reference.csv`) |
| Figures over layers and window sizes (appendix) | `outfiles_figures_paper/` |
| Values per seed, layer, window size, and training length (robustness appendix) | `sm_seed_level.csv` and `triangle_seed_level.csv` in `outfiles_analysis_{modernbert,word2vec}/figures/*/` |
| Statistics of the training and probing corpora | `outfiles_corpus/*/corpus_*_stats.json` and `outfiles_corpus/*/coverage_*_min_freq_15_*.json` |
| Training of the modernBERT models | `trainer_state.json` of each model in `outfiles_model_modernbert/` |

A few figures reported in the appendices (e.g., the number of words per year and the share of duplicate documents in the training corpora, the accuracy of the Chinese segmenter, and the ranges across seeds and training lengths) were computed directly from these outputs and have no dedicated script.

## License

The code in this repository is released under the MIT License (see `LICENSE`).
The vendored kōan code in `third_party/` keeps its own licenses (Apache-2.0 for kōan, MPL-2.0 for Eigen; see `third_party/VENDORED.txt`).
The corpora are not part of this repository and are subject to their own terms of use.
