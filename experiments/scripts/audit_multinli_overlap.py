"""Audita coincidencias textuales con el train oficial de MultiNLI 1.0."""

from __future__ import annotations

from collections import defaultdict
from hashlib import file_digest
import json
from pathlib import Path
from shutil import copyfileobj
import unicodedata
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from nli_project import config

CACHE = config.EXPERIMENTS_LOCAL_DIR
OUTPUT = config.EXPERIMENTS_RESULTS_DIR / "pretraining_overlap"
OOF = config.ARTIFACTS_DIR / "mpnet_translation_run42_completa"
MULTINLI_URL = "https://cims.nyu.edu/~sbowman/multinli/multinli_1.0.zip"
MULTINLI_SHA = "049f507b9e36b1fcb756cfd5aeb3b7a0cfcb84bf023793652987f7e7e0957822"
XNLI_URL = "https://dl.fbaipublicfiles.com/XNLI/XNLI-1.0.zip"
XNLI_SHA = "4ba1d5e1afdb7161f0f23c66dc787802ccfa8a25a3ddd3b165a35e50df346ab1"


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def official_archive(url, digest):
    path = CACHE / url.rsplit("/", 1)[1]
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=120) as remote, path.open("wb") as target:
            copyfileobj(remote, target)
    if sha256(path) != digest:
        raise ValueError(f"El SHA-256 de {path.name} difiere del registrado.")
    return path


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def normalized_pair(premise, hypothesis):
    return normalize(premise), normalize(hypothesis)


def load_multinli(path):
    pairs, premises, hypotheses = set(), {}, {}
    rows = 0
    with ZipFile(path) as archive, archive.open("multinli_1.0/multinli_1.0_train.jsonl") as stream:
        for line in stream:
            row = json.loads(line)
            p, h = normalized_pair(row["sentence1"], row["sentence2"])
            pairs.add((p, h))
            premises.setdefault(p, row["sentence1"])
            hypotheses.setdefault(h, row["sentence2"])
            rows += 1
    return pairs, premises, hypotheses, rows


def load_xnli(path, wanted):
    """Busca el par inglés mediante (partición XNLI, pairID), sin usar etiquetas."""
    english = {}
    candidates = defaultdict(set)
    rows = 0
    with ZipFile(path) as archive:
        for subset in ("dev", "test"):
            with archive.open(f"XNLI-1.0/xnli.{subset}.jsonl") as stream:
                for line in stream:
                    row = json.loads(line)
                    pair = normalized_pair(row["sentence1"], row["sentence2"])
                    key = row["language"], pair
                    pair_id = subset, row["pairID"]
                    if row["language"] == "en":
                        english[pair_id] = pair
                    if key in wanted:
                        candidates[key].add(pair_id)
                    rows += 1
    return {key: {english[ident] for ident in ids} for key, ids in candidates.items()}, rows


def input_data(split):
    official_path = config.CORPUS_SPLITS[split]
    translation = config.translation_paths(split)[1]
    options = {"dtype": {"id": str}, "keep_default_na": False}
    original = pd.read_csv(official_path, **options)
    translated = pd.read_csv(translation, **options)
    pd.testing.assert_frame_equal(original, translated[original.columns])
    english = original.lang_abv.eq("en")
    for column in ("premise", "hypothesis"):
        if not original.loc[english, column].equals(translated.loc[english, f"{column}_translated"]):
            raise ValueError(f"El texto inglés original ha cambiado en {split}/{column}.")
    if not original.id.is_unique or original.id.eq("").any():
        raise ValueError(f"IDs vacíos o repetidos en {split}.")
    return translated


def run():
    """Recalcula las tablas, descargando los dos ZIP oficiales cuando hagan falta."""
    frames = {split: input_data(split) for split in ("train", "test")}
    predictions = OOF / "predictions.csv"
    results = json.loads((OOF / "results.json").read_bytes())
    if sha256(predictions) != results["predictions_sha256"]:
        raise ValueError("Las predicciones OOF difieren del experimento archivado.")
    oof = pd.read_csv(predictions, dtype={"id": str, "fold": int})
    development = pd.read_csv(config.DEVELOPMENT_SPLIT_DIR / "train.csv", dtype={"id": str})
    pd.testing.assert_frame_equal(oof[["id", "label"]], development[["id", "label"]])
    if not set(oof.id) <= set(frames["train"].id):
        raise ValueError("Faltan filas OOF en train.")
    folds = oof.set_index("id").fold.to_dict()

    mnli, premises, hypotheses, mnli_rows = load_multinli(official_archive(MULTINLI_URL, MULTINLI_SHA))
    wanted = {(row.lang_abv, normalized_pair(row.premise, row.hypothesis))
              for frame in frames.values() for row in frame.itertuples()}
    canonical, xnli_rows = load_xnli(official_archive(XNLI_URL, XNLI_SHA), wanted)
    matches, sentences, mapped = [], [], []
    for split, frame in frames.items():
        for row in frame.itertuples():
            original = normalized_pair(row.premise, row.hypothesis)
            english = row.lang_abv == "en"
            candidates = canonical.get((row.lang_abv, original), set())
            # Los originales ingleses son comparables incluso sin equivalencia XNLI.
            pair = next(iter(candidates)) if len(candidates) == 1 else None
            if english:
                pair = original
            mapped.append((split, row.id, folds.get(row.id), len(candidates), pair))
            p, h = normalized_pair(row.premise_translated, row.hypothesis_translated)
            matches.append((split, english, folds.get(row.id), (p, h) in mnli, p in premises, h in hypotheses))
            for field, key, text, lookup in (("premise", p, row.premise_translated, premises),
                                             ("hypothesis", h, row.hypothesis_translated, hypotheses)):
                if key in lookup:
                    sentences.append((split, row.id, folds.get(row.id), field, text, lookup[key]))
    checks = pd.DataFrame(matches, columns=["split", "english", "fold", "pair", "premise", "hypothesis"])
    summary = []
    for split, group in checks.groupby("split", sort=False):
        groups = [(f"{split}_input_translated", group), (f"{split}_original_english", group[group.english])]
        groups.extend((f"oof_fold_{int(fold)}", part) for fold, part in group.groupby("fold"))
        for name, part in groups:
            summary.append((name, len(part), part.pair.sum(), part.premise.sum(), part.hypothesis.sum(),
                            (part.premise | part.hypothesis).sum()))
    aligned = pd.DataFrame(mapped, columns=["split", "id", "fold", "xnli_candidates", "pair"])
    coverage, dependence = [], []
    for split, group in aligned.groupby("split", sort=False):
        coverage.append((split, len(group), group.xnli_candidates.eq(1).sum(), group.xnli_candidates.gt(1).sum(),
                         group.pair.notna().sum(), group.pair.isin(mnli).sum()))
    known = aligned[aligned.fold.notna() & aligned.pair.notna()]
    shared_ids = set()
    for fold, part in known.groupby("fold"):
        fit_pairs = set(known.loc[known.fold.ne(fold), "pair"])
        fit_premises = {p for p, _ in fit_pairs}
        repeated = part.pair.map(lambda pair: pair[0] in fit_premises)
        shared_ids.update(part.loc[repeated, "id"])
        dependence.append((int(fold), len(part), part.pair.isin(fit_pairs).sum(),
                           int(repeated.sum())))

    by_premise = []
    scored = oof[oof.id.isin(known.id)]
    for shared, group in scored.groupby(scored.id.isin(shared_ids)):
        prediction = group.translated_english_encoder
        by_premise.append(("shared" if shared else "unshared", len(group),
                           accuracy_score(group.label, prediction),
                           f1_score(group.label, prediction, labels=[0, 1, 2], average="macro")))

    OUTPUT.mkdir(parents=True, exist_ok=True)
    tables = {
        "summary": (summary, ["split", "rows", "exact_pair_matches", "premise_sentence_matches",
                              "hypothesis_sentence_matches", "either_sentence_matches"]),
        "sentence_matches": (sentences, ["split", "id", "fold", "field", "project_text", "multinli_example"]),
        "xnli_summary": (coverage, ["split", "rows", "xnli_unique", "xnli_ambiguous",
                                    "english_pairs_available", "english_pairs_in_multinli_train"]),
        "canonical_fold_dependence": (dependence, ["fold", "english_pairs_available",
                                                  "same_pair_in_fit", "same_premise_in_fit"]),
        "validation_by_premise": (by_premise, ["canonical_premise_in_fit", "rows", "accuracy", "macro_f1"]),
    }
    for name, (records, columns) in tables.items():
        pd.DataFrame(records, columns=columns).to_csv(OUTPUT / f"{name}.csv", index=False, lineterminator="\n")
    sources = [config.TRAIN_CSV, config.TEST_CSV, predictions, config.DEVELOPMENT_SPLIT_DIR / "train.csv",
               *(config.translation_paths(split)[1] for split in frames)]
    metadata = {
        "multinli_archive_url": MULTINLI_URL, "multinli_archive_sha256": MULTINLI_SHA, "multinli_train_rows": mnli_rows,
        "xnli_archive_url": XNLI_URL, "xnli_archive_sha256": XNLI_SHA, "xnli_dev_test_rows": xnli_rows,
        "normalization": "Unicode NFKC, casefold, collapse whitespace, punctuation retained",
        "input_sha256": {p.relative_to(config.PROJECT_ROOT).as_posix(): sha256(p) for p in sources},
    }
    (OUTPUT / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8", newline="\n")
