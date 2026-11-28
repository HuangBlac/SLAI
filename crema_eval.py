"""Evaluate six-class acted emotion on speaker-disjoint CREMA-D clips."""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

EMOTIONS = dict(ANG="anger", DIS="disgust", FEA="fear", HAP="happy",
                NEU="neutral", SAD="sad")
CLASSES = sorted(EMOTIONS.values())


def label(path):
    return EMOTIONS[path.stem.split("_")[2]]


def speaker(path):
    return path.stem.split("_")[0]


def split(paths, seed, train_count=7000, per_class=20):
    rng = random.Random(seed)
    actors = sorted({speaker(p) for p in paths})
    rng.shuffle(actors)
    held = set()
    pools = defaultdict(list)
    for actor in actors:
        held.add(actor)
        for p in paths:
            if speaker(p) == actor:
                pools[label(p)].append(p)
        if len(held) >= 4 and all(len(pools[c]) >= per_class for c in CLASSES):
            break
    train = rng.sample([p for p in paths if speaker(p) not in held], train_count)
    test = [p for c in CLASSES for p in rng.sample(pools[c], per_class)]
    return train, test


def select_split(paths, seed, test_list):
    if test_list is None:
        return split(paths, seed)
    ids = test_list.read_text().splitlines()
    selected = set(ids)
    test = [p for p in paths if p.stem in selected]
    if len(ids) != 120 or any(sum(label(p) == c for p in test) != 20 for c in CLASSES):
        raise ValueError("Expected 120 unique known test IDs, 20 per emotion")
    return random.Random(seed).sample([p for p in paths if p.stem not in selected], 7000), test


def acoustics(path):
    rate, pcm = wavfile.read(path)
    if pcm.dtype != np.int16 or pcm.ndim != 1:
        raise ValueError(f"Expected mono PCM16: {path}")
    x = pcm.astype(float) / 32768
    width = round(rate * .025)
    if len(x) < width:
        raise ValueError(f"Clip shorter than 25 ms: {path}")
    frames = np.lib.stride_tricks.sliding_window_view(x, width)[::round(rate * .01)]
    energy = 10 * np.log10(1e-10 + np.mean(frames**2, axis=1))
    crossings = np.mean(np.diff(np.signbit(frames), axis=1), axis=1)
    power = abs(np.fft.rfft(frames * np.hanning(width)))**2
    centroid = power @ np.fft.rfftfreq(width, 1/rate) / np.maximum(power.sum(axis=1), 1e-10)
    return np.r_[len(x)/rate, np.percentile([energy, crossings, centroid], [10, 50, 90], axis=1).ravel()]


def similarities(reference, labels, query):
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), sublinear_tf=True)
    vectors = vectorizer.fit_transform(reference)
    # Mean cosine similarity to all training descriptions in each class.
    means = np.vstack([np.asarray(vectors[labels == c].mean(axis=0)) for c in CLASSES])
    return vectorizer.transform(query) @ means.T


def evaluate(train, test, evidence):
    paths = train + test
    texts = np.array([evidence[p.stem] for p in paths])
    if any(not isinstance(evidence[p.stem], str) or len(evidence[p.stem].strip()) < 2 for p in paths):
        raise ValueError("Each clip requires a nonempty evidence description of at least two characters")
    audio = np.array([acoustics(p) for p in paths])
    n = len(train)
    y = np.array([label(p) for p in train])
    scores = np.zeros((len(paths), len(CLASSES)))
    for ref, val in GroupKFold(5).split(train, y, [speaker(p) for p in train]):
        scores[val] = similarities(texts[ref], y[ref], texts[val])
    scores[n:] = similarities(texts[:n], y, texts[n:])
    features = np.column_stack((audio, scores))
    head = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    head.fit(features[:n], y)
    rows = []
    for p, probs in zip(test, head.predict_proba(features[n:])):
        emotion = head.classes_[probs.argmax()]
        rows.append(dict(audio_id=p.stem, emotion=emotion, evidence=evidence[p.stem],
                         confidence=float(probs.max()), probabilities=dict(zip(head.classes_, probs))))
    truth = [label(p) for p in test]
    pred = [r["emotion"] for r in rows]
    return dict(predictions=rows, accuracy=accuracy_score(truth, pred),
                macro_f1=f1_score(truth, pred, average="macro"), classes=CLASSES,
                confusion_matrix=confusion_matrix(truth, pred, labels=CLASSES).tolist(),
                train_ids=[p.stem for p in train])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio_wav", type=Path)
    parser.add_argument("evidence_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-list", type=Path, help="Fixed 120 test IDs, one WAV stem per line")
    args = parser.parse_args()
    paths = sorted(args.audio_wav.glob("*.wav"))
    if len(paths) != 7442:
        parser.error(f"Expected 7442 CREMA-D WAV files, found {len(paths)}")
    train, test = select_split(paths, args.seed, args.test_list)
    evidence = {p.stem: (args.evidence_dir / (p.stem + ".txt")).read_text().strip() for p in train + test}
    result = evaluate(train, test, evidence)
    args.output.write_text(json.dumps(dict(seed=args.seed, **result), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
