"""THInC proxy-feature pipeline for NEW text (no Llama-2).

This is a per-text port of the released notebook ("THInC framework.ipynb"):
  * time series: cells 26-93 (prefix scoring with the small HF classifiers,
    ConceptNet+GloVe ambiguity, spaCy morphosyntactic ambiguity)
  * numeric proxy features: cell 102 (`calculate_meaningful_features`)
  * theory column groups: cell 130 (index lists, copied verbatim)

The only intended difference is that the Llama-2 series is skipped (proposal).
Everything that differs from the notebook is listed in DEVIATIONS and is copied
into the B1 report, so it can go straight into the report's "differences from
the paper's setup" list (B2).
"""

import gzip
import json
import re
from pathlib import Path

import numpy as np
from tsfresh.feature_extraction.feature_calculators import (
    abs_energy, agg_linear_trend, change_quantiles, cid_ce,
    energy_ratio_by_chunks, first_location_of_maximum,
    first_location_of_minimum, index_mass_quantile, large_standard_deviation,
    length, linear_trend, mean_abs_change, mean_change,
    mean_second_derivative_central, number_crossing_m, number_cwt_peaks,
    number_peaks, ratio_beyond_r_sigma, skewness, symmetry_looking,
)

# --------------------------------------------------------------------------
# Notebook constants
# --------------------------------------------------------------------------

# (series name(s), HF model id, tokenizer family, class index per series)
# Class indices and special-token ids are the ones hard-coded in the notebook.
PREFIX_MODELS = {
    "sentiment": ("cardiffnlp/roberta-base-sentiment", "roberta",
                  {"negativity": 0, "positivity": 2}),
    "emotion": ("cardiffnlp/roberta-base-emotion", "roberta",
                {"anger": 0, "joy": 1, "optimism": 2, "sadness": 3}),
    "offense": ("cardiffnlp/roberta-base-offensive", "roberta", {"offense": 1}),
    "hate": ("facebook/roberta-hate-speech-dynabench-r4-target", "roberta",
             {"hate": 1}),
    "stance": ("eevvgg/Stance-Tw", "roberta", {"attack": 0}),
    "subjectivity": ("cffl/bert-base-styleclassification-subjective-neutral",
                     "bert", {"subjectivity": 0}),
    "adult": ("valurank/finetuned-distilbert-adult-content-detection",
              "bert", {"adult_language": 1}),
}
# BERT-family series are re-aligned to GPT-2 tokens (cells 49-52, 90-93);
# RoBERTa-family series are used as-is.
GPT2_ALIGNED = {"subjectivity", "adult"}
# (start id, end id, pad id) per family, from cells 27 / 51 / 92
SPECIAL_IDS = {"roberta": (0, 2, 1), "bert": (101, 102, 0)}

SERIES_NO_LLAMA = [
    "negativity", "positivity", "anger", "joy", "optimism", "sadness",
    "offense", "subjectivity", "hate", "ambiguity", "morphosyntacticambiguity",
    "attack", "adult_language",
]

# Cell 130, copied verbatim. Indices refer to the full 179-column layout
# (Llama included), which `full_layout_names()` reproduces.
INCONGRUITY_COLS = [5, 6, 9, 10, 11, 12, 16, 17, 20, 21, 22, 23, 27, 28, 31, 32, 33, 34, 38, 39, 42, 43, 44, 45, 49, 50, 53, 54, 55, 56, 60, 61, 64, 65, 66, 67, 71, 72, 75, 76, 77, 78, 82, 83, 86, 87, 88, 89]
SD_COLS = [0, 1, 2, 3, 4, 5, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 173, 174, 176, 178]
SUPERIORITY_COLS = [92, 93, 94, 95, 124, 129, 130, 131, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152]
RELIEF_COLS = [96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 146, 147, 149, 151, 152, 153, 154, 155, 156, 169, 170, 171, 172, 173, 174, 175, 176, 177]
THEORY_INDEX = {
    "incongruity": INCONGRUITY_COLS, "surprise": SD_COLS,
    "superiority": SUPERIORITY_COLS, "relief": RELIEF_COLS,
}
# Columns in which the authors' own saved HaHackathon features (train, dev and
# test of proxy_features.pickle) contain NaN. Their EBMs were trained with
# these NaNs, so NaN here is part of the original setup, not a failure.
# Typical causes: a series shorter than 6 tokens (agg_linear_trend, chunk_len 5)
# or an all-zero ambiguity series (index_mass_quantile). inf never occurs.
EXPECTED_NAN_COLUMNS = frozenset([
    "ambiguity_agg_linear_trend", "ambiguity_mass_25perc",
    "ambiguity_mass_center", "attack_agg_linear_trend",
    "hate_agg_linear_trend", "morphosyntacticambiguity_agg_linear_trend",
    "offense_agg_linear_trend",
])
N_LLAMA_COLS = 15  # columns 0-14: llama_* (4) + the "llama" incongruity block (11)

DEVIATIONS = [
    "Llama-2 series skipped (proposal): columns 0-14 of the 179-column layout "
    "(4 llama_* + 11 llama incongruity features) are dropped by name, not by "
    "index; the hard-coded index lists in notebook cell 130 are only valid for "
    "the full layout.",
    "Notebook cell 102 computes the superiority features neutrality_abs_energy, "
    "neutrality_mean_abs_change, positivity_large_standard_deviation and "
    "negativity_large_standard_deviation (columns 92-95) from the *Llama* "
    "series, not from the positivity/negativity series. Without Llama this is "
    "not reproducible, so here they are computed from the real sentiment "
    "series (posneg_source='sentiment'). Decide in B2 whether to keep this.",
    "ConceptNet RelatedTo edges are streamed into a dict holding only the "
    "words that occur in the input (same lookups as the notebook's full "
    "~10 GB dict, so the same values).",
    "Prefix padding uses the tokenizer's own pad id (RoBERTa 1, BERT 0), "
    "identical to the notebook; the earlier smoke script padded with 2.",
    "Device is chosen automatically (cuda, mps or cpu); the notebook hard-codes cuda:0.",
]

# --------------------------------------------------------------------------
# Alignment helpers (notebook cells 18/69)
# --------------------------------------------------------------------------


def map_offsets(list1, list2):
    """For each span in list1, the indices of list2 spans that overlap it."""
    result = [[] for _ in range(len(list1))]
    last_non_empty_sublist = []
    for i, offset1 in enumerate(list1):
        for j, offset2 in enumerate(list2):
            if offset1[0] < offset2[1] and offset1[1] > offset2[0]:
                result[i].append(j)
                last_non_empty_sublist = result[i]
        if not result[i]:
            result[i] = last_non_empty_sublist[-1:]
    return result


def realign(scores, src_offsets, gpt2_offsets):
    """Average `scores` (one per src token) onto GPT-2 tokens."""
    mapping = map_offsets(gpt2_offsets, src_offsets)
    if [] in mapping:
        raise ValueError("unmappable GPT-2 token")
    return [float(np.mean([scores[j] for j in idx])) for idx in mapping]


def nltk_offsets(text):
    from nltk.tokenize import PunktSentenceTokenizer
    from nltk.tokenize.destructive import NLTKWordTokenizer

    sentences = PunktSentenceTokenizer().tokenize(text)
    offs = [list(NLTKWordTokenizer().span_tokenize(s)) for s in sentences]
    for i in range(1, len(offs)):
        last = offs[i - 1][-1][1] + 1
        offs[i] = [(a + last, b + last) for a, b in offs[i]]
    return [t for sub in offs for t in sub]


def nltk_clean_words(text):
    """Cell 73: lemmatised, lower-cased words (one per NLTK token)."""
    from nltk.corpus import wordnet as wn
    from nltk.stem import WordNetLemmatizer
    from nltk.tokenize import PunktSentenceTokenizer
    from nltk.tokenize.destructive import NLTKWordTokenizer

    lem = WordNetLemmatizer()
    sentences = PunktSentenceTokenizer().tokenize(text)
    words = [w for s in sentences for w in NLTKWordTokenizer().tokenize(s)]
    cleaned = [lem.lemmatize(w.lower()) for w in words]
    return [
        lem.lemmatize(w, "v")
        if len(wn.synsets(w)) > 0 and wn.synsets(w)[0].pos() == "v" else w
        for w in cleaned
    ]


def ambiguity_words(text):
    """Words that actually get a ConceptNet lookup (not stop words, alphabetic)."""
    from nltk.corpus import stopwords

    stops = set(stopwords.words("english"))
    return {w for w in nltk_clean_words(text) if w not in stops and w.isalpha()}


# --------------------------------------------------------------------------
# Time series
# --------------------------------------------------------------------------


def pick_device():
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def prefix_scores(tokenizer, model, text, family, device):
    """Notebook prefix method: score the first k tokens for k = 1..n.

    Returns an (n, num_labels) softmax array, n = number of real tokens.
    """
    import torch

    start, end, pad = SPECIAL_IDS[family]
    assert (tokenizer.cls_token_id, tokenizer.sep_token_id,
            tokenizer.pad_token_id) == (start, end, pad), \
        "special-token ids differ from the notebook's hard-coded ones"
    ids = tokenizer(text, return_tensors="pt").input_ids[0]
    n = len(ids) - 2
    if n < 1:
        raise ValueError("text has no tokens")
    if n > 500:
        raise ValueError(f"text has {n} tokens; model limit is 512")
    rows, masks = [], []
    for i in range(2, n + 2):
        subset = ids[1:i]
        npad = n - len(subset)
        rows.append(torch.cat([torch.tensor([start]), subset,
                               torch.tensor([end]),
                               torch.full((npad,), pad)]))
        masks.append(torch.cat([torch.ones(len(subset) + 2, dtype=torch.long),
                                torch.zeros(npad, dtype=torch.long)]))
    with torch.inference_mode():
        logits = model(input_ids=torch.stack(rows).to(device),
                       attention_mask=torch.stack(masks).to(device)).logits
        return torch.softmax(logits, dim=-1).cpu().numpy()


class SeriesBuilder:
    """Loads each HF model once and produces the series for a list of texts."""

    def __init__(self, device=None):
        from transformers import AutoTokenizer

        self.device = device or pick_device()
        self.gpt2 = AutoTokenizer.from_pretrained("gpt2")
        self._cache = {}

    def _load(self, key):
        from transformers import (AutoModelForSequenceClassification,
                                  AutoTokenizer)

        if key not in self._cache:
            model_id = PREFIX_MODELS[key][0]
            tok = AutoTokenizer.from_pretrained(model_id)
            mod = AutoModelForSequenceClassification.from_pretrained(model_id)
            self._cache[key] = (tok, mod.to(self.device).eval())
        return self._cache[key]

    def release(self, key):
        self._cache.pop(key, None)

    def prefix_group(self, key, text):
        """{series name: list[float]} for one HF-model group."""
        _, family, class_map = PREFIX_MODELS[key]
        tok, mod = self._load(key)
        scores = prefix_scores(tok, mod, text, family, self.device)
        out = {}
        for name, idx in class_map.items():
            ts = [float(v) for v in scores[:, idx]]
            if key in GPT2_ALIGNED:
                g = self.gpt2(text, return_offsets_mapping=True)["offset_mapping"]
                s = tok(text, return_offsets_mapping=True)["offset_mapping"][1:-1]
                ts = realign(ts, s, g)
            out[name] = ts
        return out

    def ambiguity(self, text, related_lookup):
        """Cell 73: ConceptNet/GloVe ambiguity, aligned to GPT-2 tokens."""
        from nltk.corpus import stopwords

        stops = set(stopwords.words("english"))
        per_word = [related_lookup(w) if (w not in stops and w.isalpha()) else 0
                    for w in nltk_clean_words(text)]
        g = self.gpt2(text, return_offsets_mapping=True)["offset_mapping"]
        return realign(per_word, nltk_offsets(text), g)

    def morphosyntactic(self, text, nlp):
        """Cell 78: confidence of the top spaCy POS tag, aligned to GPT-2."""
        tagger = nlp.get_pipe("tagger")
        doc = nlp(text)
        pred = tagger.model.predict([doc])[0]

        def softmax(x):
            e = np.exp(x - np.max(x))
            return e / e.sum()

        conf = [float(np.max(softmax(pred[i]))) for i in range(len(doc))]
        spacy_offsets = [(t.idx, t.idx + len(t.text)) for t in doc]
        g = self.gpt2(text, return_offsets_mapping=True)["offset_mapping"]
        return realign(conf, spacy_offsets, g)


def load_conceptnet_subset(path, words):
    """Stream the ConceptNet dump keeping RelatedTo edges touching `words`."""
    needed = {"/c/en/" + w for w in words}
    edges = {}
    with gzip.open(path, "rt", encoding="utf8") as fh:
        for line in fh:
            if "/r/RelatedTo" not in line:
                continue
            _uri, relation, start, end, data = line.rstrip("\n").split("\t")
            if relation != "/r/RelatedTo":
                continue
            if start in needed or end in needed:
                weight = json.loads(data)["weight"]
                if start in needed:
                    edges.setdefault(start, []).append({"to": end, "weight": weight})
                if end in needed:
                    edges.setdefault(end, []).append({"to": start, "weight": weight})
    return edges


def make_ambiguity_lookup(edges, glove):
    """Cells 69: getRelatedWords + getAmbiguity, unchanged logic."""

    def related(word):
        node = "/c/en/" + word
        if node not in edges:
            return []
        return [e["to"][6:].replace("_", " ").split("/", 1)[0]
                for e in edges[node]
                if e["weight"] > 1 and e["to"][0:6] == "/c/en/" and e["to"] != node]

    memo = {}  # a word's ambiguity never changes; B2 sees ~12k texts

    def ambiguity(word):
        if word in memo:
            return memo[word]
        rel = [w for w in related(word) if glove.has_index_for(w)]
        if len(rel) < 2:
            value = 0
        else:
            pairs = [(a, b) for i, a in enumerate(rel) for b in rel[i + 1:]]
            value = sum(glove.distance(w1, w2) for w1, w2 in pairs)
        memo[word] = value
        return value

    return ambiguity


# --------------------------------------------------------------------------
# Numeric proxy features (notebook cell 102, one text at a time)
# --------------------------------------------------------------------------


def _agg_slope(x):
    return list(agg_linear_trend(
        x, [{"attr": "slope", "chunk_len": 5, "f_agg": "mean"}]))[0][1]


def _stderr(x):
    """linear_trend stderr. A constant series (e.g. no ambiguous words at all)
    gives NaN in recent tsfresh, but 0.0 in the authors' saved features
    (checked against proxy_features.pickle), so return 0.0 there."""
    v = linear_trend(x, [{"attr": "stderr"}])[0][1]
    if np.isnan(v) and np.ptp(x) == 0:
        return 0.0
    return v


def build_features(ts, include_llama=False, posneg_source="sentiment"):
    """Return {column name: float} for ONE text, in the notebook's order.

    `ts` maps series name -> sequence. Needs: positivity, negativity, joy,
    optimism, sadness, anger, subjectivity, offense, attack, hate, ambiguity,
    morphosyntacticambiguity, adult_language (+ llama_probabilities if
    include_llama).
    """
    ts = {k: np.asarray(v, dtype=float) for k, v in ts.items()}
    out = {}

    # Llama SD model
    if include_llama:
        x = ts["llama_probabilities"]
        out["llama_energy_ratio_by_chunks_seg_2_of_2"] = energy_ratio_by_chunks(x, [{"num_segments": 2, "segment_focus": 1}])[0][1]
        out["llama_mass_center"] = index_mass_quantile(x, [{"q": 0.5}])[0][1]
        out["llama_linear_fit_stderr"] = _stderr(x)
        out["llama_ratio_beyond_1_sigma"] = ratio_beyond_r_sigma(x, 1)

    # Incongruity block (11 features per series)
    keys = ["positivity", "negativity", "joy", "optimism", "sadness", "anger",
            "subjectivity"]
    if include_llama:
        keys = ["llama_probabilities"] + keys
    for k in keys:
        x = ts[k]
        name = "llama" if k == "llama_probabilities" else k
        out[name + "_max_change_when"] = change_quantiles(x, 0, 1, True, "argmax") / length(x)
        out[name + "_max_change"] = change_quantiles(x, 0, 1, True, "max")
        out[name + "_cid_ce"] = cid_ce(x, False)
        out[name + "_mean_abs_change"] = mean_abs_change(x)
        out[name + "_mean_change"] = mean_change(x)
        out[name + "_ratio_crossings_0.5"] = number_crossing_m(x, 0.5) / (length(x) - 1)
        out[name + "_ratio_cwt_peaks"] = number_cwt_peaks(x, 5) / length(x)
        out[name + "_ratio_peaks"] = number_peaks(x, 5) / length(x)
        out[name + "_ratio_beyond_2_sigma"] = ratio_beyond_r_sigma(x, 2)
        out[name + "_first_location_of_maximum"] = first_location_of_maximum(x)
        out[name + "_first_location_of_minimum"] = first_location_of_minimum(x)

    # Positivity / negativity / neutrality (superiority). See DEVIATIONS[1].
    if posneg_source == "llama":
        pos = neg = ts["llama_probabilities"]
    else:
        pos, neg = ts["positivity"], ts["negativity"]
    neutrality = 1 - pos - neg
    out["neutrality_abs_energy"] = abs_energy(neutrality)
    out["neutrality_mean_abs_change"] = mean_abs_change(neutrality)
    out["positivity_large_standard_deviation"] = large_standard_deviation(pos, 4)
    out["negativity_large_standard_deviation"] = large_standard_deviation(neg, 4)

    # Optimism, joy, anger, sadness, offense, attack (relief)
    for feat in ["optimism", "joy", "anger", "sadness", "offense", "attack"]:
        x = ts[feat]
        out[feat + "_linear_fit_slope"] = linear_trend(x, [{"attr": "slope"}])[0][1]
        out[feat + "_mean_second_derivative_central"] = mean_second_derivative_central(x)
        out[feat + "_energy_ratio_by_chunks_seg_3_of_3"] = energy_ratio_by_chunks(x, [{"num_segments": 3, "segment_focus": 2}])[0][1]
        out[feat + "_energy_ratio_by_chunks_seg_0_of_3"] = energy_ratio_by_chunks(x, [{"num_segments": 3, "segment_focus": 0}])[0][1]
        out[feat + "_mass_center"] = index_mass_quantile(x, [{"q": 0.5}])[0][1]
        out[feat + "_skewness"] = skewness(x)
        out[feat + "_symmetry_looking"] = symmetry_looking(x, [{"r": 0.25}])[0][1]

    # Offense, attack, hate (superiority)
    for feat in ["offense", "attack", "hate"]:
        x = ts[feat]
        out[feat + "_linear_fit_stderr"] = _stderr(x)
        out[feat + "_agg_linear_trend"] = _agg_slope(x)
        out[feat + "_ratio_crossings_0.9"] = number_crossing_m(x, 0.9) / (length(x) - 1)
        out[feat + "_ratio_crossings_0.5"] = number_crossing_m(x, 0.5) / (length(x) - 1)

    # Hate (relief)
    x = ts["hate"]
    out["hate_linear_fit_slope"] = linear_trend(x, [{"attr": "slope"}])[0][1]
    out["hate_skewness"] = skewness(x)
    out["hate_symmetry_looking"] = symmetry_looking(x, [{"r": 0.25}])[0][1]
    out["hate_first_location_of_maximum"] = first_location_of_maximum(x)
    out["hate_first_location_of_minimum"] = first_location_of_minimum(x)
    out["hate_energy_ratio_by_chunks_seg_3_of_3"] = energy_ratio_by_chunks(x, [{"num_segments": 3, "segment_focus": 2}])[0][1]
    out["hate_mass_center"] = index_mass_quantile(x, [{"q": 0.5}])[0][1]

    # Ambiguity and morphosyntactic ambiguity (surprise disambiguation)
    for feat in ["ambiguity", "morphosyntacticambiguity"]:
        x = ts[feat]
        out[feat + "_mass_center"] = index_mass_quantile(x, [{"q": 0.5}])[0][1]
        out[feat + "_mass_25perc"] = index_mass_quantile(x, [{"q": 0.25}])[0][1]
        out[feat + "_skewness"] = skewness(x)
        out[feat + "_linear_fit_slope"] = linear_trend(x, [{"attr": "slope"}])[0][1]
        out[feat + "_linear_fit_stderr"] = _stderr(x)
        out[feat + "_agg_linear_trend"] = _agg_slope(x)

    # Adult language (relief) + SD
    x = ts["adult_language"]
    out["adult_language_linear_fit_slope"] = linear_trend(x, [{"attr": "slope"}])[0][1]
    out["adult_language_linear_fit_stderr"] = _stderr(x)
    out["adult_language_skewness"] = skewness(x)
    out["adult_language_symmetry_looking"] = symmetry_looking(x, [{"r": 0.25}])[0][1]
    out["adult_language_first_location_of_maximum"] = first_location_of_maximum(x)
    out["adult_language_first_location_of_minimum"] = first_location_of_minimum(x)
    out["adult_language_energy_ratio_by_chunks_seg_0_of_3"] = energy_ratio_by_chunks(x, [{"num_segments": 3, "segment_focus": 0}])[0][1]
    out["adult_language_mass_center"] = index_mass_quantile(x, [{"q": 0.5}])[0][1]
    out["adult_language_mean_second_derivative_central"] = mean_second_derivative_central(x)
    out["adult_language_energy_ratio_by_chunks_seg_2_of_2"] = energy_ratio_by_chunks(x, [{"num_segments": 2, "segment_focus": 1}])[0][1]

    return {k: float(v) for k, v in out.items()}


# --------------------------------------------------------------------------
# Column registry
# --------------------------------------------------------------------------


def full_layout_names():
    """The notebook's 179 column names, in order (Llama included)."""
    rng = np.random.default_rng(0)
    dummy = {k: rng.random(12) for k in SERIES_NO_LLAMA + ["llama_probabilities"]}
    return list(build_features(dummy, include_llama=True, posneg_source="llama"))


def theory_columns(include_llama=False):
    """{theory: [column names]} by name, so dropping Llama cannot shift indices."""
    names = full_layout_names()
    dropped = set(names[:N_LLAMA_COLS]) if not include_llama else set()
    return {t: [names[i] for i in idx if names[i] not in dropped]
            for t, idx in THEORY_INDEX.items()}


def expected_columns(include_llama=False):
    names = full_layout_names()
    return names if include_llama else names[N_LLAMA_COLS:]
