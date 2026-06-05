"""
Language Identification using Character N-gram Naive Bayes
==========================================================

Approach: Multinomial Naive Bayes with Laplace (additive) smoothing
over character n-gram features (n=1 to 5).

References:
    Cavnar, W. B., & Trenkle, J. M. (1994). N-Gram-Based Text Categorization.
    Proceedings of SDAIR-94, 3rd Annual Symposium on Document Analysis
    and Information Retrieval, pp. 161-175.

    Manning, C. D., Raghavan, P., & Schutze, H. (2008).
    Introduction to Information Retrieval. Cambridge University Press.
    Chapter 13: Text Classification and Naive Bayes.

    The probabilistic scoring follows the standard Multinomial Naive Bayes
    formulation with log-probability accumulation for numerical stability,
    and softmax normalisation to produce calibrated probability outputs.
"""

import re
from collections import Counter
from math import log, exp


class CharNgramLanguageIdentifier:
    """
    Language identifier using character n-gram Multinomial Naive Bayes.

    Follows the scikit-learn API convention (fit / predict / predict_proba).

    Parameters
    ----------
    ngram_range : tuple (min_n, max_n)
        Range of n-gram sizes to extract. Default (1, 5).
    alpha : float
        Laplace smoothing parameter. Default 0.5 (Lidstone smoothing).
    """

    def __init__(self, ngram_range=(1, 5), alpha=0.5):
        self.ngram_range = ngram_range
        self.alpha = alpha
        self.lang_counts = {}
        self.total_counts = {}
        self.vocab = set()
        self.lang_priors = {}
        self.languages = []

    def _normalize(self, text):
        """Lowercase and normalise whitespace; pad with spaces for boundary n-grams."""
        text = text.lower()
        text = re.sub(r"\s+", " ", text)
        return f" {text.strip()} "

    def _extract_ngrams(self, text):
        """Extract all character n-grams in ngram_range from normalised text."""
        text = self._normalize(text)
        feats = Counter()
        for n in range(self.ngram_range[0], self.ngram_range[1] + 1):
            for i in range(len(text) - n + 1):
                feats[text[i:i + n]] += 1
        return feats

    def fit(self, texts, labels):
        """
        Train the model on a list of texts and corresponding language labels.

        Parameters
        ----------
        texts  : list of str  - training documents
        labels : list of str  - ISO 639-1 language codes (e.g. 'en', 'de')

        Returns
        -------
        self
        """
        self.languages = sorted(set(labels))
        self.lang_counts = {lang: Counter() for lang in self.languages}
        doc_counts = Counter(labels)

        for text, label in zip(texts, labels):
            feats = self._extract_ngrams(text)
            self.lang_counts[label].update(feats)
            self.vocab.update(feats.keys())

        self.total_counts = {
            lang: sum(c.values()) for lang, c in self.lang_counts.items()
        }
        total_docs = len(labels)
        self.lang_priors = {
            lang: log(doc_counts[lang] / total_docs)
            for lang in self.languages
        }
        return self

    def predict_proba(self, text):
        """
        Return a dict of {language_code: probability} for a given text.

        Uses log-probability accumulation for numerical stability, then
        softmax normalisation to produce probabilities summing to 1.

        High confidence: one language has probability > 0.85
        Medium confidence: top language has probability 0.60–0.85
        Low confidence: top language has probability < 0.60
        """
        feats = self._extract_ngrams(text)
        V = len(self.vocab) if self.vocab else 1

        scores = {}
        for lang in self.languages:
            score = self.lang_priors[lang]
            total = self.total_counts[lang]
            counts = self.lang_counts[lang]
            for ng, c in feats.items():
                # Laplace-smoothed probability
                p = (counts.get(ng, 0) + self.alpha) / (total + self.alpha * V)
                score += c * log(p)
            scores[lang] = score

        # Softmax normalisation (subtract max for numerical stability)
        m = max(scores.values())
        exps = {k: exp(v - m) for k, v in scores.items()}
        z = sum(exps.values())
        return {k: v / z for k, v in exps.items()}

    def predict(self, text):
        """Return the most likely language code for a given text."""
        probs = self.predict_proba(text)
        return max(probs, key=probs.get)

    def predict_with_confidence(self, text):
        """
        Return (language_code, language_name, confidence_label, probability).

        Confidence labels:
            high   — top probability > 0.85
            medium — top probability 0.60–0.85
            low    — top probability < 0.60
        """
        lang_names = {
            "en": "English", "de": "German", "fr": "French",
            "es": "Spanish", "it": "Italian", "nl": "Dutch",
            "pt": "Portuguese", "pl": "Polish", "sv": "Swedish",
            "tr": "Turkish"
        }
        probs = self.predict_proba(text)
        best_code = max(probs, key=probs.get)
        best_prob = probs[best_code]

        if best_prob > 0.85:
            confidence = "high"
        elif best_prob > 0.60:
            confidence = "medium"
        else:
            confidence = "low"

        return best_code, lang_names.get(best_code, best_code), confidence, best_prob


# ── Training corpus ────────────────────────────────────────────────────────
# Each language has 3 sentences covering different registers (review,
# academic, everyday), which gives the model a more robust character profile.

train_texts = [
    # English
    "This movie was wonderful and heartwarming. I loved the acting and story.",
    "Natural language processing has made remarkable progress in recent years.",
    "The weather today is pleasant and the sky is very blue outside.",
    # French
    "Le film était magnifique et très émouvant pour tout le monde entier.",
    "Le traitement du langage naturel a fait des progrès remarquables ces années.",
    "La météo aujourd'hui est agréable et le ciel est très bleu dehors.",
    # German
    "Das Buch war langweilig aber ich mochte den Stil der deutschen Sprache.",
    "Die Verarbeitung natürlicher Sprache hat erhebliche Fortschritte gemacht in Jahren.",
    "Das Wetter heute ist sehr schön und die Sonne scheint hell draußen heute.",
    # Spanish
    "La película fue maravillosa y muy emocionante para todos los espectadores hoy.",
    "El procesamiento del lenguaje natural ha avanzado notablemente en años recientes.",
    "El tiempo hoy es muy agradable y el cielo está muy azul y despejado afuera.",
    # Italian
    "Il film era magnifico e molto commovente per tutto il pubblico presente oggi.",
    "L'elaborazione del linguaggio naturale ha fatto progressi notevoli negli ultimi anni.",
    "Il tempo oggi è molto bello e il cielo è molto azzurro e sereno fuori.",
    # Dutch
    "De film was geweldig en zeer ontroerend voor het hele publiek aanwezig daar.",
    "Verwerking van natuurlijke taal heeft opmerkelijke vooruitgang geboekt de afgelopen jaren.",
    "Het weer vandaag is erg aangenaam en de lucht is erg blauw buiten vandaag.",
    # Portuguese
    "O filme foi maravilhoso e muito emocionante para todo o público presente hoje.",
    "O processamento de linguagem natural fez progressos notáveis nos últimos anos recentes.",
    "O tempo hoje é muito agradável e o céu está muito azul e limpo lá fora.",
    # Polish
    "Ten film był wspaniały i bardzo wzruszający dla całej widowni obecnej tam.",
    "Przetwarzanie języka naturalnego poczyniło znaczne postępy w ostatnich latach tutaj.",
    "Pogoda dzisiaj jest bardzo przyjemna i niebo jest bardzo niebieskie na zewnątrz.",
    # Swedish
    "Den här filmen var underbar och mycket rörande för hela publiken närvarande där.",
    "Naturlig språkbehandling har gjort märkvärda framsteg under de senaste åren här.",
    "Vädret idag är mycket behagligt och himlen är mycket blå och klar utomhus idag.",
    # Turkish
    "Bu film harikaydı ve tüm izleyiciler için çok duygu doluydu gerçekten çok.",
    "Doğa dil işleme son yıllarda dikkate değer ilerlemeler kaydetti araştırmalarda.",
    "Bugün hava çok güzel ve gökyüzü çok mavi ve açık dış alanda burada.",
]

train_labels = (
    ["en"] * 3 + ["fr"] * 3 + ["de"] * 3 + ["es"] * 3 + ["it"] * 3 +
    ["nl"] * 3 + ["pt"] * 3 + ["pl"] * 3 + ["sv"] * 3 + ["tr"] * 3
)


# ── Train the model ────────────────────────────────────────────────────────

detector = CharNgramLanguageIdentifier(ngram_range=(1, 5), alpha=0.5)
detector.fit(train_texts, train_labels)


# ── Evaluation on held-out test sentences ─────────────────────────────────

test_cases = [
    ("en", "I really enjoyed this film and the performances were outstanding."),
    ("fr", "C'etait un bon repas avec des amis dans un restaurant sympa."),
    ("de", "Der Film war grossartig und die Schauspieler waren wunderbar gut."),
    ("es", "Me gusto mucho la pelicula y las actuaciones fueron excelentes hoy."),
    ("it", "Mi e piaciuto molto il film e le interpretazioni erano eccellenti."),
    ("nl", "Ik vond de film erg mooi en de acteurs speelden heel goed samen."),
    ("pt", "Gostei muito do filme e as atuacoes foram excelentes e muito boas."),
    ("pl", "Bardzo podobal mi sie ten film i gra aktorow byla znakomita calkowicie."),
    ("sv", "Jag gillade verkligen den har filmen och skadespelarna var fantastiska."),
    ("tr", "Bu filmi gercekten sevdim ve oyuncular muhtesem bir is cikardi sahnede."),
    # Edge cases
    ("en", "Ok."),          # very short — low confidence expected
    ("de", "Das ist interessant!"),  # short but clear
]

print("=" * 70)
print(f"{'GOLD':>4}  {'PRED':>4}  {'PROB':>6}  {'CONF':>7}  TEXT")
print("=" * 70)

correct = 0
evaluated = 0

for gold, text in test_cases:
    code, name, confidence, prob = detector.predict_with_confidence(text)
    match = "v" if code == gold else "x"
    display = text[:48] + "..." if len(text) > 48 else text
    print(f"{match} {gold:>4}  {code:>4}  {prob:>6.3f}  {confidence:>7}  {display}")
    if len(text.strip()) >= 10:
        evaluated += 1
        if code == gold:
            correct += 1

print("=" * 70)
print(f"Accuracy on evaluated examples: {correct}/{evaluated} "
      f"({100 * correct / evaluated:.0f}%)\n")


# ── Interactive demo ───────────────────────────────────────────────────────

print("Demo predictions:")
print("-" * 50)

demo = [
    "I really enjoyed this film.",
    "C'etait un bon repas.",
    "Der Film war grossartig.",
    "La pelicula fue maravillosa.",
    "Questo e davvero interessante.",
]

for text in demo:
    code, name, confidence, prob = detector.predict_with_confidence(text)
    print(f"  '{text}'")
    print(f"  → {name} ({code})  [{confidence} confidence, p={prob:.3f}]\n")
