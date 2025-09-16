# bib_manager.py
# A script to load multiple .bib files, detect and filter duplicates,
# and perform word statistics including multi-word phrases and
# top-N term frequencies by section.

import argparse
import re
from collections import Counter

import bibtexparser
from bibtexparser.bwriter import BibTexWriter
from bibtexparser.bibdatabase import BibDatabase
from sklearn.feature_extraction import text
DEFAULT_STOP_WORDS = text.ENGLISH_STOP_WORDS  # built-in English stopwords

# Optional dependency for top-N word extraction
try:
    from sklearn.feature_extraction.text import CountVectorizer
except ImportError:
    CountVectorizer = None


def load_bib(file_path):
    """Load a .bib file and return its entries."""
    with open(file_path, 'r', encoding='utf-8') as bibfile:
        return bibtexparser.load(bibfile).entries


def find_duplicates(entries):
    """Detect duplicates by DOI or normalized title."""
    seen = {}
    duplicates = []
    for entry in entries:
        doi = entry.get('doi', '').strip().lower()
        title = re.sub(r"\W+", " ", entry.get('title', '').strip().lower())
        key = doi or title
        if not key:
            continue
        if key in seen:
            duplicates.append((entry.get('ID'), seen[key]))
        else:
            seen[key] = entry.get('ID')
    return duplicates, len(duplicates)


def filter_duplicates(entries):
    """Keep only the first occurrence of each unique DOI or title."""
    unique = {}
    filtered = []
    for entry in entries:
        doi = entry.get('doi', '').strip().lower()
        title = re.sub(r"\W+", " ", entry.get('title', '').strip().lower())
        key = doi or title or entry.get('ID')
        if key not in unique:
            unique[key] = True
            filtered.append(entry)
    return filtered


# ---------- NEW: plural-aware & hyphen/underscore-friendly matching ----------

def _plural_token_regex(token: str) -> str:
    """
    Build a regex for a single token that matches the singular form and a simple plural.
    Handles:
      - consonant+y -> (y|ies)     e.g., 'colony' -> 'colony' | 'colonies'
      - endings s/x/z/ch/sh -> es  e.g., 'class' -> 'class' | 'classes'
      - default -> optional 's'    e.g., 'wetland' -> 'wetland' | 'wetlands'

    If the token contains a hyphen (e.g., 'multi-spectral'), return the exact token
    escaped without trying to pluralize that hyphenated form.
    """
    t = token.lower()
    if "-" in t:
        return re.escape(t)

    if re.search(r"[^aeiou]y$", t):
        # city -> city | cities
        return re.escape(t[:-1]) + r"(?:y|ies)"
    if re.search(r"(?:s|x|z|ch|sh)$", t):
        # class -> class | classes ; marsh -> marsh | marshes
        return re.escape(t) + r"(?:es)?"

    # Default: optional trailing 's'
    return re.escape(t) + r"s?"


def _build_query_pattern(query: str) -> re.Pattern:
    """
    Turn a query (one or more space-separated tokens) into a regex that:
      - matches tokens with simple plural variants
      - matches tokens/phrases across non-word separators (spaces, punctuation, hyphens)
      - also treats underscores as separators
      - preserves word boundaries around the whole phrase

    Examples the pattern will match if query is "constructed wetland":
      constructed wetland
      constructed wetlands
      constructed-wetland
      constructed_wetland
    """
    tokens = query.strip().lower().split()
    if not tokens:
        # match nothing
        return re.compile(r"$a")

    token_patterns = [_plural_token_regex(tok) for tok in tokens]

    # Allow any run of non-word characters OR underscores between tokens.
    # \W matches spaces, punctuation, hyphens, quotes, etc., but NOT underscore.
    sep = r"(?:\W+|_+)"
    pattern = r"\b" + sep.join(token_patterns) + r"\b"

    # Precompile
    return re.compile(pattern)


def word_statistics(entries, queries):
    """Count number of entries containing each specified word or phrase at least once."""
    counts = Counter()
    # Precompile one regex per query (plural-aware, hyphen/underscore-friendly)
    compiled = {q: _build_query_pattern(q) for q in (q.lower() for q in queries)}

    for entry in entries:
        text_content = ' '.join(
            entry.get(f, '') for f in ['title', 'abstract', 'keywords']
        ).lower()

        for q, pat in compiled.items():
            if pat.search(text_content):
                counts[q] += 1
    return counts

# -----------------------------------------------------------------------------


# change top_n_words signature
def top_n_words(entries, field, n, stop_words=None, ngram_min=1, ngram_max=1):
    if CountVectorizer is None:
        raise ImportError("scikit-learn is required for top-N word extraction. Install via `pip install scikit-learn`.")
    texts = [entry.get(field, '') for entry in entries]
    vec = CountVectorizer(stop_words=stop_words, ngram_range=(ngram_min, ngram_max))
    X = vec.fit_transform(texts)
    sum_words = X.sum(axis=0)
    words = vec.get_feature_names_out()
    freqs = [(word, sum_words[0, idx]) for idx, word in enumerate(words)]
    return sorted(freqs, key=lambda x: x[1], reverse=True)[:n]


def main():
    parser = argparse.ArgumentParser(
        description='Manage .bib libraries: duplicate detection/filtering and word stats.'
    )
    parser.add_argument('bibfiles', nargs='+', help='Paths to input .bib files')
    parser.add_argument('--filter-duplicates', action='store_true', help='Remove duplicate entries')
    parser.add_argument('--stats', nargs='*', metavar='WORD_OR_PHRASE', help='Words or phrases to analyze')
    parser.add_argument('--top', type=int, metavar='N', help='Show top-N frequent words')
    parser.add_argument('--field', choices=['title', 'abstract', 'keywords'], default='abstract',
                        help='Field for top-N analysis')
    parser.add_argument('--stop-words', nargs='*', help='List of stop words to exclude from top-N')
    parser.add_argument('--output', '-o', help='Path to write filtered .bib output')
    parser.add_argument('--ngram-min', type=int, default=1, help='Minimum n-gram size for top-N (default: 1)')
    parser.add_argument('--ngram-max', type=int, default=1, help='Maximum n-gram size for top-N (default: 1)')

    args = parser.parse_args()

    # Load entries from all bib files
    entries = []
    for bf in args.bibfiles:
        entries.extend(load_bib(bf))

    # Detect duplicates
    duplicates, count_dup = find_duplicates(entries)
    if duplicates:
        print(f"Duplicates found: {count_dup}")
        for dup_id, orig_id in duplicates:
            print(f" - Entry '{dup_id}' is a duplicate of '{orig_id}'")
    else:
        print("No duplicates detected.")

    # Filter duplicates if requested
    if args.filter_duplicates:
        entries = filter_duplicates(entries)
        if args.output:
            db = BibDatabase()
            db.entries = entries
            writer = BibTexWriter()
            writer.indent = '    '
            with open(args.output, 'w', encoding='utf-8') as fout:
                fout.write(writer.write(db))
            print(f"Filtered .bib written to {args.output}")
        else:
            print("--output not specified; filtered entries not written to file.")

    # Perform word/phrase statistics if requested
    if args.stats:
        stats = word_statistics(entries, args.stats)
        print("\nWord/phrase occurrence statistics (documents containing each at least once):")
        for q in args.stats:
            key = q.lower()
            cnt = stats.get(key, 0)
            print(f" - '{q}': {cnt} documents")

    # Perform top-N word frequency if requested
    if args.top:
        stop_words = None
        if args.stop_words:
            # Case 1: built-in English stop words (with optional extras)
            if args.stop_words[0].lower() == "english":
                builtin = set(text.ENGLISH_STOP_WORDS)
                extras = set(args.stop_words[1:])  # any words after "english"
                stop_words = list(builtin.union(extras))

            # Case 2: stop words from file
            elif len(args.stop_words) == 1 and args.stop_words[0].endswith(".txt"):
                with open(args.stop_words[0], "r", encoding="utf-8") as f:
                    file_content = f.read()
                    stop_words = file_content.split()

            # Case 3: stop words directly in CLI
            else:
                stop_words = args.stop_words

        try:
            top_words = top_n_words(
                entries,
                args.field,
                args.top,
                stop_words,
                ngram_min=args.ngram_min,
                ngram_max=args.ngram_max
            )
            print(f"\nTop {args.top} words in '{args.field}':")
            for word, freq in top_words:
                print(f" - {word}: {freq}")
        except ImportError as e:
            print(e)


if __name__ == '__main__':
    main()
