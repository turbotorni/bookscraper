"""A-priori analysis: are Gutenberg subject tags linked to popularity?

DTU 02807 project, A-priori part. Everything in one file:
  Part 1  the A-priori algorithm, implemented from scratch
  Part 2  baskets, label rules and the checks (held-out authors, chance, tag count)
  Part 3  the full analysis, printed section by section

One basket = one book. Items = the parts of the book's Gutenberg subject
headings (split on ' -- ') plus one label item: label=popular (top 25% most
downloaded books over all books) or label=not_popular.

Data: books_metadata.jsonl.gz (books without full texts, 2 MB). If it is
missing, it is built once from books_with_text.jsonl.gz.
Run:  python apriori_full.py
"""
import gzip
import json
import math
import os
import random
from itertools import combinations

from scipy.stats import fisher_exact, spearmanr


# =====================================================================
# PART 1: THE A-PRIORI ALGORITHM (from scratch)
# =====================================================================


def singleton_count(baskets):
    """Count in how many baskets each item occurs.

    Every item is stored as a tuple of length 1, e.g. ('nouns=high',),
    so that it looks the same as the sets we create later.
    """
    table = {}
    for basket in baskets:
        for item in set(basket):           # count each item once per basket
            key = (item,)
            if key in table:
                table[key] += 1
            else:
                table[key] = 1
    return table


def frequent_items(table, itemlist_len, min_support=0.01):
    """Keep only the itemsets that occur in at least support * itemlist_len baskets.

    support=0.01 gives your original threshold of 1% (itemlist_len / 100).
    To think in book counts, pass min_support = n_books_wanted / itemlist_len.
    """
    # The tiny tolerance is there because n * (20 / n) can come out as
    # 20.000000004 in floating point, which would wrongly drop a set seen in exactly 20 baskets.
    freq = itemlist_len * min_support - 1e-9
    freq_items = {}
    for item in table:
        if table[item] >= freq:
            freq_items[item] = table[item]  # keep the count, we need it for the rules
    return freq_items


def list_pairs(itemlist, k=2):
    """All k-sized combinations of the items, each as a sorted tuple."""
    itemlist = sorted(itemlist) # sorted, so every set is written the same way
    pairs = []
    for pair in combinations(itemlist, k):
        pairs.append(pair)
    return pairs


def subsets_frequent(pair, freq_items):
    """The A-priori check: a set can only be frequent if every subset one item smaller is frequent."""
    size = len(pair)
    for subset in combinations(pair, size - 1):
        if subset not in freq_items:
            return False # one rare subset is enough to skip it
    return True


def frequent_pairs(baskets, freq_items, k=2, support=0.01):
    """Count the sets of size k and keep the frequent ones.

    freq_items: the frequent sets of size k-1 from the previous round
    With k=2 this does the same as your original version.
    """
    # Items that occur in at least one frequent smaller set.
    # Other items can never be part of a frequent set of size k.
    useful = set()
    for itemset in freq_items:
        for item in itemset:
            useful.add(item)

    table = {}
    for basket in baskets:
        items = []
        for item in set(basket):
            if item in useful:
                items.append(item)

        for pair in list_pairs(items, k):
            if subsets_frequent(pair, freq_items):
                if pair in table:
                    table[pair] += 1
                else:
                    table[pair] = 1
    return frequent_items(table, len(baskets), support)


def apriori(baskets, min_support=0.01, max_k=4):
    """Find all frequent itemsets up to size max_k.

    Returns one dictionary per size, e.g.
        result[1] = {('a',): 40, ('b',): 35, ...}
        result[2] = {('a', 'b'): 12, ...}
        result[3] = {('a', 'b', 'c'): 5, ...}
    """
    counts = singleton_count(baskets)
    items = frequent_items(counts, len(baskets), min_support)

    result = {1: items}
    k = 2
    while k <= max_k:
        if len(result[k - 1]) == 0:
            break                          # nothing frequent left, so nothing bigger can be
        pairs = frequent_pairs(baskets, result[k - 1], k, min_support)
        result[k] = pairs
        k += 1

    return result

# =====================================================================
# PART 2: BASKETS, LABEL RULES AND CHECKS
# =====================================================================

POPULAR = 'label=popular'
NOT_POPULAR = 'label=not_popular'
LABELS = (POPULAR, NOT_POPULAR)


# ---------------------------------------------------------------- data

def make_cache(big_file, cache_file):
    """Copy the book table without the full texts (1.3 GB -> 2 MB), so later runs take seconds."""
    out = gzip.open(cache_file, 'wt', encoding='utf-8')
    with gzip.open(big_file, 'rt', encoding='utf-8') as f:
        for line in f:
            book = json.loads(line)
            book.pop('gutenberg_text_content', None)
            out.write(json.dumps(book) + '\n')
    out.close()


def load_books(cache_file):
    books = []
    with gzip.open(cache_file, 'rt', encoding='utf-8') as f:
        for line in f:
            books.append(json.loads(line))
    return books


# ---------------------------------------------------------------- baskets

def split_subject(subject):
    """'Animals -- Juvenile fiction' -> ['Animals', 'Juvenile fiction'].

    Full headings are too specific (most occur in only 1-2 books);
    their parts are shared by many books, so A-priori can find patterns.
    """
    parts = []
    for part in subject.split(' -- '):
        part = part.strip()
        if part != '':
            parts.append(part)
    return parts


def book_tags(book):
    """The set of subject parts of one book (a set, so each part counts once)."""
    tags = set()
    for subject in book['gutenberg_subjects']:
        for part in split_subject(subject):
            tags.add(part)
    return tags


def popularity_threshold(books, top_share=0.25):
    """Download count at the 75th percentile over ALL books (for top_share=0.25).

    Books at or above it are 'popular'. A percentile instead of the mean,
    because a few hugely downloaded books pull the mean far up.
    """
    downloads = []
    for book in books:
        downloads.append(book['gutenberg_Downloads'])
    downloads.sort()
    # Position of the 75th percentile in the sorted list (lowest value of the top 25%).
    position = int((1 - top_share) * len(downloads))
    return downloads[position]


def label_item(book, threshold):
    # 'at or above', so all books tied at the cutoff get the same label
    if book['gutenberg_Downloads'] >= threshold:
        return POPULAR
    return NOT_POPULAR


def make_baskets(books, threshold):
    """One basket per book: its tags plus its label item (label is always last)."""
    baskets = []
    for book in books:
        basket = sorted(book_tags(book))
        basket.append(label_item(book, threshold))
        baskets.append(basket)
    return baskets


def basket_label(basket):
    for item in basket:
        if item in LABELS:
            return item
    return None


def print_itemset_sizes(result):
    for k in result:
        print('  size', k, ':', len(result[k]), 'frequent itemsets')


# ---------------------------------------------------------------- rules

def class_rules(freq_itemsets, n_baskets, labels=LABELS):
    """Turn every frequent itemset that contains a label into a rule {tags} -> label.

    support    = share of all books that have the tags AND the label
    confidence = share of books with the tags that have the label
    lift       = confidence / overall share of the label (1 = no link)
    """
    # The overall share of each label is the baseline that lift compares against.
    label_share = {}
    for label in labels:
        if (label,) in freq_itemsets[1]:
            label_share[label] = freq_itemsets[1][(label,)] / n_baskets

    rules = []
    for k in freq_itemsets:
        if k < 2:
            continue                       # a rule needs at least one tag and the label
        for itemset in freq_itemsets[k]:
            count = freq_itemsets[k][itemset]
            label = None
            tags = []
            for item in itemset:
                if item in labels:
                    label = item
                else:
                    tags.append(item)
            if label is None:
                continue                   # tags only, says nothing about popularity
            tags = tuple(tags)             # still sorted, because itemset was sorted
            # The tags alone are a subset of a frequent set, so A-priori has counted them.
            tag_count = freq_itemsets[k - 1][tags]
            confidence = count / tag_count
            rule = {
                'tags': tags,
                'label': label,
                'count': count,
                'tag_count': tag_count,
                'support': count / n_baskets,
                'confidence': confidence,
                'lift': confidence / label_share[label],
            }
            rules.append(rule)
    return rules


def rule_lift(rule):
    return rule['lift']


def rule_confidence(rule):
    return rule['confidence']


def sort_by_lift(rules):
    return sorted(rules, key=rule_lift, reverse=True)


def prune_long_rules(rules, min_gain=1.1):
    """Drop {A, B} -> label if it is not clearly better than a shorter rule.

    'Clearly better' = lift at least min_gain times the lift of every shorter
    rule with a subset of its tags. Otherwise the extra tag adds nothing and
    the shorter rule says the same thing more simply.
    """
    # Look-up table so we can find the shorter rules quickly.
    by_key = {}
    for rule in rules:
        by_key[(rule['tags'], rule['label'])] = rule

    kept = []
    for rule in rules:
        keep = True
        n_tags = len(rule['tags'])
        size = 1
        while size < n_tags and keep:
            for sub_tags in combinations(rule['tags'], size):
                shorter = by_key.get((sub_tags, rule['label']))
                # A shorter rule always exists: its itemset is a subset of a frequent set.
                if shorter is not None and rule['lift'] < min_gain * shorter['lift']:
                    keep = False
                    break
            size += 1
        if keep:
            kept.append(rule)
    return kept


def select_rules(rules, label, min_lift):
    """The rules for one label whose lift passes the threshold, best first."""
    selected = []
    for rule in rules:
        if rule['label'] == label and rule['lift'] >= min_lift:
            selected.append(rule)
    return sort_by_lift(selected)


def mine_rules(baskets, min_books, max_k, min_gain):
    """Full pipeline on one set of baskets: frequent itemsets -> pruned label rules."""
    min_support = min_books / len(baskets)
    result = apriori(baskets, min_support, max_k)
    rules = class_rules(result, len(baskets))
    return result, prune_long_rules(rules, min_gain)


def print_rules(rules, n=10):
    print(f"{'tags':60s} {'label':18s} {'books':>5s} {'supp':>6s} {'conf':>5s} {'lift':>5s}")
    shown = 0
    for rule in rules:
        if shown == n:
            break
        tags = ' + '.join(rule['tags'])
        print(f"{tags[:60]:60s} {rule['label']:18s} {rule['count']:5d} "
              f"{rule['support']:6.3f} {rule['confidence']:5.2f} {rule['lift']:5.2f}")
        shown += 1


def rule_test_order(rule):
    """Sort key for tested rules: smallest held-out p first, ties broken by larger held-out lift.

    The p-value accounts for both the size of the effect and how many held-out
    books back it, so the most clearly confirmed rules come first.
    """
    lift = rule['test_lift']
    if math.isnan(lift):                   # no held-out books with these tags: last among ties
        lift = -1.0
    return (rule['test_p'], -lift)


def sort_by_test_p(tested_rules):
    return sorted(tested_rules, key=rule_test_order)


def rules_to_markdown(tested_rules, bonferroni_alpha):
    """Report table: train numbers next to the held-out numbers, one numbered row per rule."""
    lines = [
        f'| # | Tags | Train books | Support | Confidence | Lift (train) | Held-out books '
        f'| Lift (held-out) | p (held-out) | Bonferroni ({bonferroni_alpha:.2g}) |',
        '|---:|---|---:|---:|---:|---:|---:|---:|---:|:---:|',
    ]
    number = 1
    for rule in tested_rules:
        tags = ' + '.join(rule['tags'])
        if rule['significant']:
            mark = 'yes'
        else:
            mark = 'no'
        lines.append(f"| {number} | {tags} | {rule['count']} | {rule['support']:.4f} | "
                     f"{rule['confidence']:.2f} | {rule['lift']:.2f} | {rule['test_books']} | "
                     f"{rule['test_lift']:.2f} | {rule['test_p']:.2g} | {mark} |")
        number += 1
    return '\n'.join(lines)


# ---------------------------------------------------------------- check 1: correctness

def brute_force_counts(baskets, k):
    """Count every k-sized itemset by listing all of them, with no pruning at all."""
    table = {}
    for basket in baskets:
        items = sorted(set(basket))
        for itemset in combinations(items, k):
            if itemset in table:
                table[itemset] += 1
            else:
                table[itemset] = 1
    return table


def check_against_brute_force(baskets, min_support, max_k):
    """A-priori must find exactly the same frequent itemsets, with the same counts."""
    result = apriori(baskets, min_support, max_k)
    all_equal = True
    for k in range(1, max_k + 1):
        brute = frequent_items(brute_force_counts(baskets, k), len(baskets), min_support)
        mine = result.get(k, {})
        same = (brute == mine)
        print(f'  size {k}: apriori {len(mine):6d}, brute force {len(brute):6d}, identical: {same}')
        if not same:
            all_equal = False
    return all_equal


# ---------------------------------------------------------------- check 2: held-out authors

def author_key(book):
    # Books without an author each get their own key, so they are not lumped together.
    if book['gutenberg_Author'] is None or book['gutenberg_Author'] == '':
        return 'unknown-' + str(book['gutenberg_id'])
    return book['gutenberg_Author']


def split_by_author(books, test_share=0.3, seed=0):
    """Split books into train and test so all books by one author land on the same side.

    Otherwise a prolific popular author (e.g. Twain) would be on both sides and
    a rule could 'generalise' simply by recognising the author.
    """
    groups = {}
    for book in books:
        key = author_key(book)
        if key not in groups:
            groups[key] = []
        groups[key].append(book)

    authors = sorted(groups)               # sorted first, so the shuffle is reproducible
    random.Random(seed).shuffle(authors)

    train = []
    test = []
    for author in authors:
        if len(test) < test_share * len(books):
            test.extend(groups[author])
        else:
            train.extend(groups[author])
    return train, test


def has_all_tags(basket_set, tags):
    for tag in tags:
        if tag not in basket_set:
            return False
    return True


def test_rules(rules, test_baskets, alpha=0.05):
    """Re-check each rule on the held-out books with a one-sided Fisher exact test.

    2x2 table:          label     not label
        has tags          a          b
        lacks tags        c          d
    'greater' asks: is the label more common among books with the tags?
    Bonferroni: we test many rules, so each must pass alpha / number of rules.
    """
    bonferroni_alpha = alpha / len(rules)
    tested = []
    for rule in rules:
        a = 0
        b = 0
        c = 0
        d = 0
        for basket in test_baskets:
            basket_set = set(basket)
            has_tags = has_all_tags(basket_set, rule['tags'])
            has_label = rule['label'] in basket_set
            if has_tags and has_label:
                a += 1
            elif has_tags:
                b += 1
            elif has_label:
                c += 1
            else:
                d += 1
        p_value = fisher_exact([[a, b], [c, d]], alternative='greater')[1]
        new_rule = dict(rule)
        new_rule['test_books'] = a + b
        if a + b > 0:
            new_rule['test_lift'] = (a / (a + b)) / ((a + c) / len(test_baskets))
        else:
            new_rule['test_lift'] = float('nan')   # no test book has these tags
        new_rule['test_p'] = p_value
        new_rule['significant'] = p_value < bonferroni_alpha
        tested.append(new_rule)
    return tested, bonferroni_alpha


def test_rule_set(rules, test_baskets, label=POPULAR):
    """One single test for the rules together: are held-out books that match
    at least one rule more often popular than the rest?

    Each rule alone is backed by few held-out books, so individual tests have
    little power. This pooled test asks the main question once, so no
    Bonferroni correction is needed.
    """
    a = 0
    b = 0
    c = 0
    d = 0
    for basket in test_baskets:
        basket_set = set(basket)
        matches = False
        for rule in rules:
            if has_all_tags(basket_set, rule['tags']):
                matches = True
                break
        has_label = label in basket_set
        if matches and has_label:
            a += 1
        elif matches:
            b += 1
        elif has_label:
            c += 1
        else:
            d += 1
    p_value = fisher_exact([[a, b], [c, d]], alternative='greater')[1]
    share_matched = a / (a + b)
    share_rest = c / (c + d)
    return a + b, share_matched, share_rest, p_value


# ---------------------------------------------------------------- check 3: chance estimate

def shuffle_labels(baskets, seed):
    """Same tags, but the labels are randomly re-assigned between books.

    This keeps the number of popular books and every tag count the same,
    but breaks any real link between tags and popularity.
    """
    labels = []
    for basket in baskets:
        labels.append(basket_label(basket))
    random.Random(seed).shuffle(labels)

    shuffled = []
    i = 0
    for basket in baskets:
        new_basket = []
        for item in basket:
            if item not in LABELS:
                new_basket.append(item)
        new_basket.append(labels[i])
        shuffled.append(new_basket)
        i += 1
    return shuffled


def chance_estimate(baskets, min_books, max_k, min_gain, min_lift, n_shuffles=20):
    """How many popular-rules pass the thresholds when labels are random?

    Bonferroni's principle: if this is close to the number we find on the real
    labels, our rules are probably coincidences.
    """
    counts = []
    for seed in range(n_shuffles):
        shuffled = shuffle_labels(baskets, seed)
        result, rules = mine_rules(shuffled, min_books, max_k, min_gain)
        counts.append(len(select_rules(rules, POPULAR, min_lift)))
    return counts


# ---------------------------------------------------------------- check 4: tag-count confound

def tag_count_check(books, threshold, max_bucket=7):
    """Do books with more subject headings tend to be more popular?

    Well-known books are often catalogued more thoroughly. If that drives
    popularity, any tag could look 'popular' just because it comes with many tags.
    Returns the Spearman correlation and the popular share per number of headings.
    """
    n_subjects = []
    downloads = []
    bucket_total = {}
    bucket_popular = {}
    for book in books:
        n = len(book['gutenberg_subjects'])
        n_subjects.append(n)
        downloads.append(book['gutenberg_Downloads'])
        bucket = min(n, max_bucket)        # lump together the few books with many headings
        bucket_total[bucket] = bucket_total.get(bucket, 0) + 1
        if label_item(book, threshold) == POPULAR:
            bucket_popular[bucket] = bucket_popular.get(bucket, 0) + 1

    rho, p_value = spearmanr(n_subjects, downloads)
    share_by_bucket = {}
    for bucket in sorted(bucket_total):
        share_by_bucket[bucket] = bucket_popular.get(bucket, 0) / bucket_total[bucket]
    return rho, p_value, share_by_bucket, bucket_total


def tag_share(baskets, tag, label=POPULAR):
    """How many books carry the tag, and the label share with and without it."""
    with_tag = 0
    with_tag_label = 0
    without_tag = 0
    without_tag_label = 0
    for basket in baskets:
        has_label = label in basket
        if tag in basket:
            with_tag += 1
            if has_label:
                with_tag_label += 1
        else:
            without_tag += 1
            if has_label:
                without_tag_label += 1
    return with_tag, with_tag_label / with_tag, without_tag_label / without_tag


# ---------------------------------------------------------------- optional: stability across splits

def stability_check(books, threshold, reference_rules, seeds, min_books, max_k,
                    min_gain, min_lift, top_n, test_share=0.3):
    """Repeat the author split with other seeds.

    For each seed: (1) held-out lift of the reference rules (found with seed 0),
    (2) the pooled test of that seed's own top rules, mined on that seed's train side.
    """
    lift_above_1 = {}
    for rule in reference_rules:
        lift_above_1[rule['tags']] = 0
    pooled_p = {}

    for seed in seeds:
        train_books, test_books = split_by_author(books, test_share, seed)
        train = make_baskets(train_books, threshold)
        test = make_baskets(test_books, threshold)

        tested, alpha = test_rules(reference_rules, test)
        for rule in tested:
            if rule['test_lift'] > 1:     # nan (no test books) counts as not above 1
                lift_above_1[rule['tags']] += 1

        result, rules = mine_rules(train, min_books, max_k, min_gain)
        own_top = select_rules(rules, POPULAR, min_lift)[:top_n]
        n_matched, share_matched, share_rest, p_value = test_rule_set(own_top, test)
        pooled_p[seed] = (share_matched, share_rest, p_value)
    return lift_above_1, pooled_p


def adjusted_lift(rule, books, baskets, share_by_bucket, max_bucket=7):
    """Observed popular share among books with the rule's tags, divided by the share
    we would expect from their number of headings alone.

    If this is close to 1, the rule is explained by the tag-count confound.
    """
    matched = 0
    popular = 0
    expected = 0.0
    i = 0
    for basket in baskets:
        if has_all_tags(set(basket), rule['tags']):
            matched += 1
            if basket_label(basket) == POPULAR:
                popular += 1
            bucket = min(len(books[i]['gutenberg_subjects']), max_bucket)
            expected += share_by_bucket[bucket]
        i += 1
    if matched == 0 or expected == 0:
        return float('nan')
    return (popular / matched) / (expected / matched)


# =====================================================================
# PART 3: RUN THE FULL ANALYSIS
# =====================================================================

BIG_FILE = 'books_with_text.jsonl.gz'
CACHE_FILE = 'books_metadata.jsonl.gz'   # same books, without the full texts

TOP_SHARE = 0.25   # 'popular' = top 25% most downloaded books
MIN_BOOKS = 15     # an itemset must occur in at least this many (training) books
MAX_K = 4          # at most 3 tags + the label
MIN_GAIN = 1.1     # a longer rule must beat each shorter one by 10% lift, otherwise keep the short one
MIN_LIFT = 1.5     # a 'popular' rule must make popularity at least 1.5x more likely (max possible: 4)
TEST_SHARE = 0.3   # share of books (split by author) held out for testing
SEED = 0
N_SHUFFLES = 20
TOP_N = 10
ERA_TAG = 'Early works to 1800'
STABILITY_SEEDS = [0, 1, 2, 3, 4]


def section(title):
    print()
    print('=' * 70)
    print(title)
    print('=' * 70)


def main():
    if not os.path.exists(CACHE_FILE):
        make_cache(BIG_FILE, CACHE_FILE)   # takes ~2 minutes, only needed once

    # ------------------------------------------------------------ 1. baskets
    section('1. Baskets')
    books = load_books(CACHE_FILE)
    threshold = popularity_threshold(books, TOP_SHARE)
    baskets = make_baskets(books, threshold)

    n_popular = 0
    for basket in baskets:
        if basket_label(basket) == POPULAR:
            n_popular += 1

    print('books:', len(books))
    print(f'cutoff (75th percentile of downloads): {threshold}')
    print(f'popular books (at or above the cutoff): {n_popular} ({n_popular / len(books):.2%}, ties move it slightly off 25%)')
    print('example basket:', baskets[0])

    # How many distinct tags exist, and how many tags a book has (label not counted).
    distinct_tags = set()
    total_tags = 0
    for book in books:
        tags = book_tags(book)
        total_tags += len(tags)
        for tag in tags:
            distinct_tags.add(tag)
    print(f'distinct tags: {len(distinct_tags)},  tags per book: {total_tags / len(books):.1f}')

    # ------------------------------------------------------------ 2. correctness
    section('2. Correctness: A-priori vs brute force')
    toy = [['a', 'b', 'c'], ['a', 'b'], ['a', 'c'], ['b', 'c'], ['a', 'b', 'c', 'd']]
    print('toy example, support 2 of 5 baskets:')
    print(apriori(toy, 2 / len(toy), 3))
    print('identical:', check_against_brute_force(toy, 2 / len(toy), 3))
    print()
    print('full data, support', MIN_BOOKS, 'books:')
    print('identical:', check_against_brute_force(baskets, MIN_BOOKS / len(baskets), MAX_K))

    # ------------------------------------------------------------ 3. support thresholds
    section('3. Frequent itemsets per support threshold (all books, descriptive)')
    for min_books in [10, 15, 20, 30, 50]:
        result, rules = mine_rules(baskets, min_books, MAX_K, MIN_GAIN)
        sizes = []
        for k in result:
            sizes.append(len(result[k]))
        print(f'min {min_books:2d} books: itemsets per size {sizes}, '
              f'popular rules with lift >= {MIN_LIFT}: {len(select_rules(rules, POPULAR, MIN_LIFT))}')

    # ------------------------------------------------------------ 4. mine on training authors
    section('4. Mine on training authors')
    train_books, test_books = split_by_author(books, TEST_SHARE, SEED)
    train = make_baskets(train_books, threshold)
    test = make_baskets(test_books, threshold)
    print('train books:', len(train), ' test books:', len(test))

    result_train, rules_train = mine_rules(train, MIN_BOOKS, MAX_K, MIN_GAIN)
    print('frequent itemsets on train:')
    print_itemset_sizes(result_train)

    popular_rules = select_rules(rules_train, POPULAR, MIN_LIFT)
    print('popular rules with lift >=', MIN_LIFT, ':', len(popular_rules))
    top_rules = popular_rules[:TOP_N]
    print()
    print_rules(top_rules, TOP_N)

    # ------------------------------------------------------------ 5. pooled test
    section('5. Main test: the top rules together on held-out authors (pooled)')
    n_matched, share_matched, share_rest, p_pooled = test_rule_set(top_rules, test)
    print(f'held-out books matching a top rule: {n_matched} of {len(test)}')
    print(f'popular among them: {share_matched:.1%}  vs  among the rest: {share_rest:.1%}')
    print(f'one-sided Fisher p = {p_pooled:.2g}')

    # ------------------------------------------------------------ 6. each rule
    section('6. Each rule on held-out authors')
    tested, bonferroni_alpha = test_rules(top_rules, test, alpha=0.05)
    print(f'Top {len(top_rules)} rules by training lift. Bonferroni alpha: 0.05 / {len(top_rules)} = {bonferroni_alpha:.4f}')
    print(rules_to_markdown(tested, bonferroni_alpha))

    section('6b. All rules, sorted by held-out evidence (report table)')
    tested_all, bonferroni_alpha_all = test_rules(popular_rules, test, alpha=0.05)
    tested_all = sort_by_test_p(tested_all)
    n_pass_all = 0
    n_lift_above_1_all = 0
    for rule in tested_all:
        if rule['significant']:
            n_pass_all += 1
        if rule['test_lift'] > 1:
            n_lift_above_1_all += 1
    print(f'{len(tested_all)} rules. Bonferroni alpha: 0.05 / {len(tested_all)} = {bonferroni_alpha_all:.4f}')
    print(f'held-out lift > 1: {n_lift_above_1_all},  pass Bonferroni: {n_pass_all}')
    print(f'Train books = training books with the tags that are popular (of {len(train)}); '
          f'held-out books = all test books with the tags (of {len(test)}).')
    print(rules_to_markdown(tested_all, bonferroni_alpha_all))

    # ------------------------------------------------------------ 7. chance estimate
    section("7. Chance estimate (Bonferroni's principle)")
    chance_counts = chance_estimate(train, MIN_BOOKS, MAX_K, MIN_GAIN, MIN_LIFT, N_SHUFFLES)
    chance_mean = sum(chance_counts) / len(chance_counts)
    print('rules passing on real labels:    ', len(popular_rules))
    print(f'rules passing on shuffled labels: mean {chance_mean:.1f}, max {max(chance_counts)} '
          f'(over {N_SHUFFLES} shuffles)')

    # ------------------------------------------------------------ 8. era tag
    section(f'8. The era tag: {ERA_TAG!r}')
    n_era, share_era, share_other = tag_share(baskets, ERA_TAG)
    print(f'books tagged {ERA_TAG!r}: {n_era}')
    print(f'popular among them: {share_era:.1%}  vs  without the tag: {share_other:.1%}')

    # ------------------------------------------------------------ 9. tag-count confound
    section('9. Tag-count confound')
    rho, p_rho, share_by_bucket, bucket_total = tag_count_check(books, threshold)
    print(f'Spearman correlation, number of headings vs downloads: rho = {rho:.3f} (p = {p_rho:.2g})')
    print('popular share by number of headings (7 = 7 or more):')
    for bucket in share_by_bucket:
        print(f'  {bucket}: {share_by_bucket[bucket]:.1%}  ({bucket_total[bucket]} books)')
    print()
    print('held-out lift, raw vs adjusted for number of headings:')
    for rule in tested:
        adjusted = adjusted_lift(rule, test_books, test, share_by_bucket)
        print(f"  {' + '.join(rule['tags'])[:45]:45s} raw {rule['test_lift']:.2f}   adjusted {adjusted:.2f}")

    # ------------------------------------------------------------ 10. stability
    section('10. Stability across author splits (optional check)')
    lift_above_1, pooled_by_seed = stability_check(books, threshold, top_rules, STABILITY_SEEDS, MIN_BOOKS,
                                                   MAX_K, MIN_GAIN, MIN_LIFT, TOP_N, TEST_SHARE)
    print('held-out lift > 1 in how many of', len(STABILITY_SEEDS), 'splits:')
    for rule in top_rules:
        print(f"  {' + '.join(rule['tags'])[:45]:45s} {lift_above_1[rule['tags']]}")
    print()
    print('pooled test per seed:')
    for seed in pooled_by_seed:
        share_m, share_r, p_value = pooled_by_seed[seed]
        print(f'  seed {seed}: {share_m:.1%} vs {share_r:.1%}, p = {p_value:.2g}')

    # ------------------------------------------------------------ 11. summary
    section('11. Summary for the report')
    n_significant = 0
    n_test_lift_above_1 = 0
    for rule in tested:
        if rule['significant']:
            n_significant += 1
        if rule['test_lift'] > 1:
            n_test_lift_above_1 += 1

    print(f'Label: top 25% most downloaded (cutoff {threshold} downloads, {n_popular / len(books):.2%} popular).')
    print(f'Pooled: {share_matched:.1%} popular among held-out books matching a top-{TOP_N} rule vs {share_rest:.1%} (p = {p_pooled:.2g}).')
    print(f'{len(popular_rules)} popular rules (lift >= {MIN_LIFT}) on training data; {chance_mean:.1f} expected by chance.')
    print(f'Top {len(tested)} rules on held-out authors: {n_test_lift_above_1} with lift > 1, '
          f'{n_significant} significant after Bonferroni (alpha {bonferroni_alpha:.4f}).')
    print(f'All {len(tested_all)} rules on held-out authors: {n_lift_above_1_all} with lift > 1, '
          f'{n_pass_all} significant after Bonferroni (alpha {bonferroni_alpha_all:.4f}).')
    print(f'{ERA_TAG!r}: {n_era} books, {share_era:.1%} popular vs {share_other:.1%}.')
    print(f'Tag count vs downloads: Spearman rho = {rho:.3f}; popular share {share_by_bucket[1]:.1%} (1 heading) '
          f'to {share_by_bucket[7]:.1%} (7+ headings).')


if __name__ == '__main__':
    main()
