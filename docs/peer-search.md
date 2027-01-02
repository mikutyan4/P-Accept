# How P-Accept finds comparable papers

**The update reduced some theory–method mismatches.** It did not improve citation retrieval over the same search without the contribution preference. Both versions retrieved more cited work than the earlier title-based search in the latest sample. These checks measure the catalog shortlist. PDF availability, venue and tier restrictions, duplicate removal and the final relevance audit can change the ten papers that reach review.

## How matching works

1. **Exact terms.** BM25 gives extra weight to distinctive title words and phrases while limiting the value of repetition.
2. **Abstract meaning.** For [ICLR 2026 and 2027](../DATA_SOURCES.md#offline-peer-search-indexes), search combines 60% BM25 with 40% similarity in a space learned from terms that occur together in accepted abstracts. Sentence cues divide the first 3,000 characters into research problem, method and evaluation, weighted 55%, 30% and 15%. Missing query parts drop out. Catalogs without an index use BM25 alone.
3. **Contribution.** The [matcher](../src/p_accept/peer_search.py) looks for a mathematical claim such as a new bound, or a proposed method with empirical validation. If one paper clearly signals theory and the other an empirical method, the match score is halved. The multiplier is a heuristic. A hybrid, an unclear abstract or a same-type match keeps its original score. The preference also applies to local PDF ranking and Stage 2 peer selection.

For example, a paper proving how quantization affects regression error retrieved an integer-only diffusion transformer implementation in second place. After the adjustment, the implementation fell outside the first 40. They share a technique but make different claims. The rule still allows a close match across types. It cannot guarantee ten peers of the same type.

The search runs locally without model calls. The inferred labels stay out of the blind review. The novelty rubric, the scoring weights and the target venue stay the same.

## Did the peer types improve?

We used the same title and abstract queries before and after the contribution adjustment. We measured how often the first ten contained at least one opposite-type paper, using evidence from the paper bodies independently of the abstract rules.

| Body-based check | Queries | Before | v4.3 |
|---|---:|---:|---:|
| Theory → empirical method, 2026 drafts vs 2027 accepts | 150 | 62 | 58 |
| Method → theory, same direction | 150 | 3 | 3 |
| Theory → empirical method, stricter 2027 vs 2026 check | 46 | 17 | 13 |
| Method → theory, stricter check | 150 | 0 | 0 |

The first check used numbered mathematical statements, section headings and tables. It excluded the learning theory area used for development. It missed some mixed-case experiment headings and included some hybrids as theory. The stricter follow-up reversed the years, required explicit proof text and additional numbered statements, and excluded bodies with tables or visible empirical markers from the theory group. We held the matcher fixed. The share of theory queries with an opposite match fell by 2.7 percentage points in the first check (95% interval −6.7 to +0.7) and 8.7 points in the stricter check (−17.4 to −2.2). The latter change amounts to four queries. The number of opposite slots changed less, from 24 to 22 out of 460. The two samples differ in both year and labeling criteria.

Two additional checks help interpret the result.

- In the 39 theory-oriented examples used to develop the rules, 16 queries had a likely method match before and two after. This estimate is optimistic because the examples and their abstract cues guided development.
- From 410 earlier peer papers, GPT and Gemini agreed consistently on the evidence type of 383. We ranked the ten nearest other papers within that subset, without tier balancing. Only nine queries were pure theory. Across their 90 slots, empirical matches fell from 21 to 13, hybrid matches rose from 55 to 60 and theory matches rose from 14 to 17. Seven of nine still had an empirical match. The archive measures model agreement on evidence, which can differ from the main contribution.

These are indirect checks. No author or expert rated the suitability of the pairs. Many papers are unclassified. The [aggregate evidence](../results/v43/contribution-search.json) includes slot counts, uncertainty and the archived label comparison.

## Did the search still find cited work?

A hit means a draft retrieved at least one paper it cited. We used each draft's title and abstract to query the 2027 accepted catalog. Only the test labels came from the bibliography. Each row counts hits among 300 drafts at ranks 1–10 (primary) and 1–40 (secondary).

| Search | Earlier 10 | Earlier 40 | Fresh 10 | Fresh 40 |
|---|---:|---:|---:|---:|
| Original TF-IDF on metadata | 73 | 129 | 78 | 125 |
| BM25 on the same metadata | 75 | 128 | — | — |
| BM25 with abstract terms | 81 | 156 | — | — |
| Hybrid before contribution adjustment | 86 | 165 | 99 | 154 |
| **v4.3 with contribution adjustment** | **83** | **163** | **97** | **153** |

On the fresh sample, v4.3 gained one top-ten hit and lost three against the unadjusted hybrid, a difference of −0.7 points (95% interval −2.0 to +0.7). Among the 12 queries flagged as theory, hits went from six to four. Against the original TF-IDF baseline, v4.3 gained 6.3 points in the first ten (+2.0 to +10.7) and 9.3 points in the first 40 (+4.7 to +14.3). The larger gains came from the earlier search changes. We used 10,000 paired bootstrap resamples of whole queries for these and the body-based intervals.

The earlier sample had 357 citations to 243 papers. The new sample had 371 citations to 238 papers. We matched unique titles of at least seven words in extracted bibliographies, excluding self-matches, duplicate and near-identical titles, and citations already named in the query. Each query required a detectable citation. We excluded all accepted 2027 papers as same-year queries, leaving a sample that can include withdrawals. This favors long titles and available preprints. A citation may identify a dataset or baseline, so these results cannot establish acceptance accuracy or transfer to ICML or ACL.

The [two exploratory samples](../results/v43/search.json) shared 18 queries. We excluded both exploratory sets before drawing the earlier 300 and all three sets before drawing the fresh 300.

## Reproduce offline

Use Bash with the project dependencies and `iclr-build` extra installed. Place the [archived files](../DATA_SOURCES.md#offline-peer-search-indexes) in `data/raw/iclr_pool`. The commands require Git history including `a5103de` and `f55f306`. Keep the temporary folder private because it contains paper IDs. The archived GPT/Gemini comparison requires separate private checkpoints.

```bash
pool="$PWD/data/raw/iclr_pool"
work=$(mktemp -d)
export P_ACCEPT_PRESETS_DIR="$PWD/data/presets"
mkdir "$work/old"
git archive a5103de src/p_accept | tar -x -C "$work/old"

evaluate_search() {
  local source=$1 sample=$2 year=$3
  shift 3
  PYTHONPATH="$source" python experiments/evaluate_peer_search.py \
    --pool "$pool" --out "$work/$sample" --ref-year "$year" "$@"
}

old="$work/old/src"
evaluate_search "$old" prior 2026 --freeze --size 150
evaluate_search "$old" same 2027 --freeze --size 100
evaluate_search "$old" confirm 2027 --freeze --size 300 --seed 43028 \
  --exclude "$work/prior/queries.json" --exclude "$work/same/queries.json"
evaluate_search "$old" fresh 2027 --freeze --size 300 --seed 43029 \
  --exclude "$work/prior/queries.json" --exclude "$work/same/queries.json" \
  --exclude "$work/confirm/queries.json"

for sample in prior same confirm fresh
do
  year=2027
  if [[ $sample == prior ]]
  then
    year=2026
  fi
  evaluate_search "$old" "$sample" "$year" --run baseline
  evaluate_search src "$sample" "$year" --run hybrid --ablation hybrid --compare baseline
  evaluate_search src "$sample" "$year" --run contribution --compare hybrid
  evaluate_search src "$sample" "$year" --run bm25_metadata --ablation metadata --compare baseline
  evaluate_search src "$sample" "$year" --run bm25_terms --ablation terms --compare baseline
done

mkdir "$work/hybrid"
git archive f55f306 src/p_accept data/presets | tar -x -C "$work/hybrid"
for sample in body strict
do
  args=(--pool "$pool" --out "$work/$sample")
  if [[ $sample == strict ]]
  then
    args+=(--strict)
  fi
  for phase in freeze baseline
  do
    PYTHONPATH="$work/hybrid/src" P_ACCEPT_PRESETS_DIR="$work/hybrid/data/presets" \
      python experiments/evaluate_contribution_search.py "${args[@]}" --run "$phase"
  done
  PYTHONPATH=src python experiments/evaluate_contribution_search.py "${args[@]}" --run updated
done
```
