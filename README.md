# The artifact floor in subgroup fairness evaluation

When a reference standard is imperfect and disease prevalence differs between
demographic groups, a benchmark reports a subgroup performance gap for a model
that is **exactly equally good in both groups**. This repository quantifies that
gap, measures the reader accuracy that drives it on real data, and tests the
assumption the whole construction rests on.

- **Live interactive demo:** <https://artifact-floor.pages.dev>
- **Write-up:** [`note.html`](note.html) (open locally, or the demo above)
- Companion to **VERITAS**, a clinical-AI validation harness that retains the
  individual reader reads this analysis requires — most pipelines collapse them
  to a single consensus label and discard the rest.

## Attribution — what is and isn't new here

The mechanism is **not new**. Biesheuvel C, Irwig L, Bossuyt P. *Observed
differences in diagnostic test accuracy between patient subgroups: is it real or
due to reference standard misclassification?* Clin Chem. 2007;53(10):1725-9
states it directly: *"sensitivity will spuriously appear higher and specificity
spuriously lower in the patient subgroups with the higher prevalence, merely
because the reference standard is imperfect."* Bossuyt authored the STARD
reporting standard — this is mainstream diagnostic-accuracy methodology.

That paper does **not** quantify the effect, presents **no** empirical data, and
never mentions machine learning, AI, or algorithmic fairness — it predates that
literature. The medical-AI fairness field, which computes subgroup metrics across
groups whose prevalence routinely differs twofold, appears never to have cited
it.

So the contribution is **quantification, a design rule, and bridging two
literatures that share an object and have never met** — not discovery.

## Files

| File | Purpose |
|---|---|
| `index.html` | The interactive demo (self-contained; served live at the URL above). |
| `floor.py` | Core maths. Pure functions: reference quality, apparent accuracy, artifact floor, readers required. |
| `test_floor.py` | 14 tests, including a 400,000-sample Monte Carlo that re-derives the closed form from simulated readers. |
| `results.py` | Regenerates every headline number. |
| `parse_lidc.py` | Extracts a K=4 reader × case binary matrix from the LIDC-IDRI annotation XMLs. |
| `lidc_analysis.py` | Latent-class fit for reader accuracy + goodness-of-fit test of conditional independence. |
| `plotdata.py` | SVG coordinates for the decay figure in the write-up. |
| `note.html` | The write-up. |

## Reproduce

```sh
python -m venv .venv
.venv/bin/pip install -r requirements.txt

.venv/bin/pytest test_floor.py -q     # 14 passed
.venv/bin/python results.py           # closed-form + simulation numbers
```

For the real-data half, fetch LIDC-IDRI's annotations (9 MB, no registration —
the image volumes are *not* needed):

```sh
mkdir -p data/lidc_xml
curl -L -o data/LIDC-XML-only.zip \
  https://www.cancerimagingarchive.net/wp-content/uploads/LIDC-XML-only.zip
unzip -q -o data/LIDC-XML-only.zip -d data/lidc_xml

.venv/bin/python parse_lidc.py        # -> data/lidc_reads.csv  (1016 scans × 4 readers)
.venv/bin/python lidc_analysis.py     # add --bootstrap for the distribution-free null (~4 min)
```

`data/` is gitignored: LIDC-IDRI is CC BY 3.0 and must be cited rather than
redistributed here.

> Armato SG 3rd, et al. The Lung Image Database Consortium (LIDC) and Image
> Database Resource Initiative (IDRI): a completed reference database of lung
> nodules on CT scans. Med Phys. 2011;38(2):915-31.

## Caveats that belong next to any number from this code

- **Conditional independence is assumed by `floor.py`, and it is false in
  imaging.** Readers looking at the same degraded image err together. Correlated
  error makes the constructed reference worse, so every floor here is a **lower
  bound**.
- **LIDC's reads are dependent by protocol.** Phase 2 of its two-phase design let
  each radiologist see the others' anonymised marks, and the released
  annotations are the phase-2 ones. A rejection of conditional independence on
  LIDC is therefore not a discovery about radiologists — it is a demonstration
  that the canonical public multi-reader dataset violates the assumption every
  consensus label built from it silently relies on.
- **The prevalence contrasts are illustrative.** LIDC's own prevalence is ~0.72;
  the 30%-vs-10% style contrasts pair *measured* reader accuracy with
  *hypothetical* subgroup prevalences. That combination is stated, not hidden.
- **No published finding is claimed to be wrong.** Whether any specific reported
  disparity is an artifact is an empirical question needing that study's reader
  data.
