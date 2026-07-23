# The artifact floor

An interactive research note from **VERITAS**, a clinical-AI validation harness.

When a diagnostic reference standard is imperfect and disease prevalence differs
between two subgroups, a fairness benchmark reports a performance gap for a model
that is *identical* in both groups — the **artifact floor**. Move the reader panel
and the subgroup prevalences and watch it move, grounded in real reader accuracy
measured on LIDC-IDRI. A reported gap beneath its floor has measured the labels,
not the model.

A single self-contained HTML file — inline CSS/JS, no external assets, no build
step. `index.html` is the page; Cloudflare Pages serves it as-is.

**Attribution.** The mechanism is established — Biesheuvel, Irwig & Bossuyt,
*Clin Chem* 2007;53(10):1725–9. What is new is the quantification, the
reader-count design rule, the floor at measured radiologist accuracy, and the
bridge to algorithmic fairness. Reader accuracy is estimated from LIDC-IDRI
(Armato et al., *Med Phys* 2011;38(2):915–31, CC BY 3.0). Correlated reader error
is assumed away, so every floor shown is a lower bound.
