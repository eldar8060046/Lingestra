# Sign library v2: taxonomy, variants, packages (design, approved decisions 2026-11-24)

Goal: users can create signs with labels, organise them in a Language > Category > Sub-category tree (create, rename, move, reorder, delete), export and import single signs, groups or whole categories as files (with the category tree and with landmark examples), and use imported signs for live recognition at once. No retraining: recognition is template matching (DTW), so a new sign is just new templates.

Decisions from the owner:
1. Levels: **Language -> Category (today's 21) -> optional user-made sub-categories.** One language exists today: "Emirati Sign Language" (ESL, id `lang_esl`). Further languages must be possible without redesign.
2. **One word can have several signs.** Each sign keeps its own examples; same-label signs are variants, not one pooled class.
3. **Optional passphrase** for the app database (default: no passphrase, free access) and optional passphrase per exported package.
4. **Packages contain the landmark files** (the full sign object: label, category path, examples, animation). An imported sign looks and works like any sign on the dashboard and can be switched on for live recognition immediately, no re-recording. Meant for users who cannot record examples for large dictionaries.

## A. Taxonomy (step 1)
- Store records in namespace `library`: `taxonomy` = `{nodes: {node_id: {name, parent, order, kind}}}` where `kind` is `language` (top level only) or `category`; `placement` = `{sign_id: node_id}` for signs that were moved or created (others fall back to their base category).
- Ids: `lang_esl` fixed; others `c_<12 hex>`. Names: reuse `_clean_text` (no `/`, `\`, control characters, max 40). Sibling names unique (case-insensitive, `norm_text`). Max depth: language + 4 levels.
- Migration on first open (idempotent): create `lang_esl`, one category node per distinct manifest category (21 today) under it, `My signs` created on demand. Dictionary signs without placement resolve by `(ESL, manifest category)`.
- API (Qt-free, on the GUI thread like the rest of the library): `tree()`, `add_node(parent, name)`, `rename_node`, `move_node(node, new_parent, index)`, `reorder`, `delete_node(node, move_signs_to=None)` (signs go to the parent or to "Unsorted"), `node_of(sign_id)`, `move_sign(sign_id, node_id)`, `move_signs(ids, node_id)` (one store write), `path_of(sign_id) -> tuple[str,...]`. Empty categories are allowed.
- Compatibility: `SignEntry.category` stays and equals the leaf node name; `SignEntry` gains `node_id`; `categories()` and `update(category="X")` keep working (setting a name finds or creates a top-level child of ESL).

## B. Variants: several signs for one word (step 5)
- Matcher class key becomes the **sign id** (variant); the label is what is output. Today the matcher pools all takes of one label string (`PersonalMatcher.set_templates`), which is wrong for genuinely different signs of one word.
- Suggestions and output collapse variants of one label to the best-scoring one. Learning from a correction adds the take to the variant that matched best.
- The library UI groups variants under one word. Adding a sign whose label already exists asks: "add as another example of an existing sign" or "add as a new variant".
- Needs a regression check on the existing matcher, recognizer, continuous and learning tests and on the dictionary accuracy report before and after, because dictionary labels are shared by 106 entries today (some may rely on pooling; `labels.MERGE_TO` merges two ids).

## C. Passphrase (step 6)
- Default: no passphrase (OS keyring or 0600 keyfile, as now). Settings: "Protect my signs with a passphrase" turns it on or off by re-keying the whole store (atomic, with a backup that is removed after verification). Asked at start when on; no recovery, and the dialog says so.
- Per package, independent of the app passphrase: "Protect this file with a passphrase" (scrypt key, authenticated encryption, same `cryptography` library as the store).

## D. Package format `.lsign` (steps 3 and 4)
- Zip, no pickle (`allow_pickle=False`). `manifest.json`: `format: "lingestra-signs"`, `format_version: 1`, `n_pts: 67`, app version, `encrypted: bool`, language and category tree for the exported signs, and per sign: `uid`, label, aliases, notes, category path (names), source, `active`, takes `[{file, fps, auto}]`, sha256 of each file.
- Scope: one sign, several signs, a category (sub-tree) or the whole library. Dictionary signs ARE included with their landmark animation as take 0 plus any user takes, so the package works on a computer without the dictionary files.
- Import: preview first (new signs, new categories, duplicates, size), then one batch call. New ids `u_<hex>`; `uid` and a take hash are kept so re-imports are detected and skipped. A dictionary sign that already exists locally (same dictionary id) is merged: only missing takes are added. Categories are matched by path and merged. Imported signs keep their `active` flag; the dialog offers "switch all on".
- Safety: validate with the existing `_check_window` and `_clean_text`; cap files, bytes and compression ratio; reject absolute or `..` paths. The old `export_user_signs` (plain `.npy` for training) stays untouched.
- Size: 1,244 dictionary clips are about 250 MB raw and about 110 MB packed. An optional float16 mode (about 46 MB) is a later, separate decision because its effect on accuracy is unmeasured.

## E. Fast refresh (step 7)
- `import_package` writes the store in batches and triggers one template refresh. Cache per-label calibration and decrypted takes so adding signs does not redo every label. Benchmark first (no timing numbers exist today).

## Build order
1. Taxonomy core (A) 2. Tree UI and category chooser 3. Package core (D, plain) 4. Import and export dialogs 5. Variants (B) 6. Passphrase (C) 7. Fast refresh (E). Every step keeps the existing tests green.
