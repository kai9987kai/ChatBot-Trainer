# ChatBot Trainer · Lexi Studio 3.0

An offline upgrade of Advanced Chatbot Research Hybrid v2.5. Open [index.html](index.html) in a modern browser or [download the standalone HTML](https://raw.githubusercontent.com/kai9987kai/ChatBot-Trainer/main/dist/LexiStudio.html) and open it locally. No server, account, package manager or network connection is required to chat, train or save models.

Lexi selects replies from examples. It can abstain when the match is weak. Its answer space is the set of responses available to the active neural model and the live dataset. It cannot compose new answers or check facts on the web.

## Try it in two minutes

1. In **Playground**, try “What is TF-IDF?” and open **Inspect**. Compare the nearest example, the actual TF-IDF cosine and the neural outputs. The ranking score also uses character matches and decision rules.
2. Ask about something the model has never seen. Choose **Teach answer** or **Correct**. Save the answer, then use the circular retry button. Exact retrieval picks up the edit immediately.
3. Change **Hybrid** to **Model only** to see the classifier in isolation. The composer also lets you choose retrieval alone or switch between loaded networks. Use **Advanced settings** to adjust the context window or turn off typo matching.
4. Open **Training** and select **Train large model**. After training, select **Distil to small model**. Both operations support stopping without replacing the previous model. Training results stay in memory. Save a checkpoint before closing the tab.
5. In **Evaluation**, select **43 new phrasings · challenge** and run a comparison. Move the confidence slider to see how many responses would be withheld. Exporting the report includes every scored example and all 21 thresholds.
6. Use **Models → Save model → Download single bundle** for a portable model, or save to a named IndexedDB checkpoint for this browser. The three-file export is also available. Some browsers require permission to save multiple downloads.

**Keyboard.** Enter sends a message and Shift + Enter inserts a newline. Escape closes a dialog or narrow-screen panel. On small screens use the panel icon for navigation and the sliders icon for inference controls.

## What carries over

| Original behaviour | Where it lives now |
| --- | --- |
| 43 starter pairs, manual teaching, cleanup, import, export and restore | Dataset, plus Teach and Correct in chat |
| TF-IDF, light stemming, n-grams, nearest neighbours and cosine inspection | Live sparse index and Inspect |
| Large network, small network, Adam, dropout, validation, training chart, early stop | Training and Training settings |
| Neural weight, threshold, top-k, retrieval, confidence gate, explanation and current-model-only switches | Playground → Inference |
| Rolling prompt history | Advanced settings. The default uses context for follow-ups. Always join recent prompts retains the v2 behaviour. |
| Model reset, IndexedDB, JSON/BIN/metadata import and export | Models |
| Training accuracy, self-evaluation, top matches, system messages | Models, Evaluation, Inspect, System log |
| CPU and WebGL | Local runtime. CPU is the default for small datasets. |

New workflows include conversation history and export, conflict review, one-step dataset undo, CSV/TSV and JSONL intake, single-file checkpoints, per-epoch metrics export, an active-model selector, comparison reports and a replayable confidence threshold.

## Data and compatibility

- Use an array of objects such as `[{"input":"hello","output":"Hi!"}]`. The parser accepts nested rawData, pairs, dataset, conversationalRawData, conversations, user/bot speaker turns, role/content messages, prompt/response pairs, JSONL and two-column CSV or TSV. Choose merge or replace after previewing counts. File imports are limited to 32 MiB. Very large files can strain a browser even below that limit.
- Treat replies as labels. To enable within-class validation, give multiple distinct prompts exactly the same reply. Contradictory replies to one prompt remain visible in the conflicts view. Exact retrieval chooses the first matching row until you resolve the conflict.
- Chat history, dataset edits and preferences are browser-local. Local runtime lets you clear saved conversations or disable history. Exports contain readable data. Model exports include both live and training examples, without chat threads or optimiser state. A chat export includes prompts, replies and the stored prediction details.
- Browser storage can be blocked, full or tied to a particular local file path. Save portable copies before moving files or clearing browser data. With custom data at startup, Lexi starts in retrieval mode so you can load or train a matching model. Named checkpoints are loaded explicitly.
- In the same origin the app reads the original dataset key and lists a read-only v2 checkpoint when available. Otherwise export your original model JSON, weights BIN and metadata JSON in v2.5, then use Models → Load model → Three-file import. The loader restores the original tokenizer and label order. New v3 exports should be reloaded in v3. The three filenames retain their v2-style names for familiarity.
- Loads validate the topology, feature mapping, dimensions, finite weights and a zero-input prediction before activation. New checkpoints use CRC32 to detect accidental file mix-ups. It provides no sender authentication. Older checkpoints have no checksum. The loader accepts sequential dense classifiers with the supported dropout and batch-normalisation layers. Limits include 64 MiB of float32 weights, 4 MiB of topology, 32 MiB of metadata and 128 MiB per bundle.

## Model and retrieval design

**Two independent snapshots.** The live index uses sparse inverted lists for word and character features. Training uses a fixed dataset, vocabulary, IDF table, label order and split. A change to the live dataset does not resize an already trained model. Distillation requires the same rows and order as the teacher. A stopped run discards its partial candidate.

**Learning.** Seed 42 controls initialisation, dropout, shuffle and within-label splitting. The split always leaves a training example per class. Only training prompts establish the neural feature map. The 384 → 192 → 96 teacher uses ReLU, batch normalisation, dropout and L2. The 96 → 48 student learns from a blend of teacher probabilities and hard labels. The default soft weight is 0.65. Checkpoints minimise hard-label cross-entropy on validation rows or on training rows when validation is unavailable. Training caps dense input elements at 32 million and bounds the estimated weight allocation. Browser CPU training runs on the main thread and yields between batches. Large individual batches can take time.

**Retrieval.** The raw cosine uses unit-normalised word TF-IDF. The fuzzy path discounts unknown words, combines character bigrams and trigrams with word similarity, and considers a second query stripped of common English question framing. It discounts some conflicting single-term substitutions. These heuristics can miss paraphrases, particularly outside English. The raw cosine and the adjusted ranking score are separate.

**Decision rule.** Exact live examples have priority with retrieval enabled. Otherwise the model and the highest ranked example per reply contribute a weighted score with reciprocal-rank decay on retrieval. Strong single-source evidence can override blending. Weak lexical support can cap a hybrid score. Model only bypasses retrieval completely. Confidence is a ranking signal and has no guarantee of calibration. With the gate off, an available weak candidate can be returned.

## Reproduced measurements

The bundled student was trained on the 43 original pairs using TensorFlow.js 4.13.0 on CPU. There were 180 features and 43 unique labels. Every label appeared once, so the starter fit has no held-out validation rows.

| Model | Parameters | Best epoch | Training cases correct |
| --- | ---: | ---: | ---: |
| Teacher | 167,659 | 53 of 55 | 43 / 43 |
| Student | 24,139 | 65 of 65 | 43 / 43 |

The student has 85.6% fewer parameters and 96,556 bytes of float32 weights. Running the included fit a second time with the pinned creation time reproduced the starter bundle byte for byte. The model is a small demonstration classifier. Training recall alone overstates how well it handles new prompts.

### Separate 43-question challenge

One independently written synthetic paraphrase per starter reply was prepared using only the original pairs. The author had no access to the routing code or predictions. No normalised prompt overlapped training or the live dataset. Answers are compared as exact strings. Alternative valid greetings can count as misses. This is a small project-specific diagnostic, with no claim of representative user accuracy.

| Path | Correct out of 43 | Wrong replies | Abstentions | Correct among answered |
| --- | ---: | ---: | ---: | ---: |
| Raw student | 26 | 17 | 0 | 26 / 43 |
| Retrieval, gate 0.35 | 15 | 0 | 28 | 15 / 15 |
| Hybrid, gate 0.35 | 17 | 1 | 25 | 17 / 18 |

The default gate favours caution. Replay the hybrid scores at 0.00 to see the trade-off in this sample. It would have answered all 43 with 29 exact matches. Changing the threshold after inspecting this set uses it for tuning. Test a tuned policy on fresh inputs.

The separate 22-prompt development suite covers 18 rephrasings and four unknown prompts. It informed routing changes. Treat its results as regression checks. Both suites use independent single-turn queries. The neural comparison is intentionally ungated. Validation mode uses neural predictions alone to avoid scoring a retrieval index that already contains the withheld prompts.

Full per-question reports and threshold sweeps are in **results/paraphrases.json** and **results/diagnostic.json**. The former records a custom test import. The benchmark test also verifies identical built-in challenge results.

## Build and verify

The supplied distribution already includes all runtime dependencies. From the repository root, run the Python 3 build after editing the sources. It writes identical copies to `index.html` and `dist/LexiStudio.html` without network access.

```sh
python build.py
```

Node.js is needed only for optional training reproduction and unit tests. The checked build used Node 24.24.0. Pinned seeds support same-backend comparisons. Different engines and hardware can produce different floating-point results.

```sh
node --test tests/corpus.test.cjs tests/neural.cjs
SOURCE_DATE_EPOCH=1798717169 node pretrain.cjs
python build.py
```

In PowerShell, set `$env:SOURCE_DATE_EPOCH = '1798717169'` before running `node pretrain.cjs`. Without this setting the bundle records the current time. Pretraining overwrites the bundled student in the source directory.

Browser checks require Python Playwright and Chromium. Testing used Python 3.12.16, Playwright 1.62.0 and Chromium 158 in Linux. Set CHROMIUM_PATH to an existing Chromium executable to use it instead of installing a browser with Playwright.

```sh
python -m pip install playwright==1.62.0
python -m playwright install chromium
python tests/storage.py
python tests/storage_migration.py tests/fixtures/v2.5.txt
python tests/ui_chat.py
python tests/ui_models.py
python tests/ui_training.py
python tests/benchmark.py
```

The original upload is retained as a test fixture. The migration test runs its actual v2.5 model constructors against the same local TensorFlow.js build. It compares 47 feature vectors and full prediction arrays per model before and after loading. All 94 comparisons matched exactly. This verifies input and inference compatibility for those models and prompts. It does not guarantee all behaviours on all devices. Width tests from 320 to 1920 pixels used Chromium emulation. Physical mobile devices and Safari were not tested.

## Files and dependencies

- **src/** contains the UI, canvas artwork, icons, training, retrieval and checkpoint modules.
- **vendor/** contains the bundled student, TensorFlow.js 4.13.0, Inter variable Latin font from Fontsource 6.0.2 and third-party licence notices. Lucide Static 1.98.0 icon paths are embedded in the source. The TensorFlow.js file matched the npm package byte for byte before the build removed its source map comment.
- **tests/** contains the unit tests, end-to-end checks and fixtures. **results/** contains the captured outputs.
- **SHA256SUMS** covers the application, source files, tests, dependencies and evidence included in this release. Run `sha256sum -c SHA256SUMS` from its root on a system with GNU coreutils.
