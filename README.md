# ML Atlas

An interactive map for learning machine learning, from first principles through neural networks to building, fine-tuning and using large language models. Every concept is a lesson with plain-language explanations, formulas with every symbol defined, code you can run, interactive demos, a quiz and coding problems, all **in your browser**: no account, no installation and no server.

**[Open ML Atlas](https://markotofu.github.io/LLM-learning/)**

## Highlights

- **124 lessons on a concept map** in 8 branches, from the maths and Python you need to transformers, LLM applications and specializations, with three capstone projects. The map shows what every lesson builds on and what it unlocks.
- **Real Python in the browser.** 361 code samples run with Python and NumPy through [Pyodide](https://pyodide.org); 162 of them ask you to predict the output first.
- **272 practice problems** with a LeetCode-style editor: visible and hidden tests, hints and worked solutions.
- **See it move.** 28 interactive demos, 26 diagrams, 19 step-through walkthroughs of algorithms (five also run on your own data) and 157 charts computed from real experiments.
- **Practice that sticks.** 886 quiz questions, custom quizzes with 519 extra questions, a placement test that skips what you already know, flashcards for 687 glossary terms and spaced review of your mistakes.
- **Listen** to any lesson with your device's own voices, **search** everything with Ctrl+K, follow one of 10 **learning tracks**, and build 27 **sample projects** or read 31 documented **case studies**.
- **Private by design.** No sign-up, cookies or analytics: your progress stays in your browser, moves between devices as a file or a sync code, and the site works offline once loaded.

## What's inside

| | |
| --- | --- |
| **Concept map** | Three views of the prerequisite graph: a mind map, prerequisite lanes and an outline. Highlight the chain of prerequisites for any lesson, set a learning goal, zoom to one branch, hide finished branches, or colour lessons by progress in a heat map. Recommended (optional) prerequisites are drawn dotted. |
| **Lessons** | Why it matters, how it works, when to use it, common pitfalls and key takeaways, with worked examples, runnable code and quick checks along the way (about 1,000 words each). Every formula has a "where" legend for each symbol. Another 30 examples show the real library calls for tools the browser cannot run (PyTorch, Hugging Face, vLLM and others), marked "run locally". |
| **Demos and diagrams** | Sliders and plots for gradient descent, overfitting, k-NN, k-means, attention, tokenization, convolution, quantization, diffusion, the bias-variance trade-off, backpropagation and more; theme-aware diagrams of transformers, RAG pipelines, agents, the U-Net, LoRA and parallel training. Plots that take clicks also work from the keyboard. |
| **Step-through walkthroughs** | 19 algorithms one step at a time (gradient descent, k-NN, decision-tree splits, boosting, EM, an SVM, PCA, an RNN, Adam, attention, the KV cache, decoding, Q-learning, successive halving and more): an animated flowchart kept in step with the code, the formula with the current numbers, a legend for every symbol and a small plot. Change a setting and the run is recomputed; play at your own speed or in step with the read-aloud voice. |
| **Charts** | Loss curves, decision boundaries, precision and recall, scaling laws, attention cost and more, each with a table of the numbers and a description in words for screen readers. |
| **Quizzes** | Multiple choice, select all, true or false, fill in, ordering and matching, all with explanations. Passing a quiz and solving a problem completes a lesson. A setting can keep the answers to missed questions hidden, so you can try them again. |
| **Custom quizzes** | A quiz on any lessons, whole branches or your track, optionally with the lessons they build on. It mixes their own questions with extra questions found only there and reports your results by lesson, weakest first. |
| **Placement test** | A short adaptive test, chosen one question at a time along the prerequisite graph, that marks the lessons you already know so your path starts at the first gap. Every mark says why and can be undone. |
| **Review** | Flashcards for every glossary term, and every missed question, quick check or prediction back on a spaced schedule until it sticks. |
| **Read aloud** | Whole lessons or single sections, with formulas read in words, tables row by row and charts described. It uses only the voices on your device (the Web Speech API): no lesson text leaves the browser. |
| **Projects and case studies** | Projects to build on your own machine with real public data, each with steps to tick off and your own notes; case studies of machine learning in the real world (the Netflix Prize, AlexNet, Chinchilla, AlphaFold and others), each with its source. |
| **Playground** | A multi-file Python scratchpad with templates. Upload your own data (CSV, Excel, JSON, Parquet or text) and read it as `data/<file name>`; it never leaves your device. |
| **Progress** | XP, levels, streaks and achievements, saved in your browser. Export a file or a sync code and import it on another device: imports merge, so nothing is lost. |
| **Looks** | Two looks, Baroque (gold, clouds and serif type, after ceiling frescoes) and Classic, each with a light, a dark and a night theme. Installable as an app, and usable offline. |

### The branches

1. **Start Here**: what machine learning is.
2. **Math Foundations**: vectors and matrices, eigenvectors and the SVD, derivatives and the chain rule, matrix calculus, optimization theory, probability, statistics, statistical inference and A/B tests, entropy and cross-entropy, discrete maths.
3. **Python & Data**: Python essentials, NumPy, pandas, SQL and data engineering, data preparation, feature engineering, data visualization.
4. **Classical Machine Learning**: supervised learning, losses, maximum likelihood and Bayesian inference, gradient descent, linear and logistic regression, overfitting and generalization theory, regularization, evaluation, calibration and conformal prediction, cross-validation, data-centric ML, k-NN, trees and ensembles, SVMs, Gaussian processes, naive Bayes, clustering, PCA, graphical models, GLMs and survival analysis, scikit-learn, and an end-to-end capstone.
5. **Neural Networks & Deep Learning**: perceptrons, activations, MLPs, backpropagation, autograd, training loops, optimizers, normalization, PyTorch, CNNs, RNNs, embeddings, sequence-to-sequence models, distillation and pruning, self-supervised learning.
6. **Transformers & LLMs**: tokenization, attention, the transformer block, GPT and BERT, embeddings, decoding, pretraining and scaling laws, training at scale, efficient attention, state-space models, mixture of experts, multimodal models, fine-tuning, LoRA, RLHF and DPO, reasoning models, quantization, serving, AI hardware, and two capstones: a tiny GPT, and fine-tuning with LoRA.
7. **Building with LLMs**: AI engineering, prompting, vector search, RAG, agents and tool use, the Model Context Protocol, advanced agents, evaluation, LLMs in production, and a capstone: build and evaluate a RAG system.
8. **Specializations**: reinforcement learning and deep RL, generative and diffusion models, video, world models, robotics, vision transformers, detection and segmentation, speech and audio, graph neural networks, recommenders and ranking, time series, anomaly detection, causal inference, bandits, 3D vision, AI for science, interpretability, security and privacy, MLOps, responsible AI and AI governance.

## Run it on your computer

Open `index.html` in a browser (on Windows, double-click **`Open ML Atlas.bat`**), or start the small local server, which also enables offline mode and the installable app:

```bash
node serve.js          # or: npm start
```

Then open <http://localhost:8080>. The server also prints an address for a phone or tablet on the same network. The first Python run downloads the Python runtime (about 10 MB, from the jsDelivr CDN) once; everything else works without an internet connection.

## Publish your own copy

1. Fork or push this repository to GitHub (branch `main`).
2. In **Settings → Pages → Build and deployment**, set **Source** to **GitHub Actions**.
3. Every push to `main` runs the tests and, when they pass, publishes the site (`.github/workflows/deploy.yml`). The deploy step also writes a static page per lesson for search engines and link previews, and compiles the templates ahead of time so the published page can forbid `eval`.

There is no build step in development: the site is plain HTML, CSS and JavaScript, with Vue 3 vendored in `vendor/` and hash-based URLs, so it works under any sub-path.

## Your progress and privacy

- Progress, notes, code drafts and settings are saved in your browser (`localStorage`, key `mla.state.v1`); uploaded datasets stay in its IndexedDB storage. Nothing is sent to a server: the site has no backend, cookies or analytics.
- **Progress & Sync** exports a backup file or a sync code for another device; imports merge by default. Clearing the browser's site data erases local progress, so export a backup first.
- The Python runtime comes from the jsDelivr CDN, and reading Excel files fetches one package from PyPI; the site's host and those CDNs see ordinary request data, as for any website. The in-app privacy policy (`#/privacy`) has the details.

## Security

The page sets a Content-Security-Policy (in a `<meta>` tag, since GitHub Pages cannot send headers) that allows scripts only from the site itself and from jsDelivr for the Python runtime, with no inline scripts. The markdown renderer escapes all text and never passes raw HTML through, so notes and imported files are always shown as plain text, and links can only point to web pages or places inside the app. Imports are size-limited and checked before they are merged. Python runs in a Web Worker with no access to the page or to saved progress. `serve.js` serves only the files inside the project folder (no hidden files, no `node_modules`) and answers only GET and HEAD requests.

## Project structure

```text
index.html               the single page: content security policy, loading screen, scripts in load order
css/app.css              all styles: two looks with three themes each
vendor/                  Vue 3 (global build)
js/core/                 markdown renderer, syntax highlighter, state and sync, router, UI helpers,
                         progress and achievements, narration and the read-aloud player
js/engines/              prerequisite graph and map layouts, Python runner (Pyodide in a Web Worker),
                         quiz grading, spaced repetition, placement test
js/data/                 content: branches, lessons (concepts-*.js, loaded on demand), custom-quiz
                         questions (bank-*.js), projects and case studies, glossary, tracks
js/views/                Vue components: map, lessons, problems, playground, dashboard, quizzes,
                         and the demos, diagrams, walkthroughs and charts shown inside lessons
data/                    small synthetic practice datasets
sw.js, manifest.webmanifest   offline support and the installable app
serve.js                 zero-dependency local web server
tests/                   Node and CPython test suites, and Playwright browser tests
tools/                   authoring tools (lesson patches, lesson lookup, catalog builder, chart data)
                         and deploy-time tools (static lesson pages, template precompiling)
docs/                    content guide and roadmap
```

## Tests

Requirements: Node.js 18 or newer, and Python 3 with `numpy`, `pandas` and `scikit-learn`.

```bash
npm test             # Node and CPython suites, about a minute
npm run test:e2e     # browser tests (Playwright + Chromium): npm install, npx playwright install chromium
```

| Suite | Checks |
| --- | --- |
| `tests/content.test.js` | every lesson, quiz question, problem, demo, chart, glossary term and track is well formed; prerequisites exist; every formula has a symbol legend |
| `tests/problems.test.js` | in CPython: every reference solution passes its tests, every starter fails one, every code sample runs, and every "predict first" answer matches the real output |
| `tests/views.test.js` | every template compiles; hostile markdown (scripts, event handlers, `javascript:` links) comes out inert; export, import and merge round-trip, and malformed, oversized or prototype-polluting imports are rejected |
| `tests/graph.test.js` | the prerequisite graph and the map layouts |
| `tests/theme.test.js` | every text colour of every theme meets WCAG AA contrast |
| `tests/narrate.test.js` | every lesson can be read aloud, with no markdown or raw symbols left in the spoken text |
| `tests/walks.test.js` | every walkthrough runs under every setting and on generated data, with its plot labels in bounds and a legend for every symbol |
| `tests/placement.test.js` | the placement test's question pool, simulated learners and the known state's export and merge |
| `tests/serve.test.js` | the local server refuses path traversal, hidden files and non-GET requests, and sends its security headers |
| `tests/e2e/` | every lesson and page at phone width with a built-in accessibility check, plus quizzes, the placement test, the map, sync codes, read-aloud and the in-browser Python |

## Writing lessons

[docs/CONTENT_GUIDE.md](docs/CONTENT_GUIDE.md) describes the lesson format, markdown features (formulas with legends, callouts, tables), quiz types, the problem and test format, demos, diagrams and walkthroughs, and the checklist before a commit. Planned improvements are in [docs/ROADMAP.md](docs/ROADMAP.md).

## License

© 2026 markotofu. See [LICENSE](LICENSE):

- **Source code** (the app's JavaScript, HTML, CSS, tests and tools) is released under the **MIT License**.
- **Educational content** (lessons, quizzes, practice problems, lesson code samples, glossary and flashcards in `js/data/`) is **all rights reserved**: free for personal, non-commercial learning in the app, but not for republishing without permission.
- **Third-party software** (Vue in `vendor/`, and Pyodide with its Python packages loaded at run time) keeps its own license: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

The app's terms of use (`#/terms`) and privacy policy (`#/privacy`) live in `js/data/legal.js`. They are a plain-language starting point, not legal advice.
