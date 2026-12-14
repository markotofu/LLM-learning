# ML Atlas: notes for Claude

An interactive learning site, from ML basics to LLMs. It is static (GitHub Pages, no build step in development): a vendored Vue 3 global build, a hash router, Pyodide for in-browser Python and localStorage for progress. Every push to `main` runs CI, which also writes static lesson pages and precompiles the templates, then deploys to https://markotofu.github.io/LLM-learning/.

## Save tokens
- Do not read whole `js/data/*.js` files: they hold about 37,000 lines, up to 2,500 per file. Find things first, then read only the line range you need:
  - `node tools/lesson-info.js` lists every lesson (id, branch, file:line, counts);
  - `node tools/lesson-info.js <id>` prints one lesson's sections, with file:line for each;
  - `node tools/lesson-info.js --find <text>` searches lesson and section titles, text, code, problems and glossary.
- To inspect content in Node instead of parsing files: `const MLA = require('./tests/_load.js').load(); MLA.content.init();`, then `MLA.content.byId[id]`, `MLA.data.glossary`, `MLA.data.tracks`.
- `docs/HANDOFF.md` is a long session log, newest first, kept locally and not in the repository (it is git-ignored): read only its first section.
- Write multi-line scripts to a file in the scratchpad instead of inline `node -e` / `python -c`. The Bash tool can halve `\\` and decode `\u` even inside quoted heredocs: build backslashes with `chr(92)` or `String.fromCharCode(92)`, or edit with the Edit tool.

## Commands
- Run: `npm start` (node serve.js, port 8080), or the `ml-atlas` preview in `.claude/launch.json`. If the browser shows stale code, reload; if it persists, the dev server is probably down and the service worker is serving its cache.
- `npm test` runs graph, content, theme, views, serve, narrate, walks, placement and problems. Placement checks the placement test's question pool, simulated learners (how often they are marked wrongly) and the known state's export and merge. Walks runs every step-through walkthrough under every setting (arrows followed, plot bounds, overlapping labels, symbol legends). Narrate reads every lesson through `MLA.narrate` and fails on leftover markdown or symbols: when it flags new content, fix the rule in `js/core/narrate.js` rather than the lesson. Problems runs every reference solution (it must pass) and starter (it must fail) and every code sample in CPython, about 45 s. Limit it with `node tests/problems.test.js <id> …`; `MLA_SAMPLE_OUTPUT=out.json` saves each sample's output.
- `npm run test:e2e` (Playwright, about two minutes; downloads Pyodide from the CDN). It runs `tests/e2e/a11y.js`, a built-in accessibility check, on every lesson and page: give every control a name, every link an `href` (in-page actions: `href="#"` with `@click.prevent`), and every form field a label.
- `node --check <file>` after editing any JS file.
- After changing lessons: `node tools/build-catalog.js` (lesson-patch runs it; the content test fails when the catalog is stale) and, if a lesson's first sections moved, `node tools/legacy-sections.js`.

## Map
| Path | What |
| --- | --- |
| `index.html` | the only page: CSP, loading screen, and the script list in load order (the Node tests load the same list, with the lesson files in place of the catalog) |
| `css/app.css` | all styles. Top: theme tokens for six themes. Baroque look: `:root` Fresco, `[data-theme="dark"]` Vault, `[data-theme="darker"]` Lapis. Classic look: the same under `[data-style="classic"]` (Paper, Graphite, Midnight). End: "Fresco ornaments", every rule prefixed `:where(:root:not([data-style="classic"]))` |
| `js/core/` | `util.js` (markdown renderer, slug, seeded RNG, `projectKey`), `store.js` (state, export, import, merge), `router.js`, `ui.js` (icons, toasts, modal, `applyTheme(theme, style)`), `progress.js`, `gamification.js`, `mistakes.js`, `highlight.js`, `boot-theme.js`, `narrate.js` (lesson, formula and chart to spoken text), `speech.js` (read-aloud player: on-device voices, media keys, resume, up next), `datasets.js` (bundled and uploaded files Python can open as `data/<name>`; uploads live in IndexedDB and travel in `MLA.store.exportFull()`) |
| `js/engines/` | `python.js` (Pyodide worker, `MLA.python.exec`; writes referenced datasets into Python's file system), `quiz.js`, `graph.js` (prerequisite graph), `srs.js`, `placement.js` (placement test: the question pool `POOL`, adaptive choice over sampled knowledge states, what the answers imply; its header explains the model) |
| `js/data/` | `catalog.js` (generated lesson index, loaded with the page), `concepts-*.js` (lessons, loaded on demand; listed in order in `tools/content-files.json`), `bank-<branch>.js` (extra quiz questions per lesson, `MLA.data.quizBank`, seen only in custom quizzes; loaded by `MLA.content.ensureBank`), `projects.js` (case studies and sample projects, keyed by lesson id), `glossary.js`, `tracks.js`, `achievements.js`, `branches.js` (branches and `MLA.content`: stubs, `ensure`, merging; `ensure` also loads `js/views/walks*.js` with the first lesson that embeds a walkthrough, and registers their components with their precompiled templates), `legal.js`, `legacy-sections.js` (generated) |
| `js/views/` | `concept-view.js` (lesson page), `components.js`, `search.js` (Ctrl+K search), `charts.js`, `demos.js` and `demos-more.js` (canvas demos), `diagrams.js` (SVG diagrams), `walks.js` (step-through walkthroughs: animated flowchart, code, formula, plot, symbol legend, speeds and voice, your own data via `MLA.walkData`; its header documents `MLA.walk`), `walks-ml.js`, `walks-dl.js` and `walks-more.js` (the 19 walkthroughs), `problem-view.js`, `practice-view.js`, `map-view.js`, `profile.js` (settings), `dashboard.js`, `pages.js` (tracks, glossary, review, projects page), `quiz-view.js`, `playground.js`, `editor.js`, `placement-view.js` (the placement test page, `#/placement`: questions, results, undo), `quiz-builder.js` (custom quizzes, `#/quiz`: pick lessons, branches or a track, draw questions in turns, results by lesson) |
| `data/` | small synthetic practice datasets (`tools/make-datasets.py`) |
| `tools/` | `lesson-patch.js`, `lesson-info.js`, `build-catalog.js`, `legacy-sections.js`, `make-datasets.py`, `snapshots.js` and `precompile.js` (deploy-time), `check-links.js` (weekly workflow), `make-icons.js`, `visual-diff.js`, `charts/*.py` |
| `tests/` | `*.test.js` (Node), `_load.js` (loads the app in Node), `e2e/` (Playwright) |
| `docs/` | `CONTENT_GUIDE.md` (authoring rules: read before writing content), `ROADMAP.md`, and `HANDOFF.md` (local only) |

## Content model
- A concept has id, branch (start, math, code, ml, dl, llm, apps, spec), title, level, minutes, prereqs, tags, summary, why, objectives, sections, when, pitfalls, takeaways, quiz, problems and refs; capstones also have `checkpoints` (step, problem id, goal).
- Optional `cases` and `projects` come from `js/data/projects.js` (keyed by lesson id, attached in `MLA.content.init`); case studies must be real, documented events with a named source. A project's `practice` names a bundled dataset.
- Section types: `text` (md); `code` (md, code, after, predict, `run: false`, lang, timeoutSec); `demo` (a canvas demo name, `dg-<name>` for a diagram, or `walk-<name>` for a step-through walkthrough); `chart` (spec, md, after); `check` (question).
- Section ids are slugs of the titles, with punctuation ignored. Saved progress uses them, so keep a title's words when rewording it.
- The placement test asks quiz questions listed by their opening words in `POOL` (`js/engines/placement.js`), one or two per beginner or intermediate lesson of Start Here, Math, Python & Data and Classical ML: rewording or removing one means updating its opening, and a new such lesson needs an entry (`tests/placement.test.js` checks both). Lessons it marks are "known" (`state.known`, `MLA.progress.isKnown` and `isDone`): done for prerequisites, tracks and recommendations, never completed, no XP.
- Every lesson has 3 or more extra quiz questions in `js/data/bank-<branch>.js`, used only by custom quizzes (`#/quiz`), never in the lesson's quiz or Review. The content test checks them like quiz questions and rejects repeats of the lesson's own; a new lesson needs them, and a new branch needs its file and a `BANK_BRANCHES` entry in `branches.js`.
- Add or replace sections with patch files: `node tools/lesson-patch.js patch.txt` (`### INSERT` / `### REPLACE` blocks; see the content guide). A new lesson file goes into `tools/content-files.json`.
- The content tests require a `why` over 80 characters, at least 2 objectives, at least 4 quiz questions and 1 problem (3+ tests, a hidden one, hints, an explanation), a glossary term per concept, existing prereqs, and a `:::where` legend after every formula.

## Rules
- Writing: no em dashes in prose, no emojis, no exclamation marks, no hype words. Legend lines (`symbol — meaning`) keep their dash, because the markdown renderer splits on " — ".
- Every formula gets a `:::where` legend defining each symbol. Chart numbers come from real computations (`tools/charts`), never invented. A prediction's `expect` strings must appear in the sample's real output.
- Content sits in JS template literals: escape backticks as `` \` ``, never write `${`, and write `\\n` to get a literal `\n`.
- CSP: no inline scripts or inline event handlers; scripts only from this site and `*.jsdelivr.net`; fonts and images only from this site or `data:`. The published page also forbids eval, so templates must compile (`node tools/precompile.js --index strict.html` builds a strict copy to try locally; delete it afterwards).
- Colours come from theme tokens; `node tests/theme.test.js` checks WCAG AA contrast in all six themes. Decoration that belongs to the Baroque look goes in the ornaments section with the `:where` prefix.
- Python runs in Pyodide (32-bit WebAssembly, 3 to 7 times slower than CPython): slow samples get `timeoutSec`.
- Commit or push only when the user asks.
- This laptop throttles its CPU under sustained load, so local timings are noisy.
