/* Executes every practice problem under CPython using the exact HARNESS the browser runs:
 *   - the reference solution must pass every test,
 *   - the starter code must fail at least one test (otherwise the tests are too weak),
 *   - every Python code sample must compile, and runnable samples must run without errors.
 * Needs Python 3 with numpy (pandas / scikit-learn optional: problems that need a missing package are skipped).
 * Run: node tests/problems.test.js [problem-id-or-concept-id ...] */
'use strict';
const fs = require('fs');
const path = require('path');
const { spawnSync } = require('child_process');
const { load, suite, root } = require('./_load.js');
const MLA = load({ vue: false });
const T = suite('problems');
T.ok('scripts load without errors', MLA.__loadErrors.length === 0, MLA.__loadErrors.join('\n'));

const only = process.argv.slice(2);
const pick = x => !only.length || only.includes(x.id) || only.includes(x.concept);
const problems = MLA.data.problems.filter(pick).map(p => ({ id: p.id, concept: p.concept, prelude: p.prelude || '', starter: p.starter, solution: p.solution, tests: p.tests }));
const samples = [];
for (const c of MLA.data.concepts) {
  if (only.length && !only.includes(c.id)) continue;
  c.sections.forEach((s, i) => { if (s.type === 'code' && (!s.lang || s.lang === 'python' || s.lang === 'pytorch')) samples.push({ id: c.id + '#' + (i + 1), code: s.code, run: s.lang !== 'pytorch' && s.run !== false, compileOnly: s.lang === 'pytorch', expect: s.predict ? [].concat(s.predict.expect || []) : null }); });
}
// Broken programs: the editor must mark a line that has code, and the error box show that line's code. Python itself
// can report a blank line, a later statement or a line past the end. call: a test that calls the code (runtime errors).
const errorCases = [
  { id: 'if without a body, blank lines after it', code: 'def f(speed):\n    weights = {}\n    if speed < 0:\n\n\n', line: 3, text: 'if speed < 0:' },
  { id: 'if without a body at the end of the code', code: 'def f(speed):\n    weights = {}\n    if speed < 0:', line: 3, text: 'if speed < 0:' },
  { id: 'for without a body, then more code', code: 'def f(items):\n    for x in items:\n\n    return []\n', line: 2, text: 'for x in items:' },
  { id: 'else followed by an indented empty line', code: 'def f(speed):\n    if speed:\n        return 1\n    else:\n        ', line: 4, text: 'else:' },
  { id: 'def without a body', code: 'def f(speed):\n\n\n', line: 1, text: 'def f(speed):' },
  { id: 'Windows line endings', code: 'def f(speed):\r\n    if speed < 0:\r\n\r\n', line: 2, text: 'if speed < 0:' },
  { id: 'tab indentation', code: 'def f(speed):\n\tif speed < 0:\n\n', line: 2, text: 'if speed < 0:' },
  { id: 'try without except at the end', code: 'def f():\n    try:\n        x = 1\n\n', line: 3, text: 'x = 1' },
  { id: 'line continuation at the end', code: 'x = 1 + \\\n\n\n', line: 1, text: 'x = 1 + \\' },
  { id: 'return outside a function', code: 'return 5\n', line: 1, text: 'return 5' },
  { id: 'missing colon', code: 'def f(speed)\n    return speed\n', line: 1, text: 'def f(speed)' },
  { id: 'runtime error after a string holding U+2028', code: 'def f():\n    s = "a\u2028b"\n    return 1 / 0\n', call: 'f()', line: 3, text: 'return 1 / 0' },
  { id: 'runtime error after a form feed', code: 'def f():\n\f\n    return 1 / 0\n', call: 'f()', line: 3, text: 'return 1 / 0' },
  { id: 'SyntaxError raised by the code', code: 'def f():\n    raise SyntaxError("made up")\n', call: 'f()', line: 2, text: 'raise SyntaxError("made up")' }
];
const tmp = path.join(root, 'tests', '.tmp'); fs.mkdirSync(tmp, { recursive: true });
const payloadFile = path.join(tmp, 'payload.json');
fs.writeFileSync(payloadFile, JSON.stringify({ harness: MLA.python.HARNESS, problems, samples, errors: errorCases }));

let py = null;
for (const cand of ['python', 'python3', 'py']) { const r = spawnSync(cand, ['-c', 'import numpy; print(numpy.__version__)'], { encoding: 'utf8' }); if (r.status === 0) { py = cand; break; } }
if (!py) { console.log('SKIP: Python 3 with numpy not found — install it to verify problem solutions (CI does).'); process.exit(0); }

const r = spawnSync(py, ['-X', 'utf8', path.join(__dirname, 'run_problems.py'), payloadFile], { encoding: 'utf8', maxBuffer: 64 * 1024 * 1024, timeout: 30 * 60 * 1000, env: Object.assign({}, process.env, { MPLBACKEND: 'Agg', PYTHONIOENCODING: 'utf-8' }) });
if (r.status !== 0 || !r.stdout) { console.log(r.stderr || r.error || 'python runner failed'); process.exit(1); }
const out = JSON.parse(r.stdout.slice(r.stdout.indexOf('{')));
let skipped = 0;
const dump = {};
for (const p of out.problems) {
  if (p.skipped) { skipped++; console.log('  skip ' + p.id + ' (' + p.skipped + ')'); continue; }
  T.ok(p.id + ': reference solution passes all ' + p.total + ' tests', p.solOk, p.solDetail);
  T.ok(p.id + ': starter code fails at least one test', p.starterFails, 'starter passes everything — add a stronger test');
}
for (const s of out.samples) {
  if (s.skipped) { skipped++; continue; }
  T.ok('sample ' + s.id + ' compiles', s.compiles, s.detail);
  if (s.ran != null) T.ok('sample ' + s.id + ' runs', s.ran, s.detail);
  if (s.expectMissing) T.ok('sample ' + s.id + ': output confirms the prediction answer', s.expectMissing.length === 0, 'missing from output: ' + JSON.stringify(s.expectMissing));
  if (process.env.MLA_SAMPLE_OUTPUT && s.output != null) dump[s.id] = s.output;
}
for (const c of errorCases) {
  const e = (out.errors.find(x => x.id === c.id) || {}).error;
  const shown = e ? e.trace.split('\n').slice(-2) : [];
  T.ok('error mark, ' + c.id + ': line ' + c.line, !!e && e.line === c.line, e ? 'line ' + e.line + ' for ' + e.message : 'no error');
  T.ok('error mark, ' + c.id + ': the error box shows that line', shown.length === 2 && new RegExp('^  Line ' + c.line + '[,:]').test(shown[0]) && shown[1].trim() === c.text, e && e.trace);
}
if (process.env.MLA_SAMPLE_OUTPUT) fs.writeFileSync(process.env.MLA_SAMPLE_OUTPUT, JSON.stringify(dump, null, 1));
console.log(out.problems.length + ' problems and ' + out.samples.length + ' code samples checked with ' + out.python + (skipped ? ' (' + skipped + ' skipped: missing packages)' : '') + ' in ' + out.seconds + ' s');
T.done();
