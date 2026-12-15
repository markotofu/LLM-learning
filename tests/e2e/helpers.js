/* Shared helpers for the browser tests. */
'use strict';

// Seed localStorage before the app starts (once per page), so tests skip onboarding and start from a known state.
async function seed(page, extra) {
  await page.addInitScript(extra => {
    if (sessionStorage.getItem('mla-seeded')) return;
    sessionStorage.setItem('mla-seeded', '1');
    const base = { app: 'ml-atlas', version: 2, xp: 0, concepts: {}, problems: {}, profile: { name: 'Tester', onboarded: true, theme: 'dark' } };
    const s = Object.assign({}, base, extra || {});
    s.profile = Object.assign({}, base.profile, (extra && extra.profile) || {});
    localStorage.setItem('mla.state.v1', JSON.stringify(s));
    // Deterministic randomness, so demos look the same on every run.
    let a = 42;
    Math.random = () => { a |= 0; a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }, extra || null);
}

// Open the app at a route and wait until the content registry is ready. Returns the list of uncaught page errors.
async function boot(page, route, extra) {
  const errors = [];
  page.on('pageerror', e => errors.push(String(e && e.message || e)));
  await seed(page, extra);
  await page.goto('/#' + (route || '/home'));
  await page.waitForFunction(() => window.MLA && MLA.content && MLA.content.ready && MLA.store && document.querySelector('#app .app, #app > *'));
  return errors;
}

// Client-side navigation (no reload) and a wait for the page title the router sets.
async function go(page, route, titleStart) {
  await page.evaluate(r => { location.hash = '#' + r; }, route);
  if (titleStart) await page.waitForFunction(t => document.title.startsWith(t), titleStart);
  await page.waitForFunction(() => !document.querySelector('.content-loading'));     // lesson files load on demand
  await page.waitForTimeout(80);
}

async function lessons(page) {
  return page.evaluate(() => MLA.data.concepts.map(c => ({ id: c.id, title: c.title, demos: c.sections.filter(s => s.type === 'demo').map(s => s.demo) })));
}

// A stand-in for the browser's speech synthesis, set up before the app starts: one on-device voice that makes no sound
// and reads each sentence until the test ends it (readUntil), so the test sets the pace however slow the machine is.
// Only the player's watchdog (js/core/speech.js) moves on without the test, after a generous estimate of a sentence's
// length. window.__spoken lists every sentence the player gave it.
async function fakeVoice(page) {
  await page.addInitScript(() => {
    const voice = { voiceURI: 'test-local', name: 'Test voice', lang: 'en-US', localService: true, default: true };
    const queue = [];                                   // utterances waiting their turn; the first is being "read"
    window.__spoken = [];
    window.__endSentence = () => { const u = queue.shift(); if (u && u.onend) u.onend(); return !!u; };
    window.SpeechSynthesisUtterance = function (text) { this.text = text; };
    Object.defineProperty(window, 'speechSynthesis', { configurable: true, value: {
      speaking: false, paused: false, pending: false, getVoices: () => [voice], addEventListener() {}, removeEventListener() {},
      cancel() { queue.length = 0; }, pause() {}, resume() {},
      speak(u) { window.__spoken.push(u.text); queue.push(u); }
    } });
  });
}

// Let the stand-in voice read on: end its sentences one at a time until the read-aloud player is at part `index`
// (counted from 0; -1 once it has stopped). The player keeps its own pauses between parts.
async function readUntil(page, index) {
  await page.waitForFunction(k => MLA.speech.state.index === k || (window.__endSentence(), false), index, { polling: 50, timeout: 20000 });
}

module.exports = { seed, boot, go, lessons, fakeVoice, readUntil };
