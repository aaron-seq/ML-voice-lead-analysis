/**
 * Accessibility audit: WCAG 2.1 A/AA via axe-core, across every view in both
 * colour schemes. Exits non-zero on any violation, so CI fails on a regression.
 *
 * Both schemes are checked because the dark palette is a separate selection
 * rather than an inversion — a contrast failure can exist in one and not the
 * other.
 *
 *   node scripts/a11y-audit.mjs            # expects app on :3000, API on :8000
 *   BASE_URL=http://localhost:3000 node scripts/a11y-audit.mjs
 */

import AxeBuilder from '@axe-core/playwright';
import { chromium } from 'playwright';

const BASE_URL = process.env.BASE_URL ?? 'http://localhost:3000';
const TAGS = ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa'];

const browser = await chromium.launch({
  // Preinstalled in CI and in the dev container; fall back to Playwright's own
  // download location when unset.
  executablePath: process.env.CHROMIUM_PATH || undefined,
});

let failures = 0;

async function audit(label, prepare, colorScheme = 'light') {
  // axe-core requires a page from an explicit context, not browser.newPage().
  const context = await browser.newContext({
    viewport: { width: 1440, height: 1000 },
    colorScheme,
  });
  const page = await context.newPage();
  await page.goto(BASE_URL);
  await prepare(page);

  const { violations } = await new AxeBuilder({ page }).withTags(TAGS).analyze();

  console.log(`\n=== ${label} (${colorScheme}) ===`);
  if (violations.length === 0) {
    console.log('  no violations');
  }
  for (const v of violations) {
    failures += 1;
    console.log(`  [${v.impact}] ${v.id}: ${v.help}`);
    for (const node of v.nodes.slice(0, 4)) {
      console.log(`      ${node.target.join(' ')}`);
    }
    console.log(`      ${v.helpUrl}`);
  }
  await context.close();
}

// Each view waits for its own content rather than for a fixed delay. With a
// delay, an API slower than the delay left axe auditing the loading spinner,
// which passes whatever is wrong with the page behind it.
const visible = (page, selector) =>
  page.locator(selector).first().waitFor({ state: 'visible', timeout: 15_000 });

const openCall = async (page, row) => {
  await row.click();
  await visible(page, '.score-table');
};

const openFirstCall = (page) => openCall(page, page.locator('.row').first());

// The conversation-dynamics panel only renders for a call whose transcript
// carried timings, so auditing "the first call" would silently skip it
// depending on import order. `stark timed discovery` is the timed example
// seeded from examples/transcripts.
const openTimedCall = async (page) => {
  await openCall(page, page.locator('.row', { hasText: 'stark timed discovery' }).first());
  await visible(page, '#dynamics-heading');
};

const openPipeline = async (page) => {
  await page.getByRole('button', { name: 'Pipeline' }).click();
  await visible(page, '.tiles');
};

const openPasteForm = async (page) => {
  await page.getByRole('button', { name: 'Add call' }).click();
  await page.getByRole('button', { name: 'Paste text' }).click();
  // Filled in, because axe skips the contrast of a disabled button.
  await page.getByLabel('Transcript').fill('Rep: Hello\nProspect: Hi');
};

await audit('Call list', (page) => visible(page, '.row'));
await audit('Call detail', openFirstCall);
await audit('Call detail', openFirstCall, 'dark');
await audit('Conversation dynamics', openTimedCall);
await audit('Conversation dynamics', openTimedCall, 'dark');
await audit('Score breakdown expanded', async (page) => {
  await openFirstCall(page);
  await page.locator('.evidence-toggle').first().click();
});
await audit('Transcript expanded', async (page) => {
  await openFirstCall(page);
  await page.getByRole('button', { name: /full transcript/ }).click();
  await visible(page, '.transcript');
});
await audit('Pipeline', openPipeline);
await audit('Pipeline', openPipeline, 'dark');
await audit('Add call', (page) =>
  page.getByRole('button', { name: 'Add call' }).click(),
);
await audit('Add call, pasted text', openPasteForm);
await audit('Add call, pasted text', openPasteForm, 'dark');

// Keyboard reachability: every primary control must be operable without a mouse.
const keyboardContext = await browser.newContext();
const page = await keyboardContext.newPage();
await page.goto(BASE_URL);
await visible(page, '.row');

const reached = new Set();
for (let i = 0; i < 30; i += 1) {
  await page.keyboard.press('Tab');
  const descriptor = await page.evaluate(() => {
    const el = document.activeElement;
    if (!el) return '';
    return `${el.tagName}|${(el.className ?? '').toString()}`;
  });
  if (descriptor.includes('nav-item')) reached.add('navigation');
  if (descriptor.includes('search-input')) reached.add('search');
  if (descriptor.includes('chip')) reached.add('band filter');
  if (descriptor.includes('row')) reached.add('call row');
}

console.log('\n=== keyboard ===');
for (const control of ['navigation', 'search', 'band filter', 'call row']) {
  const ok = reached.has(control);
  console.log(`  ${ok ? 'reachable' : 'NOT REACHABLE'}: ${control}`);
  if (!ok) failures += 1;
}

await browser.close();

console.log(
  failures === 0
    ? '\nAccessibility audit passed.'
    : `\nAccessibility audit FAILED with ${failures} problem(s).`,
);
process.exit(failures === 0 ? 0 : 1);
