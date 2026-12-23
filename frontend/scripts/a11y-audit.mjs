/**
 * Accessibility audit: WCAG 2.1 A/AA via axe-core. Exits non-zero on any
 * violation, so CI fails on a regression.
 *
 * Every view in VIEWS is checked in light and dark, at desktop and phone width.
 * The dark palette is a separate selection rather than an inversion, and the
 * phone layout has rules of its own, so a fault can exist in just one of the
 * four.
 *
 * Needs the app on :3000 and the API on :8000, with examples/transcripts
 * imported:
 *
 *   node scripts/a11y-audit.mjs
 *   BASE_URL=http://localhost:3000 node scripts/a11y-audit.mjs
 */

import AxeBuilder from '@axe-core/playwright';
import { chromium } from 'playwright';

const BASE_URL = process.env.BASE_URL ?? 'http://localhost:3000';
const TAGS = ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa'];

const browser = await chromium.launch({
  // Set CHROMIUM_PATH to use a Chromium you already have. Without it Playwright
  // uses the one from `npx playwright install chromium`, as CI does.
  executablePath: process.env.CHROMIUM_PATH || undefined,
});

let failures = 0;

// Each view waits for its own content rather than for a fixed delay. With a
// delay, an API slower than the delay left axe auditing the loading spinner,
// which passes whatever is wrong with the page behind it.
const visible = (page, selector) =>
  page.locator(selector).first().waitFor({ state: 'visible', timeout: 15_000 });

const button = (page, name) => page.getByRole('button', { name });

/** Answer API requests for `path` here, for states the seeded data lacks. */
const fake = (page, path, json, status = 200) =>
  page.route(`**/api/v1/${path}`, (route) =>
    route.fulfill({
      status,
      json,
      headers: {
        'access-control-allow-origin': '*',
        'access-control-expose-headers': 'X-Request-ID',
        'x-request-id': 'a11y-audit',
      },
    }),
  );

const fakeList = (page, items) =>
  fake(page, 'calls*', {
    items,
    pagination: {
      page: 1,
      total_items: items.length,
      total_pages: 1,
      has_next: false,
      has_previous: false,
    },
  });

const FAILED_CALL = {
  id: 'failed',
  title: 'Broken export',
  created_at: new Date().toISOString(),
  status: 'failed',
  error: 'No speech was found in the transcript.',
  lead_band: null,
  outcome: null,
  sentiment: null,
  analysis: null,
};

/** Each entry: a label, the steps to get there, and any answers to fake first. */
const VIEWS = [
  ['Call list', (page) => visible(page, '.row')],
  [
    'Call detail, quotes and transcript open',
    async (page) => {
      await page.locator('.row').first().click();
      await visible(page, '.score-table');
      await page.locator('.evidence-toggle').first().click();
      await button(page, /full transcript/).click();
      await visible(page, '.transcript');
      await button(page, 'Delete').hover(); // has a colour of its own on hover
    },
  ],
  [
    // The conversation-dynamics panel only renders for a call whose transcript
    // carried timings, so auditing "the first call" would silently skip it
    // depending on import order. `stark timed discovery` is the timed example
    // seeded from examples/transcripts.
    'Conversation dynamics',
    async (page) => {
      await page.locator('.row', { hasText: 'stark timed discovery' }).first().click();
      await visible(page, '#dynamics-heading');
    },
  ],
  [
    'Failed call',
    async (page) => {
      await page.locator('.row').click();
      await visible(page, '.detail .notice');
    },
    async (page) => {
      await fakeList(page, [FAILED_CALL]);
      await fake(page, 'calls/*', FAILED_CALL);
    },
  ],
  ['No calls', (page) => visible(page, '.call-list .empty-state'), (page) => fakeList(page, [])],
  [
    'API error',
    (page) => visible(page, '.call-list .notice'),
    (page) => fake(page, 'calls*', { message: 'An unexpected error occurred.' }, 500),
  ],
  [
    'Pipeline',
    async (page) => {
      await button(page, 'Pipeline').click();
      await visible(page, '.tiles');
    },
  ],
  [
    'Add call',
    async (page) => {
      await button(page, 'Add call').click();
      await visible(page, '.dropzone');
    },
  ],
  [
    'Add call, pasted text',
    async (page) => {
      await button(page, 'Add call').click();
      await button(page, 'Paste text').click();
      // Filled in, because axe skips the contrast of a disabled button.
      await page.getByLabel('Transcript').fill('Rep: Hello\nProspect: Hi');
    },
  ],
];

async function audit(context, where, [label, prepare, fakeAnswers]) {
  const page = await context.newPage();
  await fakeAnswers?.(page);
  await page.goto(BASE_URL);
  await prepare(page);

  const { violations } = await new AxeBuilder({ page }).withTags(TAGS).analyze();
  failures += violations.length;

  // Printed in one go, because the four combinations run side by side.
  const lines = [`\n=== ${label} (${where}) ===`];
  if (violations.length === 0) lines.push('  no violations');
  for (const v of violations) {
    lines.push(`  [${v.impact}] ${v.id}: ${v.help}`);
    for (const node of v.nodes.slice(0, 4)) lines.push(`      ${node.target.join(' ')}`);
    lines.push(`      ${v.helpUrl}`);
  }
  console.log(lines.join('\n'));
  await page.close();
}

async function auditAllViews(colorScheme, width) {
  // axe-core requires a page from an explicit context, not browser.newPage().
  const context = await browser.newContext({
    viewport: { width, height: 1000 },
    colorScheme,
  });
  for (const view of VIEWS) await audit(context, `${colorScheme}, ${width}px`, view);
  await context.close();
}

await Promise.all(
  ['light', 'dark'].flatMap((scheme) =>
    [1440, 375].map((width) => auditAllViews(scheme, width)),
  ),
);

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
