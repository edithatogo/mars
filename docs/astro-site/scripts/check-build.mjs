import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { URL, fileURLToPath } from 'node:url';

// Astro can finish successfully with only a 404 page when the docs collection
// is missing. Verify real routes and their sitemap before publishing the site.
const output = new URL('../../../site/', import.meta.url);
for (const page of ['index.html', 'installation/index.html', 'usage/index.html']) {
  const path = fileURLToPath(new URL(page, output));
  const html = readFileSync(path, 'utf8');
  assert.match(html, /<main[\s>]/, `Missing documentation content in ${path}`);
  assert.doesNotMatch(html, /<title>\s*404\b/i, `404 rendered at ${path}`);
}
const index = readFileSync(new URL('sitemap-index.xml', output), 'utf8');
assert.match(index, /sitemap-0\.xml/, 'Missing page sitemap in sitemap index');
const sitemap = readFileSync(new URL('sitemap-0.xml', output), 'utf8');
for (const route of ['/mars/installation', '/mars/usage']) {
  assert.ok(sitemap.includes(route), `Missing documentation route in sitemap: ${route}`);
}
console.log('Documentation output contains the home, installation, and usage pages with a sitemap.');
