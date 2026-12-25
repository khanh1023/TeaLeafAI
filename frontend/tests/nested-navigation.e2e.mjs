/** Browser QA against the running site, with the repository's real sample images and models. */
import assert from 'node:assert/strict';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
const moduleName = process.env.PLAYWRIGHT_MODULE;
const { chromium } = await import(moduleName && path.isAbsolute(moduleName) ? pathToFileURL(moduleName).href : moduleName || 'playwright');
const base = process.env.TEALEAF_BASE_URL || 'http://127.0.0.1:5173';
const sample = process.env.TEALEAF_SAMPLE || fileURLToPath(new URL('../../examples/sample-leaf.jpg', import.meta.url));
const browser = await chromium.launch({ headless: true, ...(process.env.CHROMIUM_PATH ? { executablePath: process.env.CHROMIUM_PATH } : {}), args: ['--no-sandbox'] });
try {
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto(base, { waitUntil: 'networkidle' });
  const nav = page.getByRole('navigation', { name: 'Điều hướng chính' });
  assert.equal(await nav.getByRole('link').count(), 5);
  assert.equal(await nav.getByRole('link', { name: 'Thử 3 mô hình', exact: true }).count(), 0);
  assert.equal(await nav.getByRole('link', { name: 'Hướng dẫn', exact: true }).count(), 0);
  await nav.getByRole('link', { name: 'Phân tích', exact: true }).click();
  const analysis = page.getByRole('navigation', { name: 'Các mục phân tích' });
  assert.equal(await analysis.getByRole('link').count(), 2);
  await page.getByLabel('Chọn ảnh lá chè', { exact: true }).setInputFiles(sample);
  assert.equal(await page.getByTestId('prediction-explanation').count(), 0);
  await page.getByRole('button', { name: 'Phân tích ảnh', exact: true }).click();
  const explanation = page.getByTestId('prediction-explanation');
  await explanation.waitFor({ timeout: 120000 });
  const result = await page.evaluate(() => JSON.parse(localStorage.getItem('teaLeafHistory'))[0]);
  assert.ok((await explanation.innerText()).includes(result.predicted_label));
  assert.ok((await explanation.innerText()).includes('Nhóm xếp thứ hai'));
  await explanation.getByRole('heading', { name: 'Tại sao AI đưa ra kết quả này?' }).waitFor();
  assert.equal(await explanation.locator('.explanation-bar-row').count(), 2);
  assert.ok(await explanation.locator('.explanation-reference li').count() > 0);
  assert.ok(!(await explanation.innerText()).includes('Tiền xử lý ảnh'), 'Use plain language in the result explanation.');
  await page.getByLabel('Bỏ ảnh đã chọn').click();
  assert.equal(await explanation.count(), 0, 'Clearing the image clears the explanation.');
  await analysis.getByRole('link', { name: 'Thử 3 mô hình', exact: true }).click();
  assert.equal(new URL(page.url()).pathname, '/chan-doan/so-sanh');
  assert.equal(await nav.getByRole('link', { name: 'Phân tích', exact: true }).getAttribute('aria-current'), 'page');
  await page.getByRole('heading', { name: 'Thử ba mô hình phân loại' }).waitFor();
  if (process.env.TEALEAF_TEST_COMPARISON === '1') {
    await page.getByLabel('Chọn ảnh đối chiếu ba mô hình').setInputFiles(sample);
    await page.getByRole('button', { name: 'Chạy cả ba mô hình', exact: true }).click();
    await page.waitForFunction(() => document.querySelectorAll('.comparison-prediction').length === 3, undefined, { timeout: 240000 });
    assert.equal(await explanation.locator('.explanation-score').count(), 3);
  }
  await nav.getByRole('link', { name: 'Thư viện', exact: true }).click();
  const library = page.getByRole('navigation', { name: 'Các mục thư viện' });
  assert.equal(await library.getByRole('link').count(), 2);
  await library.getByRole('link', { name: 'Hướng dẫn', exact: true }).click();
  await page.getByRole('heading', { name: 'Một chút chuẩn bị, một ảnh lá rõ hơn.' }).waitFor();
  assert.equal(new URL(page.url()).pathname, '/thu-vien/huong-dan');
  await library.getByRole('link', { name: 'Thông tin các loại bệnh', exact: true }).click();
  assert.equal(await page.locator('.library-card-link').count(), 8);
  await page.getByRole('link', { name: 'Xem chi tiết Lá khỏe mạnh', exact: true }).click();
  assert.ok((await library.getByRole('link', { name: 'Thông tin các loại bệnh' }).getAttribute('class')).includes('active'));
  for (const [legacy, canonical] of [['/so-sanh', '/chan-doan/so-sanh'], ['/huong-dan', '/thu-vien/huong-dan']]) {
    await page.goto(base + legacy, { waitUntil: 'networkidle' });
    assert.equal(new URL(page.url()).pathname, canonical);
  }
  for (const width of [320,390,768,1440]) {
    await page.setViewportSize({ width, height: 900 });
    for (const route of ['/chan-doan','/chan-doan/so-sanh','/thu-vien','/thu-vien/huong-dan']) {
      await page.goto(base + route, { waitUntil: 'networkidle' });
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1), `No overflow: ${width}/${route}`);
    }
  }
  assert.deepEqual(errors, []);
  console.log('PASS: nested navigation, legacy routes, real prediction explanation, clearing stale results, library details, responsive layouts.');
} finally { await browser.close(); }
