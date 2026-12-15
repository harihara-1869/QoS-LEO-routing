// Idle startup, explicit replay playback, presentation, WebGL fallback and responsive layout.
import { chromium, expect } from "@playwright/test";
const base = process.env.LEO_TEST_URL ?? "http://127.0.0.1:5173";
const launch = (extra) =>
  chromium.launch({
    executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH,
    headless: true,
    args: [
      "--no-sandbox",
      "--enable-unsafe-swiftshader",
      "--use-angle=swiftshader",
      ...extra,
    ],
  });
const browser = await launch([]);
try {
  const context = await browser.newContext({
      viewport: { width: 1920, height: 1080 },
      reducedMotion: "reduce",
    }),
    page = await context.newPage(),
    external = [],
    errors = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  await context.route("**/*", (route) => {
    const url = new URL(route.request().url());
    if (url.origin !== new URL(base).origin) {
      external.push(url.href);
      return route.abort();
    }
    if (url.pathname.startsWith("/api/"))
      return route.fulfill({
        status: 503,
        body: "Local API deliberately offline for compatibility test",
      });
    return route.continue();
  });
  await page.goto(base);
  await expect(
    page.getByRole("heading", { name: "Mission control", exact: false }),
  ).toBeVisible();
  await expect(page.getByText("Offline replay", { exact: true })).toBeVisible();
  await expect(page.getByText("No mission has been started.")).toBeVisible();
  await expect(page.getByLabel("Mission timeline")).toHaveCount(0);
  await page.getByRole("button", { name: "Run library", exact: false }).click();
  await expect(
    page.getByRole("heading", { name: "Every mission. Preserved." }),
  ).toBeVisible();
  await page.getByText("Aurora · Predictive handover", { exact: true }).click();
  await expect(page.getByLabel("Mission timeline")).toBeVisible();
  const cursor = await page.getByLabel("Mission timeline").inputValue();
  await expect(page.getByLabel("Mission timeline")).toHaveValue(cursor);
  await page.waitForTimeout(1500);
  await expect(page.getByLabel("Mission timeline")).toHaveValue(cursor);
  await page
    .getByRole("button", { name: "Demo view", exact: true })
    .click();
  await expect(
    page.getByRole("button", { name: "Exit presentation", exact: true }),
  ).toBeVisible();
  await page.screenshot({
    path: "/tmp/apogee-presentation.png",
    fullPage: true,
  });
  await page.keyboard.press("Escape");
  await page.getByRole("button", { name: "Exit presentation", exact: true }).click();
  await page.getByRole("button", { name: "Constellation studio", exact: true }).click();
  for (const [width, height] of [
    [1366, 768],
    [1440, 900],
    [1920, 1080],
    [390, 844],
  ]) {
    await page.setViewportSize({ width, height });
    expect(
      await page.evaluate(
        () => document.documentElement.scrollWidth > innerWidth,
      ),
    ).toBe(false);
  }
  expect(external).toEqual([]);
  expect(errors).toEqual([]);
  console.log(
    "Offline assets, reduced motion, presentation and four responsive viewports passed",
  );
  await context.close();
} finally {
  await browser.close();
}
const fallback = await launch(["--disable-webgl", "--disable-webgl2"]);
try {
  const p = await fallback.newPage({ reducedMotion: "reduce" });
  await p.goto(base);
  await p.getByRole("button", { name: "Constellation studio", exact: true }).click();
  await expect(
    p.getByRole("img", { name: "Two-dimensional satellite map" }),
  ).toBeVisible({ timeout: 20000 });
  console.log("Automatic WebGL failure fallback passed");
} finally {
  await fallback.close();
}
