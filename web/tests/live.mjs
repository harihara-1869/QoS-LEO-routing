// Real-engine integration smoke. Start the local API and Vite, then npm run test:live.
import { chromium, expect } from "@playwright/test";
import fs from "node:fs/promises";

const base = process.env.LEO_TEST_URL ?? "http://127.0.0.1:5173";
const browser = await chromium.launch({
  executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH,
  headless: true,
  args: [
    "--no-sandbox",
    "--enable-unsafe-swiftshader",
    "--use-angle=swiftshader",
  ],
});
const page = await browser.newPage({
  viewport: { width: 1440, height: 1000 },
  reducedMotion: "reduce",
});
const errors = [];
page.on("pageerror", (error) => errors.push(String(error)));
const getRun = async (id) => {
  const response = await page.request.get(`${base}/api/v1/runs/${id}`);
  expect(response.ok()).toBeTruthy();
  return response.json();
};

try {
  await page.goto(base);
  await expect(
    page.getByRole("heading", { name: "Mission control", exact: false }),
  ).toBeVisible();
  const config = JSON.parse(
    await fs.readFile(
      new URL("../../scenarios/phase5/normal.json", import.meta.url),
      "utf8",
    ),
  );
  config.duration_s = 2;
  config.flows.forEach((flow) => {
    flow.end_time = Math.min(flow.end_time ?? 1.5, 1.5);
  });

  await page
    .getByRole("button", { name: "Constellation studio", exact: true })
    .click();
  await page.getByRole("button", { name: "Advanced", exact: true }).click();
  await page.getByRole("button", { name: "Edit", exact: true }).click();
  await page.getByLabel("Scenario JSON").fill(JSON.stringify(config));
  await page.getByRole("button", { name: "Apply JSON", exact: true }).click();
  await page
    .getByRole("button", { name: "Launch simulation", exact: true })
    .click();
  await page
    .getByLabel("Mission name")
    .fill("Browser integration · AM-DDQN inference");
  await page.getByLabel("Routing policy").selectOption("am_ddqn");
  const accepted = page.waitForResponse(
    (response) =>
      response.url().endsWith("/api/v1/runs") &&
      response.request().method() === "POST",
  );
  await page
    .getByRole("dialog")
    .getByRole("button", { name: "Launch simulation", exact: true })
    .click();
  const created = await (await accepted).json();
  expect(created.policy).toBe("am_ddqn");
  expect(created.checkpoint).toContain("am_ddqn/checkpoint.pt");

  await expect
    .poll(async () => (await getRun(created.id)).status, { timeout: 90000 })
    .toBe("completed");
  await expect(page.getByText("Saved replay", { exact: true })).toBeVisible({
    timeout: 15000,
  });

  const replayResponse = await page.request.get(
    `${base}/api/v1/runs/${created.id}/replay?limit=160`,
  );
  expect(replayResponse.ok()).toBeTruthy();
  const replay = await replayResponse.json();
  expect(replay.status).toBe("completed");
  expect(replay.policy).toBe("am_ddqn");
  const final = replay.frames.at(-1).metrics;
  expect(final.generated).toBeGreaterThan(0);
  expect(final.generated).toBe(
    final.delivered + final.dropped + final.in_flight,
  );
  expect(final.classes.CONTROL).toBeDefined();
  expect(final.classes.REALTIME).toBeDefined();
  expect(final.classes.BULK).toBeDefined();
  expect(errors).toEqual([]);
  console.log("AM-DDQN UI launch, inference, replay and packet accounting passed", final);
} finally {
  await browser.close();
}
