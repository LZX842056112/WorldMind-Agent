import { expect, test } from "@playwright/test";

test("runs the mixed MuJoCo scene from the default workbench", async ({ page }) => {
  test.setTimeout(55_000);
  await page.goto("/");
  await expect(page.getByLabel("任务目录")).toHaveValue("unified_workcell");
  const preview = page.getByRole("img", { name: "仿真观测画面" });
  await expect.poll(() => preview.evaluate((image: HTMLImageElement) => image.naturalWidth)).toBeGreaterThan(0);
  await page.getByRole("button", { name: "运行任务" }).click();
  await expect(page.getByRole("status", { name: "运行状态" })).toContainText("执行成功", { timeout: 40_000 });
  const href = await page.getByRole("link", { name: "查看报告" }).getAttribute("href");
  expect(href).toMatch(/^\/api\/v1\/runs\//);
  const response = await page.request.get(href!);
  expect((await response.json()).goals).toEqual({ pushed: true, stacked: true, sorted: true });
});

test("runs the two-block task and restores the completed view", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("textbox", { name: "任务指令" }).fill("将红色积木放到蓝色积木上。");
  await page.getByRole("button", { name: "运行任务" }).click();

  const status = page.getByRole("status", { name: "运行状态" });
  await expect(status).toContainText("执行成功", { timeout: 20_000 });
  const observation = page.getByRole("img", { name: "仿真观测画面" });
  await expect(observation).toHaveAttribute("src", /^\/api\/v1\/runs\/.+\/artifacts\//);
  await expect.poll(() => observation.evaluate((image: HTMLImageElement) => image.naturalWidth)).toBeGreaterThan(0);
  await expect(page.getByRole("img", { name: "模型预测画面" })).toHaveAttribute(
    "src",
    /^\/api\/v1\/runs\/.+\/artifacts\//,
  );
  await expect(page.getByRole("log", { name: "执行日志" }).getByText("任务达到目标。")).toBeVisible();

  await page.reload();
  await expect(status).toContainText("执行成功");
  await expect(observation).toHaveAttribute("src", /^\/api\/v1\/runs\/.+\/artifacts\//);
});

test("keeps the controls and scene within a narrow viewport", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/");
  await expect(page.getByRole("button", { name: "运行任务" })).toBeVisible();
  await expect(page.getByRole("img", { name: "仿真观测画面" })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
});

test("ignores a delayed cancellation after selecting a new task", async ({ page }) => {
  let deliverCancel!: () => void;
  const pendingCancel = new Promise<void>((resolve) => { deliverCancel = resolve; });
  await page.route("**/api/v1/runs/*/cancel", async (route) => {
    const response = await route.fetch();
    await pendingCancel;
    await route.fulfill({ response });
  });

  try {
    await page.goto("/");
    await page.getByLabel("任务目录").selectOption("stack_blocks_two");
    await page.getByLabel("每轮执行步数").fill("1");
    await page.getByRole("button", { name: "运行任务" }).click();
    await page.getByRole("button", { name: "停止", exact: true }).click();
    const status = page.getByRole("status", { name: "运行状态" });
    await expect(status).toContainText("已停止");
    await page.getByLabel("任务目录").selectOption("press_stapler");
    await expect(status).toContainText("待运行");

    const transport = page.waitForResponse((response) => response.url().endsWith("/cancel"));
    deliverCancel();
    await (await transport).finished();
    await expect(page.getByRole("button", { name: "停止", exact: true })).toBeVisible();
    await page.evaluate(() => new Promise<void>((resolve) => {
      requestAnimationFrame(() => requestAnimationFrame(() => resolve()));
    }));
    await expect(status).toContainText("待运行");
  } finally {
    deliverCancel();
  }
});

test("updates the directory selection when the resolved task arrives in the feed", async ({ page }) => {
  await page.route(/\/api\/v1\/runs\/run_[0-9a-f]{32}$/, async (route) => {
    const response = await route.fetch();
    const run = await response.json();
    await route.fulfill({
      response,
      json: {
        ...run,
        task_id: null,
        status: "pending",
        last_sequence: 1,
        observation_url: null,
        prediction_url: null,
        evaluation: null,
      },
    });
  }, { times: 1 });

  let releaseHistory!: () => void;
  const pendingHistory = new Promise<void>((resolve) => { releaseHistory = resolve; });
  await page.route(/\/api\/v1\/runs\/[^/]+\/events\?/, async (route) => {
    await pendingHistory;
    await route.continue();
  }, { times: 1 });

  try {
    await page.goto("/");
    await page.getByRole("textbox", { name: "任务指令" }).fill("Press the stapler.");
    await page.getByRole("button", { name: "运行任务" }).click();
    const status = page.getByRole("status", { name: "运行状态" });
    await expect(status).toContainText("排队中");
    releaseHistory();
    await expect(status).toContainText("执行成功");
    await expect(page.getByLabel("任务目录")).toHaveValue("press_stapler");
  } finally {
    releaseHistory();
  }
});
