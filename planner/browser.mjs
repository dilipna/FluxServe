import { chromium } from "playwright-core";
import assert from "node:assert/strict";
import fs from "node:fs";
const browser = await chromium.launch({
  channel: process.env.BROWSER_CHANNEL || "msedge",
});
try {
  for (const width of [1360, 375, 320]) {
    const url =
      process.argv[2] || "https://fluxserve.glassy-emu-2099.chatgpt.site";
    const ctx = await browser.newContext({
      viewport: { width, height: 900 },
      permissions: ["clipboard-read", "clipboard-write"],
    });
    await ctx.addInitScript(() => {
      let c;
      Object.defineProperty(navigator, "clipboard", {
        value: {
          writeText: async (v) => {
            c = v;
          },
          readText: async () => c,
        },
      });
    });
    const page = await ctx.newPage();
    page.setDefaultTimeout(6000);
    const errors = [];
    page.on("pageerror", (e) => {
      console.log(e.message);
      errors.push(e.message);
    });
    page.on("console", (e) => {
      if (e.type() === "error") console.log(e.text().slice(0, 150));
    });
    await page.goto(url);
    const read = (id) => page.locator("#" + id).textContent();
    const click = (selector) => page.locator(selector).click();
    const check = async () =>
      assert(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth,
        ),
      );

    console.log(width, page.url(), await page.title());
    assert.equal(await read("fit"), "6");
    assert.equal(await read("total"), "8");
    assert(
      await page.evaluate(() => {
        const ids = [...document.querySelectorAll("[id]")].map((e) => e.id);
        return ids.length === new Set(ids).size;
      }),
    );
    await check();
    await click("#adjust");
    assert.equal(await read("fit"), "8");
    assert.match(await read("cmd"), /--kv-mib 96 /);
    await click("[data-preset=docs]");
    assert.equal(await read("fit"), "4");
    await click("#adjust");
    assert.match(await read("cmd"), /--kv-mib 240 /);
    await click("[data-preset=burst]");
    await click("#adjust");
    assert.equal(await read("fit"), "16");
    await click("#reset");
    await click("#import");
    await page.fill("#csv", "0,7");
    await click("#use");
    assert.match(await read("error"), /integer/);
    await page.setInputFiles("#file", {
      name: "counts.csv",
      mimeType: "text/csv",
      buffer: Buffer.from("input_tokens,max_new_tokens\n36,32\n"),
    });
    await page.waitForFunction(() =>
      document.querySelector("#csv").value.includes("36,32"),
    );
    await click("#use");
    assert.equal(await read("total"), "1");
    await click("#import");
    await click("#sample");
    await click("#use");
    assert.equal(await read("fit"), "2");
    assert.equal(await read("total"), "6");
    await click("#breakdown");
    assert.match(await read("table"), /Behind #3/);
    await click("#share");
    const shared = await page.evaluate(() => navigator.clipboard.readText());
    assert(shared.includes("#plan=v1-80-8-mix"));
    const other = await ctx.newPage();
    await other.goto(shared);
    assert.equal(await other.textContent("#fit"), "2");
    await other.close();
    const pending = page.waitForEvent("download");
    await click("#export");
    const data = JSON.parse(fs.readFileSync(await (await pending).path()));
    assert.equal(data.requests.length, 6);
    assert.equal(data.fit, 2);
    await click('nav a[href="#benchmarks"]');
    await check();
    await page.selectOption("#scenario", "4x2000");
    assert.match(await read("benchNote"), /52 generated/);
    await page.selectOption("#arrival", "768");
    await click('nav a[href="#guide"]');
    await check();
    assert.equal(await read("guideCmd"), data.command);
    await click('nav a[href="#planner"]');
    await click("#explain");
    await click(".close");
    await click("#reset");
    await page.fill("#cache", "96");
    assert.equal(await read("fit"), "8");
    await click("#copy");
    assert.equal(
      await page.evaluate(() => navigator.clipboard.readText()),
      await read("cmd"),
    );
    await click("#invite a");
    await page.waitForSelector("#challenge");
    await check();
    assert.equal(await read("fit"), "6");
    await click("#hint");
    await click("#adjust");
    assert.match(await read("goal"), /Solved/);
    await page.fill("#cache", "97");
    assert.doesNotMatch(await read("goal"), /Solved/);
    await click("#adjust");
    assert.match(await read("goal"), /Solved/);
    await click("#challenge [data-feedback]");
    assert.equal(await page.isVisible("#draft"), false);
    await page.selectOption("#outcome", { index: 1 });
    await check();
    const draft = new URL(await page.getAttribute("#review", "href"));
    assert.equal(draft.origin + draft.pathname, "https://github.com/dilipna/FluxServe/issues/new");
    assert.match(draft.searchParams.get("body"), /Outcome: I got stuck/);
    await click(".close");
    await click("#challenge a");
    await page.waitForSelector("#invite");
    assert.equal(await page.inputValue("#cache"), "96");
    await page.goto(shared);
    await page.waitForSelector("#imported");
    await click("#invite a");
    await page.waitForSelector("#challenge");
    assert.equal(await read("total"), "8");
    await click("#challenge a");
    await page.waitForSelector("#imported");
    assert.equal(await read("total"), "6");
    await click("#invite [data-feedback]");
    await page.selectOption("#outcome", { index: 3 });
    const own = new URL(await page.getAttribute("#review", "href"));
    assert.match(own.searchParams.get("body"), /My own workload/);
    assert.doesNotMatch(decodeURIComponent(own.href), /2048|512|#plan|input_tokens|v1-80/);
    await click("summary");
    assert.match(await page.inputValue("#report"), /My own workload/);
    await check();
    assert.deepEqual(errors, []);
    console.log("Pass", width);
    await ctx.close();
  }
} finally {
  await browser.close();
}
