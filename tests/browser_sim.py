"""Opt-in Chrome smoke test: run python -m pytest tests/browser_sim.py."""
import asyncio
from playwright.async_api import async_playwright, expect
from test_simulator import simulator, state


async def exercise():
    async with simulator() as client, async_playwright() as pw:
        browser = await pw.chromium.launch(channel="chrome", args=["--enable-unsafe-swiftshader"])
        page = await browser.new_page(viewport={"width": 1360, "height": 800})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        # In manual mode a user never needs to grant any media permissions.
        await page.add_init_script("""
            window.mediaCalls = [];
            navigator.mediaDevices.getUserMedia = constraints => {
              window.mediaCalls.push(constraints);
              return Promise.reject(new Error("Unexpected device request"));
            };
        """)
        try:
            await page.goto(str(client.make_url("/")))
            await expect(page.locator("#connection")).to_have_text("Simulation online", timeout=15000)
            await expect(page.locator("#talkBtn")).to_be_disabled()
            await expect(page.locator("#request")).to_be_disabled()
            await expect(page.locator("#joints input")).to_have_count(6)
            wrist = page.locator("#wrist")
            await page.wait_for_function("document.getElementById('wrist').toDataURL().length > 12000")
            first_image = await wrist.evaluate("(c) => c.toDataURL()")
            await page.get_by_role("button", name="Wave", exact=True).click()
            await expect(page.locator(".position output").last).not_to_have_text("100")
            await expect(page.locator("#resetBtn")).to_be_disabled()
            await expect(page.locator("#parkBtn")).to_be_enabled()
            await page.keyboard.press("Escape")
            await expect(page.locator("#caption")).to_contain_text("Parked", timeout=6500)
            assert not (await state(client))["torque_enabled"]
            await page.locator('[data-action="lift"]').click()
            await expect(page.locator("#resetBtn")).to_be_enabled(timeout=6500)
            assert (await state(client))["is_lifted"]
            assert await wrist.evaluate("(c) => c.toDataURL()") != first_image
            await page.locator("#editBtn").click()
            await page.locator("#add").select_option("look")
            pan = page.get_by_label("Step 2 Pan")
            await pan.fill("82")
            await expect(page.locator("#runBtn")).to_be_disabled()
            await pan.fill("20")
            await page.locator("#runBtn").click()
            await expect(page.locator("#caption")).to_contain_text("Lift → Look", timeout=6000)
            await page.locator("#chips button").nth(1).click()
            await pan.fill("-10")
            async with page.expect_response("**/sim/api/skills") as response:
                await page.locator("#updateBtn").click()
            result = await (await response.value).json()
            assert result["ok"] and result["plan"]["run"] == [1]
            assert len(result["blocks"]) == 1 and result["blocks"][0]["step"]["pan"] == -10
            assert result["timing"]["llm_ms"] == 0
            await expect(page.locator("#timing")).to_contain_text("direct")
            for name in ("top", "wrist", "orbit"):
                btn = page.locator(f'[data-view="{name}"]')
                await btn.click()
                await expect(btn).to_have_attribute("aria-pressed", "true")
            await page.locator("#joints input").first.press("Home")
            await expect(page.locator("#resetBtn")).to_be_enabled()
            assert (await state(client))["positions"]["shoulder_pan"] < 1300
            await page.locator("#resetBtn").click()
            await expect(page.locator("#caption")).to_contain_text("Scene reset")
            await page.locator("#graspBtn").click()
            await expect(page.locator("#caption")).to_contain_text("Green cube raised", timeout=14000)
            held = await state(client)
            assert held["blocks_mm"]["mint"][2] > 90
            assert held["mint_pick_path"] is None
            await page.locator('[data-action="open"]').click()
            await expect(page.locator("#resetBtn")).to_be_enabled()
            await asyncio.sleep(.4)
            assert (await state(client))["blocks_mm"]["mint"][2] < 25
            await page.set_viewport_size({"width": 390, "height": 830})
            assert await page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            assert await page.evaluate("window.mediaCalls") == []
            assert not errors
        finally:
            await browser.close()


def test_browser():
    asyncio.run(exercise())
