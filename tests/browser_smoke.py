"""Reproducible real-browser check for a running replay server.

Run the app in one terminal, then:

    .venv/bin/python tests/browser_smoke.py

This script intentionally is not named ``test_*.py``: numerical unit tests do
not require a graphical browser, while this checks actual Dash/Plotly control
interactions in headless Firefox.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from time import sleep

from selenium import webdriver
from selenium.webdriver.common.action_chains import ActionChains
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8050")
    parser.add_argument(
        "--screenshot",
        type=Path,
        default=Path("results/browser/replay_browser_check.png"),
    )
    parser.add_argument("--firefox", default="/usr/bin/firefox-esr")
    args = parser.parse_args()

    options = Options()
    options.add_argument("-headless")
    options.binary_location = args.firefox
    driver = webdriver.Firefox(options=options)
    driver.set_window_size(1480, 1100)
    wait = WebDriverWait(driver, 30)

    def selected(control_id: str) -> str:
        return driver.find_element(
            By.CSS_SELECTOR, f"#{control_id} .Select-value-label"
        ).text

    def choose(control_id: str, text: str) -> None:
        driver.find_element(
            By.CSS_SELECTOR, f"#{control_id} .Select-control"
        ).click()
        wait.until(
            lambda current: any(
                element.text == text
                for element in current.find_elements(
                    By.CSS_SELECTOR, ".VirtualizedSelectOption"
                )
            )
        )
        option = next(
            element
            for element in driver.find_elements(
                By.CSS_SELECTOR, ".VirtualizedSelectOption"
            )
            if element.text == text
        )
        ActionChains(driver).move_to_element(option).click().perform()
        wait.until(lambda _current: selected(control_id) == text)

    try:
        driver.get(args.url)
        wait.until(
            EC.text_to_be_present_in_element(
                (By.TAG_NAME, "h1"), "Continuous joystick"
            )
        )
        wait.until(
            lambda current: len(
                current.find_elements(By.CLASS_NAME, "js-plotly-plot")
            )
            == 5
        )
        wait.until(
            lambda current: current.execute_script(
                "const g=document.querySelector('#brain-graph .js-plotly-plot');"
                "return !!g?._fullLayout?.scene?._scene"
            )
        )
        print("  loaded five Plotly panels")

        # A real pointer drag must update Plotly's 3-D camera state.
        camera_script = (
            "const g=document.querySelector('#brain-graph .js-plotly-plot');"
            "return JSON.stringify(g.layout.scene.camera);"
        )
        camera_before = driver.execute_script(camera_script)
        brain_canvas = driver.find_element(By.CSS_SELECTOR, "#brain-graph canvas")
        ActionChains(driver).move_to_element(brain_canvas).click_and_hold().move_by_offset(
            70, 25
        ).release().perform()
        wait.until(
            lambda current: current.execute_script(camera_script) != camera_before
        )
        print("  pointer drag rotates the 3-D camera")

        slider = driver.find_element(
            By.CSS_SELECTOR, '#time-slider [role="slider"]'
        )
        start = int(slider.get_attribute("aria-valuenow"))
        driver.find_element(By.ID, "play-button").click()
        wait.until(
            EC.text_to_be_present_in_element((By.ID, "play-button"), "Pause")
        )
        sleep(0.7)
        moved = int(slider.get_attribute("aria-valuenow"))
        assert moved > start
        driver.find_element(By.ID, "play-button").click()
        wait.until(EC.text_to_be_present_in_element((By.ID, "play-button"), "Play"))
        print("  play/pause advances the timeline")

        # Exercise the highest paper band; this would fail if spectra had been
        # silently limited to the 250-Hz display-trace Nyquist frequency.
        band_control = driver.find_element(
            By.CSS_SELECTOR, "#band-select .Select-control"
        )
        band_control.click()
        ActionChains(driver).send_keys(Keys.END).send_keys(Keys.ENTER).perform()
        wait.until(
            lambda _current: selected("band-select") == "Paper band · 140–190 Hz"
        )
        choose("participant-select", "RH · right frontal")
        wait.until(
            EC.text_to_be_present_in_element((By.ID, "coverage-note"), "Participant RH")
        )
        choose("segment-select", "Tracking epoch 1 · 60.0 s")
        print("  participant, band, and inferred-epoch controls update")

        # Emit the complete Plotly payload produced by clicking the sixth 3-D
        # marker. This checks the browser event and the Dash selection callback.
        driver.execute_script(
            """
            const g=document.querySelector('#brain-graph .js-plotly-plot');
            const i=5, tr=g._fullData[2];
            const p={curveNumber:2,pointNumber:i,pointIndex:i,
                     x:tr.x[i],y:tr.y[i],z:tr.z[i],
                     customdata:tr.customdata[i],data:g.data[2],fullData:tr};
            g.emit('plotly_click',{points:[p],event:{}});
            """
        )
        wait.until(lambda _current: selected("electrode-select") == "E6")
        wait.until(
            lambda current: current.execute_script(
                "const g=document.querySelector('#brain-graph .js-plotly-plot');"
                "return !!g?._fullLayout?.scene?._scene && "
                "g._fullData?.[3]?.name?.includes('E6')"
            )
        )
        print("  brain electrode click selects E6")

        rail = driver.find_element(By.CSS_SELECTOR, "#time-slider .rc-slider-rail")
        ActionChains(driver).move_to_element(rail).move_by_offset(
            int(rail.size["width"] * 0.22), 0
        ).click().perform()
        wait.until(
            lambda current: int(
                current.find_element(
                    By.CSS_SELECTOR, '#time-slider [role="slider"]'
                ).get_attribute("aria-valuenow")
            )
            > 100
        )
        wait.until(
            lambda current: "E6" in current.find_element(
                By.ID, "metric-activity"
            ).text
        )
        print("  slider updates the selected frame and activity metric")

        output = args.screenshot.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        assert driver.save_screenshot(str(output))
        print(
            "Browser smoke check passed: play/pause, participant, epoch, band, "
            f"brain electrode/rotation, and time slider. Screenshot: {output}"
        )
    finally:
        driver.quit()


if __name__ == "__main__":
    main()
