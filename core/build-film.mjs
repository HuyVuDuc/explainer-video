#!/usr/bin/env node
/**
 * explainer-video · core/build-film.mjs
 * One-Command End-to-End Film Pipeline:
 * 1. Runs dual-aspect (or target-aspect) Readcheck QA on the HTML scene.
 * 2. Extracts window.EXPLAINER_META (duration, narration, events, bgm).
 * 3. Generates local VieNeu TTS (edge-tts only with --tts-engine edge) + aligned .srt captions (if narration is defined & --with-voice is set)
 *    and mixes procedural Foley SFX + sidechain-ducked BGM to -14 LUFS WAV.
 *    A failing voice engine stops the build; --require-voice also stops it when the film has no narration.
 * 4. Renders deterministic H.264 MP4 + optional animated WebP + static poster.
 */

import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { startStaticServer, REPO_ROOT, isDirectCliRun, resolvePythonBin } from "./render/server.mjs";
import { launchHeadlessBrowser, resolveTargetUrl } from "./render/browser.mjs";
import { runReadcheck } from "./render/readcheck.mjs";
import { renderExplainer } from "./render/render-video.mjs";

const VOICE_OFFSET = 0.25; // seconds before the voice starts, used for the mix and the .srt when the narration is one text

export async function buildCompleteFilm({
  target,
  aspect = "16:9",
  fps = 30,
  outMp4,
  outWebp = null,
  outPoster = null,
  withVoice = true,
  ttsEngine = "vieneu",
  voice = null,
  bgmOverride = null,
  skipQa = false,
  requireVoice = false,
} = {}) {
  const browser = await launchHeadlessBrowser();
  try {
    if (!skipQa) {
      const qa = await runReadcheck({ target, aspects: [aspect], samples: 6, browserInstance: browser });
      if (!qa.passed) {
        throw new Error(`Readcheck QA failed for ${target} (${aspect}):\n` + JSON.stringify(qa.aspects[aspect].issues, null, 2));
      }
    }

    // Inspect scene metadata
    const resolved = resolveTargetUrl(target, "", REPO_ROOT);
    const srv = await startStaticServer({ rootDir: REPO_ROOT, extraMount: resolved.extraMount });
    let meta;
    try {
      const ctx = await browser.newContext({ viewport: { width: 1920, height: 1080 } });
      const page = await ctx.newPage();
      const extraQ = resolved.extraQuery ? `&${resolved.extraQuery}` : "";
      await page.goto(`${srv.baseUrl}${resolved.urlPath}?aspect=${encodeURIComponent(aspect)}&capture=1${extraQ}`, {
        waitUntil: "networkidle",
      });
      await page.waitForFunction(() => window.READY === true, null, { timeout: 12000 });
      meta = await page.evaluate(() => ({
        ...(window.EXPLAINER_META || {}),
        duration: window.DUR || (window.EXPLAINER_META && window.EXPLAINER_META.duration) || 12,
        events: window.EV || (window.EXPLAINER_META && window.EXPLAINER_META.events) || [],
      }));
      await ctx.close();
    } finally {
      await srv.close();
    }

    const tmpWork = fs.mkdtempSync(path.join(os.tmpdir(), "explainer-film-"));
    let mixWav = null;
    try {
      let voiceWav = null;
      let spoken = null;
      const timedLines = Boolean(meta.narration) && typeof meta.narration !== "string"; // [{ at, text }]
      const voiceOffset = timedLines ? 0 : VOICE_OFFSET;
      if (withVoice && meta.narration && meta.narration.length !== 0) {
        voiceWav = path.join(tmpWork, "voice.wav");
        const outSrt = path.join(tmpWork, "captions.srt");
        const pyBin = resolvePythonBin();
        let speech = ["--text", meta.narration];
        if (timedLines) {
          const linesPath = path.join(tmpWork, "lines.json");
          fs.writeFileSync(linesPath, JSON.stringify(meta.narration));
          speech = ["--lines-file", linesPath, "--film-duration", String(meta.duration)];
        }
        const ttsOut = execFileSync(
          pyBin,
          [
            path.join(REPO_ROOT, "core/audio/tts_align.py"),
            "--srt-offset",
            String(voiceOffset),
            ...speech,
            "--lang",
            meta.lang || (ttsEngine === "edge" ? "en" : "vi"),
            "--engine",
            ttsEngine,
            ...(voice ? ["--voice", voice] : []),
            "--out-wav",
            voiceWav,
            "--out-srt",
            outSrt,
          ],
          { stdio: ["ignore", "pipe", "inherit"], encoding: "utf-8" } // warnings go straight to the user
        );
        spoken = JSON.parse(ttsOut.trim().split("\n").pop());
      }
      if (requireVoice && !spoken) {
        throw new Error("--require-voice: no voice was made (no narration, or --no-voice)");
      }
      if (spoken?.cues && outMp4) {
        fs.mkdirSync(path.dirname(path.resolve(outMp4)), { recursive: true });
        fs.copyFileSync(path.join(tmpWork, "captions.srt"), outMp4.replace(/\.mp4$/i, ".srt"));
      }

      if (outMp4) {
        mixWav = path.join(tmpWork, "mix.wav");
        const eventsPath = path.join(tmpWork, "events.json");
        fs.writeFileSync(eventsPath, JSON.stringify(meta.events || []));
        const mixArgs = [
          path.join(REPO_ROOT, "core/audio/mix_master.py"),
          "--duration",
          String(meta.duration),
          "--bgm",
          bgmOverride || meta.bgm || "editorial_pulse",
          "--events-json",
          eventsPath,
          "--out",
          mixWav,
        ];
        if (voiceWav && fs.existsSync(voiceWav)) {
          mixArgs.push("--voice", voiceWav, "--voice-offset", String(voiceOffset));
        }
        execFileSync(resolvePythonBin(), mixArgs, { stdio: "pipe" });
      }

      const res = await renderExplainer({
        target,
        aspect,
        fps,
        duration: meta.duration,
        outMp4,
        outWebp,
        outPoster,
        audioPath: mixWav,
        browserInstance: browser,
      });

      return {
        ok: true,
        id: meta.id,
        duration: meta.duration,
        aspect,
        voiceEngine: spoken ? spoken.engine : null,
        voice: spoken ? spoken.voice : null,
        outMp4,
        outWebp,
        outPoster,
      };
    } finally {
      fs.rmSync(tmpWork, { recursive: true, force: true });
    }
  } finally {
    await browser.close();
  }
}

if (isDirectCliRun(import.meta.url)) {
  const args = process.argv.slice(2);
  if (!args.length || args.includes("--help")) {
    console.log(`Usage: node core/build-film.mjs <style-or-html> --out <film.mp4> [--aspect 16:9|9:16] [--fps 30] [--no-voice | --require-voice] [--voice "Hải Đăng"] [--tts-engine vieneu|edge] [--webp <preview.webp>] [--poster <poster.webp>]`);
    process.exit(0);
  }
  const getOpt = (f, d = null) => {
    const i = args.indexOf(f);
    return i >= 0 && i + 1 < args.length ? args[i + 1] : d;
  };
  buildCompleteFilm({
    target: args[0],
    aspect: getOpt("--aspect", "16:9"),
    fps: Number(getOpt("--fps", "30")),
    outMp4: getOpt("--out"),
    outWebp: getOpt("--webp"),
    outPoster: getOpt("--poster"),
    withVoice: !args.includes("--no-voice"),
    ttsEngine: getOpt("--tts-engine", "vieneu"),
    voice: getOpt("--voice"),
    bgmOverride: getOpt("--bgm"),
    skipQa: args.includes("--skip-qa"),
    requireVoice: args.includes("--require-voice"),
  })
    .then((r) => console.log(JSON.stringify(r)))
    .catch((e) => {
      console.error("Build failed:", e.message);
      process.exit(1);
    });
}
