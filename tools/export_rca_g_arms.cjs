// Offline MP4 companion. Only encode the actual browser-rendered clinical study
// preview, without an intermediate image sequence or patient metadata.
// node tools/export_rca_g_arms.cjs <output folder> <Edge executable>
const fs = require("node:fs");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
const {once} = require("node:events");
const {spawn, execFileSync} = require("node:child_process");
const {Readable} = require("node:stream");
const {pipeline} = require("node:stream/promises");
const {chromium} = require("playwright");
const assert = require("node:assert/strict");
const root = path.resolve(process.argv[2]);
const file = path.join(root, "rca_arms.mp4");
const temporary = path.join(root, "rca_arms.pending-" + process.pid + ".mp4");
const width = 1600, height = 900, fps = 30;

async function* capture(page) {
  await page.goto(pathToFileURL(path.join(root, "cine.html")).href + "?step=1");
  await page.waitForSelector("#stage[data-ready=true]");
  await page.addStyleTag({content: `
    nav a, .cam, .tools, .scale, .ctrl, #evidenceImage span {display:none}
    #player {grid-template-columns:1fr;padding:10px 16px}
    #study {min-height:154px}
    #stage {min-height:378px}
    .scrub small {font-weight:580;color:#94e1d6}
    #evidenceImage img {width:172px}
    #detail,.readout {font-size:14px}
    footer {font-size:14px}
  `});
  const ids = await page.evaluate(async () => {
    await document.fonts.ready;
    framing();
    if (playing || stage.dataset.engine !== "webgl" || frames.length !== 281)
      throw Error("Expected offline WebGL and 281 samples");
    return branches.map(b => b.id);
  });
  const shot = async (i, id = null) => {
    await page.evaluate(async ({i, id}) => {
      if (id) {
        const b = branches.find(arm => arm.id === id);
        select(b);
        if (!active("isolate")) $("isolate").click();
        if (!active("focus")) $("focus").click();
        i = 8 * (b.review - 1);
      }
      document.querySelector(".scrub small").textContent = id
        ? "分段静帧复核　/　" + id + "　·　局部放大"
        : "全序列　/　36 步 · 281 个位置　·　演示速度";
      jump(i);
      await Promise.all([...document.images].filter(img => img.hasAttribute("src")).map(img => img.decode()));
      await new Promise(requestAnimationFrame);
      if (+stage.dataset.index !== i || (id && stage.dataset.selected !== id) ||
          document.documentElement.scrollHeight > innerHeight ||
          document.documentElement.scrollWidth > innerWidth)
        throw Error("Inconsistent capture at " + i);
      for (const v of [2, 3]) {
        const src = data.images[v][Math.round(frames[i]["s" + v])];
        if ($("s" + v).querySelector("img").src !== new URL(src, document.baseURI).href)
          throw Error("XA image mismatch");
      }
    }, {i, id});
    return page.screenshot({type:"png", animations:"disabled"});
  };
  for (let i = 0; i < 281; i++) yield await shot(i);
  for (const id of ids) {
    const still = await shot(0, id);
    for (let n = 0; n < fps * 2; n++) yield still;
  }
}

async function encode(page) {
  const ff = spawn("ffmpeg", [
    "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
    "-f", "image2pipe", "-framerate", String(fps), "-vcodec", "png", "-i", "pipe:0",
    "-map_metadata", "-1", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "14",
    "-vf", "scale=iw:ih:out_color_matrix=bt709,format=yuv420p",
    "-color_primaries", "bt709", "-colorspace", "bt709", "-color_trc", "bt709",
    "-movflags", "+faststart", temporary
  ], {windowsHide: true, stdio: ["pipe", "ignore", "inherit"]});
  let count = 0;
  async function* counted() {
    for await (const picture of capture(page)) {
      count++;
      yield picture;
    }
  }
  const done = once(ff, "close");
  try {
    await pipeline(Readable.from(counted()), ff.stdin);
    assert.equal((await done)[0], 0);
  } finally {
    if (ff.exitCode === null) ff.kill();
    await done;
  }
  const info = JSON.parse(execFileSync("ffprobe", [
    "-v", "error", "-show_streams", "-of", "json", temporary
  ], {encoding:"utf8", windowsHide:true}));
  assert.equal(info.streams.length, 1);
  const stream = info.streams[0];
  assert.equal(stream.codec_name, "h264");
  assert.equal(stream.pix_fmt, "yuv420p");
  assert.deepEqual([stream.width, stream.height], [width, height]);
  assert.equal(+stream.nb_frames, count);
  assert.equal(stream.avg_frame_rate, fps + "/1");
  assert.ok(Math.abs(+stream.duration - count / fps) < .002);
  execFileSync("ffmpeg", ["-v", "error", "-xerror", "-i", temporary, "-f", "null", "-"],
    {windowsHide:true});
  console.log("Verified", count, "frames at", fps, "fps,", stream.duration, "seconds");
}

(async () => {
  assert(!fs.existsSync(temporary));
  const browser = await chromium.launch({
    headless:true, executablePath:process.argv[3],
    args:["--disable-background-networking","--disable-sync"]
  });
  try {
    const page = await browser.newPage({viewport:{width, height}, offline:true, deviceScaleFactor:1});
    const errors = [];
    page.on("pageerror", e => errors.push(String(e)));
    page.on("request", r => {if (!/^(file:|blob:|about:|data:)/.test(r.url())) errors.push("external request")});
    await encode(page);
    assert.deepEqual(errors, []);
    fs.renameSync(temporary, file);
    console.log("Saved", path.basename(file), fs.statSync(file).size, "bytes");
  } finally {
    await browser.close();
    if (fs.existsSync(temporary)) fs.unlinkSync(temporary);
  }
})().catch(e => {console.error(e); process.exitCode = 1});
