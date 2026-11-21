/* Lingestra camera capture (content script, TOP frame only, loaded before panel.js). Nothing here runs until panel.js
 * calls start(), which only happens while the user switched on "Use the browser's camera for Lingestra", the app allows it
 * and this tab was designated by the background as the one capture owner. It opens the camera with getUserMedia (the page's
 * own camera permission; Chrome lets several consumers share one camera), keeps the raw (un-mirrored) picture, encodes at
 * most 30 JPEGs per second (quality 0.7, at most 640x480 and 256 KiB) and hands each one to `post` as base64.
 * Back-pressure: one frame in flight at a time (until the background acks it), every other camera frame is dropped,
 * never queued. Frames are never stored, logged or sent anywhere but through `post`. stop() ends every track. */
(function () {
  "use strict";
  if (window !== window.top || (location.protocol !== "http:" && location.protocol !== "https:") || window.__lingestraCamera) return;

  const MAX_W = 640, MAX_H = 480, QUALITY = 0.7, RETRY_QUALITY = 0.5, MAX_BYTES = 256 * 1024;
  const MIN_INTERVAL_MS = 30;        // at most ~30 encoded frames per second
  const ACK_TIMEOUT_MS = 1500;       // an unanswered frame frees the slot after this long
  const WATCHDOG_MS = 250;           // rVFC mode only: keeps frames flowing in a hidden tab, where rVFC callbacks pause
  const CONSTRAINTS = { video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } }, audio: false };

  /* create({ root, post, previewCanvas, onError, onChange, forceMode }):
   *   root           shadow root that receives the (invisible) <video>
   *   post(msg)      sends to the background; returns false when the port is gone
   *   previewCanvas  () => canvas | null: the panel's own preview, painted straight from the camera (no round trip)
   *   onError(name)  getUserMedia failed or the camera stopped by itself (name = the DOMException name, or "insecure"/"ended")
   *   onChange()     started / stopped */
  function create(o) {
    const cap = document.createElement("canvas");
    const cctx = cap.getContext("2d", { alpha: false });
    const stats = { sent: 0, dropped: 0, acked: 0, previewed: 0, mode: "" };
    let gen = 0, running = false, stream = null, tracks = [], video = null, reader = null;
    let rvfc = 0, timer = 0, busy = false, busyTimer = 0, lastAt = 0, lastFrameAt = 0;

    const stopTracks = (s) => { for (const t of s.getTracks()) { try { t.stop(); } catch (e) { /* ignore */ } } };

    function release() { busy = false; clearTimeout(busyTimer); }

    function fit(w, h) {
      const s = Math.min(1, MAX_W / w, MAX_H / h);
      return [Math.max(1, Math.round(w * s)), Math.max(1, Math.round(h * s))];
    }

    // src: a VideoFrame or the <video>. Draws the preview (every frame) and, when no frame is in flight, encodes one.
    function handle(src, w, h, my) {
      if (!running || my !== gen || !w || !h) return;
      lastFrameAt = performance.now();
      const [cw, ch] = fit(w, h);
      const prev = o.previewCanvas && o.previewCanvas();
      if (prev) {
        if (prev.width !== cw || prev.height !== ch) { prev.width = cw; prev.height = ch; }
        prev.getContext("2d").drawImage(src, 0, 0, cw, ch);
        stats.previewed++;
      }
      const now = performance.now();
      if (busy) { stats.dropped++; return; }          // latest frame wins: a frame during an in-flight one is dropped
      if (now - lastAt < MIN_INTERVAL_MS) return;     // camera faster than 30 fps
      lastAt = now;
      if (cap.width !== cw || cap.height !== ch) { cap.width = cw; cap.height = ch; }
      cctx.drawImage(src, 0, 0, cw, ch);              // raw image: no mirroring or other transform
      busy = true;
      clearTimeout(busyTimer);
      busyTimer = setTimeout(release, ACK_TIMEOUT_MS);
      encode(my, QUALITY);
    }

    function encode(my, q) {
      cap.toBlob((blob) => {
        if (!running || my !== gen) return;
        if (blob && blob.size > MAX_BYTES && q > RETRY_QUALITY) { encode(my, RETRY_QUALITY); return; }
        if (!blob || blob.size < 4 || blob.size > MAX_BYTES) { stats.dropped++; release(); return; }
        const fr = new FileReader();
        fr.onerror = () => { stats.dropped++; release(); };
        fr.onload = () => {
          if (!running || my !== gen) return;
          const url = String(fr.result);
          const b64 = url.slice(url.indexOf(",") + 1);
          if (o.post({ type: "cam_frame", b64 })) stats.sent++; else release();
        };
        fr.readAsDataURL(blob);
      }, "image/jpeg", q);
    }

    async function pump(my) {
      try {
        for (;;) {
          const { value: f, done } = await reader.read();
          if (done || !running || my !== gen) { if (f) f.close(); break; }
          try { handle(f, f.displayWidth, f.displayHeight, my); } finally { f.close(); }
        }
      } catch (e) { /* cancelled by stop(), or the track ended: the "ended" listener reports it */ }
    }

    function makeVideo(s) {
      const v = document.createElement("video");
      v.muted = true;
      v.playsInline = true;
      v.setAttribute("aria-hidden", "true");
      for (const [k, val] of [["position", "absolute"], ["width", "1px"], ["height", "1px"], ["opacity", "0"], ["pointer-events", "none"]]) v.style.setProperty(k, val);
      v.srcObject = s;
      o.root.append(v);
      const p = v.play();
      if (p && p.catch) p.catch(() => {});
      return v;
    }

    async function start() {
      if (running) return;
      running = true;
      const my = ++gen;
      const md = navigator.mediaDevices;
      if (!md || typeof md.getUserMedia !== "function") { running = false; o.onError("insecure"); return; }
      let s;
      try { s = await md.getUserMedia(CONSTRAINTS); }
      catch (e) { if (my === gen) { running = false; o.onError((e && e.name) || "Error"); } return; }
      if (my !== gen) { stopTracks(s); return; }    // stopped while the browser was still opening the camera
      stream = s;
      tracks = s.getVideoTracks();
      if (!tracks.length) { stop(); o.onError("NotFoundError"); return; }
      tracks[0].addEventListener("ended", () => { if (my === gen && running) { stop(); o.onError("ended"); } });
      video = makeVideo(s);
      lastAt = lastFrameAt = 0;
      const mode = o.forceMode || (typeof window.MediaStreamTrackProcessor === "function" ? "processor"
        : video.requestVideoFrameCallback ? "rvfc" : "timer");
      stats.mode = mode;
      if (mode === "processor") {
        // VideoFrames arrive at the camera's rate and do not depend on page rendering, so a background tab keeps streaming.
        reader = new window.MediaStreamTrackProcessor({ track: tracks[0] }).readable.getReader();
        pump(my);
      } else if (mode === "rvfc") {
        const cb = () => { handle(video, video.videoWidth, video.videoHeight, my); rvfc = video.requestVideoFrameCallback(cb); };
        rvfc = video.requestVideoFrameCallback(cb);
        timer = setInterval(() => { // a hidden tab pauses rVFC; a timer is not tied to rendering
          if (performance.now() - lastFrameAt > WATCHDOG_MS && video.readyState >= 2) handle(video, video.videoWidth, video.videoHeight, my);
        }, 33);
      } else {
        timer = setInterval(() => { if (video.readyState >= 2) handle(video, video.videoWidth, video.videoHeight, my); }, 33);
      }
      o.onChange();
    }

    // Releases the camera right now. Returns true when something was running.
    function stop() {
      const was = running || !!stream;
      gen++;
      running = false;
      if (reader) { try { reader.cancel(); } catch (e) { /* ignore */ } reader = null; }
      clearInterval(timer);
      timer = 0;
      if (video) {
        if (rvfc && video.cancelVideoFrameCallback) { try { video.cancelVideoFrameCallback(rvfc); } catch (e) { /* ignore */ } }
        rvfc = 0;
        try { video.pause(); } catch (e) { /* ignore */ }
        video.srcObject = null;
        video.remove();
        video = null;
      }
      if (stream) { stopTracks(stream); stream = null; }
      release();
      cap.width = cap.height = 0;
      if (was) o.onChange();
      return was;
    }

    return {
      start, stop,
      ack() { stats.acked++; release(); },
      live: () => running && !!stream && tracks.length > 0 && tracks[0].readyState === "live",
      running: () => running,
      info: () => ({ running, mode: stats.mode, sent: stats.sent, dropped: stats.dropped, acked: stats.acked, previewed: stats.previewed,
        width: cap.width, height: cap.height, tracks: tracks.map((t) => t.readyState) }),
    };
  }

  window.__lingestraCamera = { create };
})();
