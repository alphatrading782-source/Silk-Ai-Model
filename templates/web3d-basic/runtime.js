/**
 * SILK web runtime: error capture + a machine-readable report.
 *
 * Include this before your scene code. After 12 frames it writes a
 * <pre id="silk-report"> element that the headless verifier reads. That is how
 * SILK proves a page actually rendered instead of guessing.
 */
const errors = [];
window.SILK_ERRORS = errors;

window.addEventListener("error", (event) => {
  errors.push(String(event.message || event.error || "unknown error"));
});
window.addEventListener("unhandledrejection", (event) => {
  errors.push("unhandled rejection: " + String(event.reason));
});

function canvasInfo() {
  const canvases = Array.from(document.querySelectorAll("canvas"));
  let webgl = false;
  let version = null;
  for (const canvas of canvases) {
    let gl = null;
    try {
      gl = canvas.getContext("webgl2") || canvas.getContext("webgl");
    } catch (error) {
      errors.push("getContext failed: " + String(error));
    }
    if (gl) {
      webgl = true;
      version = gl.getParameter(gl.VERSION);
      break;
    }
  }
  return { canvases: canvases.length, webgl, webglVersion: version };
}

export function report(extra = {}) {
  const payload = {
    ok: errors.length === 0,
    frames: window.SILK_FRAMES || 0,
    ...canvasInfo(),
    info: window.SILK_INFO || {},
    errors,
    ...extra,
  };
  let element = document.getElementById("silk-report");
  if (!element) {
    element = document.createElement("pre");
    element.id = "silk-report";
    element.style.display = "none";
    document.body.appendChild(element);
  }
  element.textContent = JSON.stringify(payload);
  window.SILK_REPORT = payload;
  return payload;
}

let frames = 0;

function tick() {
  frames += 1;
  window.SILK_FRAMES = frames;
  if (frames >= 12) {
    report();
    return;
  }
  requestAnimationFrame(tick);
}

requestAnimationFrame(tick);
