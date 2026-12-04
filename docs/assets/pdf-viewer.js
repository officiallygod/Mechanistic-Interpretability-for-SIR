// Shared PDF viewer logic for docs/viewer.html (editorial theme) and docs/parallel/viewer.html (iOS theme).
// The pages provide the markup (ids below) and the styling; this module renders the PDF with PDF.js.
// URL parameters: ?file=<pdf path relative to the viewer page>&title=<display title>
import * as pdfjsLib from "https://cdn.jsdelivr.net/npm/pdfjs-dist@4.10.38/build/pdf.min.mjs";

// A worker script from another origin cannot be started directly; a same-origin blob that imports it can.
const WORKER_URL = "https://cdn.jsdelivr.net/npm/pdfjs-dist@4.10.38/build/pdf.worker.min.mjs";
const workerBlob = URL.createObjectURL(new Blob([`import "${WORKER_URL}";`], { type: "text/javascript" }));
pdfjsLib.GlobalWorkerOptions.workerPort = new Worker(workerBlob, { type: "module" });

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const file = params.get("file") || "";
const ZOOM_STEPS = [0.5, 0.67, 0.8, 0.9, 1, 1.1, 1.25, 1.5, 1.75, 2, 2.5, 3];

const state = { doc: null, scale: 1, fit: "width", rendered: new Map(), observer: null };

function showError(message) {
  $("pdfStatus").textContent = message;
  $("pdfStatus").hidden = false;
}

// Only same-site PDFs: no absolute URLs, no protocol tricks.
function isSafePath(path) {
  return path && !/^[a-z][a-z0-9+.-]*:/i.test(path) && !path.startsWith("//") && /\.pdf$/i.test(path.split(/[?#]/)[0]);
}

function fitScale(page) {
  const vp = page.getViewport({ scale: 1 });
  // Fit to the column, but keep pages at a readable width on wide screens.
  const avail = Math.min($("pdfPages").clientWidth - 64, 960);
  return Math.max(0.3, Math.min(3, avail / vp.width));
}

async function renderPage(num) {
  const holder = document.querySelector(`[data-page="${num}"]`);
  if (!holder || state.rendered.get(num) === state.scale) return;
  state.rendered.set(num, state.scale);
  const page = await state.doc.getPage(num);
  const vp = page.getViewport({ scale: state.scale });
  const ratio = window.devicePixelRatio || 1;
  const canvas = document.createElement("canvas");
  canvas.width = Math.floor(vp.width * ratio);
  canvas.height = Math.floor(vp.height * ratio);
  canvas.style.width = `${Math.floor(vp.width)}px`;
  canvas.style.height = `${Math.floor(vp.height)}px`;
  await page.render({ canvasContext: canvas.getContext("2d"), viewport: vp, transform: ratio !== 1 ? [ratio, 0, 0, ratio, 0, 0] : null }).promise;
  holder.replaceChildren(canvas);
}

async function layout() {
  const first = await state.doc.getPage(1);
  if (state.fit === "width") state.scale = fitScale(first);
  const base = first.getViewport({ scale: state.scale });
  state.rendered.clear();
  state.observer?.disconnect();
  const pages = $("pdfPages");
  pages.replaceChildren();
  for (let i = 1; i <= state.doc.numPages; i++) {
    const holder = document.createElement("div");
    holder.className = "pdf-page";
    holder.dataset.page = i;
    holder.style.width = `${Math.floor(base.width)}px`;
    holder.style.height = `${Math.floor(base.height)}px`;
    pages.appendChild(holder);
  }
  state.observer = new IntersectionObserver((entries) => {
    entries.forEach((e) => e.isIntersecting && renderPage(Number(e.target.dataset.page)));
  }, { root: pages, rootMargin: "600px 0px" });
  pages.querySelectorAll(".pdf-page").forEach((el) => state.observer.observe(el));
  $("zoomLabel").textContent = `${Math.round(state.scale * 100)}%`;
}

function currentPage() {
  const pages = $("pdfPages");
  const mid = pages.scrollTop + pages.clientHeight / 3;
  let n = 1;
  pages.querySelectorAll(".pdf-page").forEach((el) => { if (el.offsetTop <= mid) n = Number(el.dataset.page); });
  return n;
}

function goTo(n) {
  const target = document.querySelector(`[data-page="${Math.max(1, Math.min(state.doc.numPages, n))}"]`);
  if (target) $("pdfPages").scrollTo({ top: target.offsetTop - 16, behavior: "smooth" });
}

function zoom(dir) {
  const next = dir > 0
    ? ZOOM_STEPS.find((z) => z > state.scale + 0.001) ?? ZOOM_STEPS[ZOOM_STEPS.length - 1]
    : [...ZOOM_STEPS].reverse().find((z) => z < state.scale - 0.001) ?? ZOOM_STEPS[0];
  const page = currentPage();
  state.fit = null;
  state.scale = next;
  layout().then(() => goTo(page));
}

async function init() {
  const title = params.get("title") || file.split("/").pop() || "PDF";
  document.title = `${title} | MIS`;
  $("pdfTitle").textContent = title;
  if (!isSafePath(file)) return showError("No PDF selected. Open this viewer from a link on the site.");
  $("downloadLink").href = file;
  $("downloadLink").setAttribute("download", file.split("/").pop());
  $("rawLink").href = file;

  try {
    state.doc = await pdfjsLib.getDocument(file).promise;
  } catch (err) {
    return showError(`Could not load ${file}: ${err.message}`);
  }
  $("pageCount").textContent = state.doc.numPages;
  await layout();

  $("pdfPages").addEventListener("scroll", () => { $("pageInput").value = currentPage(); }, { passive: true });
  $("prevBtn").onclick = () => goTo(currentPage() - 1);
  $("nextBtn").onclick = () => goTo(currentPage() + 1);
  $("pageInput").onchange = (e) => goTo(Number(e.target.value) || 1);
  $("zoomIn").onclick = () => zoom(1);
  $("zoomOut").onclick = () => zoom(-1);
  $("fitBtn").onclick = () => { const p = currentPage(); state.fit = "width"; layout().then(() => goTo(p)); };
  let resizeTimer;
  window.addEventListener("resize", () => {
    if (state.fit !== "width") return;
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => { const p = currentPage(); layout().then(() => goTo(p)); }, 200);
  });
  document.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT") return;
    if (e.key === "ArrowRight" || e.key === "PageDown") { e.preventDefault(); goTo(currentPage() + 1); }
    if (e.key === "ArrowLeft" || e.key === "PageUp") { e.preventDefault(); goTo(currentPage() - 1); }
    if ((e.ctrlKey || e.metaKey) && (e.key === "+" || e.key === "=")) { e.preventDefault(); zoom(1); }
    if ((e.ctrlKey || e.metaKey) && e.key === "-") { e.preventDefault(); zoom(-1); }
  });
}

init();
