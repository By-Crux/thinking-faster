/* Copy or download any figure without a video as a PNG: chart, legend and caption, at twice screen resolution.
   The rendering library (html-to-image) loads on the first click only. */
(function () {
  const LIB = "https://cdn.jsdelivr.net/npm/html-to-image@1.11.11/dist/html-to-image.js";
  const SEL = "figure.panel, figure.chart, .setup-fig, .rider-fig";
  let libP = null;
  const lib = () => libP || (libP = new Promise((res, rej) => {
    const s = document.createElement("script");
    s.src = LIB; s.onload = () => res(window.htmlToImage); s.onerror = rej;
    document.head.appendChild(s);
  }));

  const css = document.createElement("style");
  css.textContent = `
    .fig-export-host { position: relative; }
    .fig-tools { position: absolute; top: 10px; right: 10px; display: flex; gap: 6px; opacity: 0; transition: opacity .15s; z-index: 2; }
    .fig-export-host:hover .fig-tools, .fig-tools:focus-within { opacity: 1; }
    @media (hover: none) { .fig-tools { opacity: 1; } }
    .fig-tools button { font: 500 12px/1 Archivo, -apple-system, sans-serif; color: #4b3fd6; background: rgba(255,255,255,.94);
      border: 1px solid #e1defa; border-radius: 999px; padding: 6px 11px; cursor: pointer; }
    .fig-tools button:hover { border-color: #4b3fd6; }`;
  document.head.appendChild(css);

  const fileName = (el) => {
    const cap = el.querySelector("figcaption b");
    const m = cap && cap.textContent.match(/Figure (\d+)/);
    if (m) return `thinking-faster-figure-${m[1]}.png`;
    const title = (el.closest(".arm") || el).querySelector("h4");
    return `thinking-faster-${(title ? title.textContent : "figure").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "")}.png`;
  };
  const render = async (el) => (await lib()).toBlob(el, {
    pixelRatio: 2, backgroundColor: "#ffffff",
    filter: (n) => !(n.classList && n.classList.contains("fig-tools")),
  });
  const flash = (b, text) => { const old = b.textContent; b.textContent = text; setTimeout(() => (b.textContent = old), 1400); };

  window.figureExport = { render, fileName };  // for checking from the console

  document.querySelectorAll(SEL).forEach((el) => {
    if (el.querySelector("video") || el.closest(".fig-export-host")) return;
    el.classList.add("fig-export-host");
    const bar = document.createElement("div");
    bar.className = "fig-tools";
    bar.innerHTML = '<button type="button" data-act="copy" title="Copy the figure as an image">Copy</button>' +
                    '<button type="button" data-act="png" title="Download the figure as a PNG">PNG</button>';
    bar.addEventListener("click", async (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      e.preventDefault(); e.stopPropagation();
      try {
        if (b.dataset.act === "png") {
          const blob = await render(el);
          const a = document.createElement("a");
          a.href = URL.createObjectURL(blob); a.download = fileName(el); a.click();
          setTimeout(() => URL.revokeObjectURL(a.href), 2000);
          flash(b, "Saved");
        } else {
          await navigator.clipboard.write([new ClipboardItem({ "image/png": render(el) })]);
          flash(b, "Copied");
        }
      } catch (err) {
        console.error(err);
        flash(b, "Failed");
      }
    });
    el.appendChild(bar);
  });
})();
