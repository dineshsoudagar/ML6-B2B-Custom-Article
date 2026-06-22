const form = document.querySelector("#generate-form");
const submitButton = document.querySelector("#submit-button");
const progress = document.querySelector("#progress");
const statusBadge = document.querySelector("#run-status");
const previewTab = document.querySelector("#preview-tab");
const assetsTab = document.querySelector("#assets-tab");
const manifestTab = document.querySelector("#manifest-tab");
const markdownTab = document.querySelector("#markdown-tab");
const themeToggle = document.querySelector("#theme-toggle");
const promptField = document.querySelector("#prompt-field");
const promptInput = form.elements.prompt;
const autoCountField = document.querySelector("#auto-count-field");
let currentPayload = null;
let activeArticleIndex = 0;

const savedTheme = localStorage.getItem("b2b-theme");
const preferredTheme = window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
setTheme(savedTheme || preferredTheme);
syncArticleMode();
loadDefaultConfig();

themeToggle.addEventListener("click", () => {
  const nextTheme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  setTheme(nextTheme);
  localStorage.setItem("b2b-theme", nextTheme);
});

document.querySelectorAll('input[name="article_mode"]').forEach((input) => {
  input.addEventListener("change", syncArticleMode);
});

document.querySelectorAll(".tabs button").forEach((button) => {
  button.addEventListener("click", () => {
    document.querySelectorAll(".tabs button").forEach((item) => item.classList.remove("active"));
    document.querySelectorAll(".tab-pane").forEach((pane) => pane.classList.remove("active"));
    button.classList.add("active");
    document.querySelector(`#${button.dataset.tab}-tab`).classList.add("active");
  });
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  setBusy(true);
  setStatus("Running", "running");

  const data = new FormData(form);
  ["extract_images", "use_cache", "write_prompts", "ocr", "vlm"].forEach((name) => {
    data.set(name, form.elements[name].checked ? "true" : "false");
  });

  try {
    const response = await fetch("/api/generate-article", { method: "POST", body: data });
    const payload = await response.json();
    if (!response.ok) {
      renderError(payload);
      setStatus("Failed", "failed");
      return;
    }
    renderResult(payload);
    setStatus("Completed", "done");
  } catch (error) {
    renderError({ detail: error.message || String(error) });
    setStatus("Failed", "failed");
  } finally {
    setBusy(false);
  }
});

async function loadDefaultConfig() {
  try {
    const response = await fetch("/api/config");
    if (!response.ok) return;
    const config = await response.json();
    if (config.base_url) form.elements.base_url.value = config.base_url;
    if (config.model) form.elements.model.value = config.model;
  } catch (_error) {
    // Keep static defaults when the config endpoint is unavailable.
  }
}

function setBusy(isBusy) {
  submitButton.disabled = isBusy;
  progress.hidden = !isBusy;
}

function setStatus(text, state) {
  statusBadge.textContent = text;
  statusBadge.className = `status ${state}`;
}

function renderResult(payload) {
  document.body.classList.add("has-result");
  currentPayload = payload;
  activeArticleIndex = 0;
  renderSelectedArticle();
}

function renderSelectedArticle(index = activeArticleIndex) {
  const articles = Array.isArray(currentPayload?.articles) ? currentPayload.articles : [];
  activeArticleIndex = Math.min(Math.max(index, 0), Math.max(articles.length - 1, 0));
  const article = articles[activeArticleIndex]?.article_json || {};
  renderPreview(article, articles);
  renderAssets(currentPayload, article);
  renderManifest(currentPayload);
  renderMarkdown(articles[activeArticleIndex]?.article_markdown || "");
}

function renderPreview(article, articles = []) {
  const body = article.article || {};
  const assets = Array.isArray(article.assets) ? article.assets : [];
  const logos = assets.filter((asset) => String(asset.usage || "").toLowerCase().includes("logo"));
  const hero = assets.find((asset) => asset.url && !String(asset.usage || "").toLowerCase().includes("logo"));
  const blocks = Array.isArray(body.body_blocks) ? body.body_blocks : [];
  const sellingPoints = Array.isArray(body.selling_points) ? body.selling_points : [];

  previewTab.innerHTML = `
    <div class="article-preview">
      ${articleSwitcher(articles)}
      <div class="logo-row">
        ${logos.map((asset) => imageTag(asset)).join("")}
      </div>
      <h2>${escapeHtml(body.headline || "Untitled article")}</h2>
      <p class="subheadline">${escapeHtml(body.subheadline || "")}</p>
      ${hero ? `<img class="hero-image" src="${escapeAttr(hero.url)}" alt="${escapeAttr(hero.caption || hero.usage || "")}" />` : ""}
      <div class="body-blocks">${blocks.map((block) => `<p>${escapeHtml(block)}</p>`).join("")}</div>
      ${sellingPoints.length ? `<section class="selling-points"><h3>Selling Points</h3><ul>${sellingPoints.map((point) => `<li>${escapeHtml(point)}</li>`).join("")}</ul></section>` : ""}
      ${body.pull_quote ? `<blockquote>${escapeHtml(body.pull_quote)}</blockquote>` : ""}
      ${body.cta ? `<p><strong>CTA:</strong> ${escapeHtml(body.cta)}</p>` : ""}
    </div>
  `;
  previewTab.querySelectorAll("[data-article-index]").forEach((button) => {
    button.addEventListener("click", () => renderSelectedArticle(Number(button.dataset.articleIndex || 0)));
  });
}

function renderAssets(payload, article) {
  const articleAssets = Array.isArray(article.assets) ? article.assets : [];
  const topAssets = payload.asset_catalogs?.top_assets?.data?.assets || [];
  const assets = [...articleAssets, ...topAssets].filter((asset, index, list) => {
    const key = `${asset.role || asset.catalog_role || ""}:${asset.asset_id || asset.image_id || ""}`;
    return asset.url && list.findIndex((candidate) => `${candidate.role || candidate.catalog_role || ""}:${candidate.asset_id || candidate.image_id || ""}` === key) === index;
  });

  assetsTab.innerHTML = `
    <h2>Selected Assets</h2>
    ${assets.length ? `<div class="asset-grid">${assets.map(assetCard).join("")}</div>` : "<p>No selected asset URLs were available.</p>"}
  `;
}

function renderManifest(payload) {
  const manifest = payload.manifest || {};
  const timing = manifest.timing || {};
  const stages = Array.isArray(timing.stages) ? timing.stages : [];
  const warnings = Array.isArray(manifest.warnings) ? manifest.warnings : [];

  manifestTab.innerHTML = `
    <div class="manifest-grid">
      <div class="metric"><span>Status</span><strong>${escapeHtml(manifest.status || payload.status || "")}</strong></div>
      <div class="metric"><span>Total</span><strong>${escapeHtml(timing.total_duration || "")}</strong></div>
      <div class="metric"><span>Run ID</span><strong>${escapeHtml(payload.run_id || "")}</strong></div>
    </div>
    <h2>Stage Timing</h2>
    <ul class="timing-list">${stages.map((stage) => `<li>${escapeHtml(stage.name || "")}: ${escapeHtml(stage.duration || "")}</li>`).join("")}</ul>
    ${warnings.length ? `<section class="warnings"><h2>Warnings</h2><ul>${warnings.map((warning) => `<li>${escapeHtml(warning)}</li>`).join("")}</ul></section>` : ""}
    <h2>Manifest JSON</h2>
    <pre>${escapeHtml(JSON.stringify(manifest, null, 2))}</pre>
  `;
}

function renderMarkdown(markdown) {
  markdownTab.innerHTML = `<pre>${escapeHtml(markdown || "No Markdown artifact was returned.")}</pre>`;
}

function renderError(payload) {
  document.body.classList.add("has-result");
  const message = payload.detail || payload.error || "Generation failed.";
  previewTab.innerHTML = `<p class="error">${escapeHtml(typeof message === "string" ? message : JSON.stringify(message))}</p>`;
  assetsTab.innerHTML = "";
  manifestTab.innerHTML = payload.manifest ? `<pre>${escapeHtml(JSON.stringify(payload.manifest, null, 2))}</pre>` : "";
  markdownTab.innerHTML = "";
}

function syncArticleMode() {
  const mode = form.elements.article_mode?.value || "prompt";
  const isAuto = mode === "auto";
  promptField.hidden = isAuto;
  autoCountField.hidden = !isAuto;
  promptInput.required = !isAuto;
  submitButton.textContent = isAuto ? "Generate Articles" : "Generate Article";
}

function articleSwitcher(articles) {
  if (!Array.isArray(articles) || articles.length <= 1) return "";
  return `
    <div class="article-switcher" aria-label="Generated articles">
      ${articles.map((item, index) => {
        const title = item.article_json?.article?.headline || item.article_json?.topic_title || `Article ${index + 1}`;
        const active = index === activeArticleIndex ? "active" : "";
        return `<button type="button" class="${active}" data-article-index="${index}">${escapeHtml(title)}</button>`;
      }).join("")}
    </div>
  `;
}

function imageTag(asset) {
  if (!asset.url) return "";
  return `<img src="${escapeAttr(asset.url)}" alt="${escapeAttr(asset.caption || asset.usage || asset.asset_id || "")}" />`;
}

function assetCard(asset) {
  const label = asset.caption || asset.description || asset.reason || asset.usage || asset.asset_id || "Visual asset";
  return `
    <figure class="asset-item">
      <img src="${escapeAttr(asset.url)}" alt="${escapeAttr(label)}" />
      <div>${escapeHtml(label)}</div>
    </figure>
  `;
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function escapeAttr(value) {
  return escapeHtml(value).replaceAll("`", "&#096;");
}

function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  themeToggle.setAttribute("aria-label", theme === "dark" ? "Switch to light theme" : "Switch to dark theme");
}
