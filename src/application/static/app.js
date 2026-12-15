const form = document.querySelector("#geneForm");
const input = document.querySelector("#geneInput");
const button = document.querySelector("#searchButton");
const notice = document.querySelector("#notice");
const suggestions = document.querySelector("#suggestions");
const results = document.querySelector("#results");
const neighborRows = document.querySelector("#neighborRows");
const geneThreshold = document.querySelector("#geneThreshold");
const moduleThreshold = document.querySelector("#moduleThreshold");
const moduleSelect = document.querySelector("#moduleSelect");
const topGeneCount = document.querySelector("#topGeneCount");
let currentGeneQuery = "";
let moduleRequestVersion = 0;
let currentModulePayload = null;
let suggestionTimer;
let suggestionVersion = 0;

function showNotice(message, kind = "") {
  notice.textContent = message;
  notice.className = `notice ${kind}`.trim();
  notice.hidden = false;
}

function clearNotice() {
  notice.hidden = true;
  notice.textContent = "";
  notice.className = "notice";
}

function setText(selector, value) {
  const element = document.querySelector(selector);
  element.textContent = value == null || value === "" ? "—" : String(value);
}

function prettyNumber(value, digits = 3) {
  if (value == null || !Number.isFinite(Number(value))) return "—";
  return Number(value).toFixed(digits);
}

function prettyFdr(value) {
  if (value == null || !Number.isFinite(Number(value))) return "—";
  return Number(value).toExponential(2);
}

function appendCell(row, value, className = "") {
  const cell = document.createElement("td");
  if (className) cell.className = className;
  cell.textContent = value;
  row.append(cell);
  return cell;
}

function svgElement(name, attributes = {}) {
  const element = document.createElementNS("http://www.w3.org/2000/svg", name);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, String(value));
  return element;
}

function renderGraph(svg, graph, { interactive = false, radial = false } = {}) {
  svg.replaceChildren();
  const width = 900;
  const height = 580;
  const nodes = graph.nodes || [];
  if (!nodes.length) {
    const empty = svgElement("text", { x: width / 2, y: height / 2, "text-anchor": "middle", class: "empty-graph" });
    empty.textContent = "No genes meet this threshold.";
    svg.append(empty);
    return;
  }

  const selected = nodes.find((node) => node.is_selected);
  const centerX = width / 2;
  const centerY = height / 2;
  const positions = new Map();
  if (selected && radial) {
    positions.set(selected.gene_id, { x: centerX, y: centerY, labelX: centerX, labelY: centerY + 35, anchor: "middle" });
    const neighbors = nodes.filter((node) => !node.is_selected);
    const radius = neighbors.length > 36 ? 236 : 210;
    neighbors.forEach((node, index) => {
      const angle = -Math.PI / 2 + (2 * Math.PI * index) / Math.max(1, neighbors.length);
      const x = centerX + radius * Math.cos(angle);
      const y = centerY + radius * Math.sin(angle);
      const labelRadius = radius + 20;
      positions.set(node.gene_id, {
        x, y, labelX: centerX + labelRadius * Math.cos(angle),
        labelY: centerY + labelRadius * Math.sin(angle) + 3,
        anchor: Math.cos(angle) > 0.25 ? "start" : Math.cos(angle) < -0.25 ? "end" : "middle",
      });
    });
  } else {
    const radius = nodes.length > 24 ? 220 : nodes.length > 12 ? 195 : 155;
    nodes.forEach((node, index) => {
      const angle = -Math.PI / 2 + (2 * Math.PI * index) / nodes.length;
      const x = centerX + radius * Math.cos(angle);
      const y = centerY + radius * Math.sin(angle);
      const labelRadius = radius + 19;
      positions.set(node.gene_id, {
        x, y, labelX: centerX + labelRadius * Math.cos(angle),
        labelY: centerY + labelRadius * Math.sin(angle) + 3,
        anchor: Math.cos(angle) > 0.25 ? "start" : Math.cos(angle) < -0.25 ? "end" : "middle",
      });
    });
  }

  for (const edge of graph.edges || []) {
    const source = positions.get(edge.source);
    const target = positions.get(edge.target);
    if (!source || !target) continue;
    const touchesSelected = selected && (edge.source === selected.gene_id || edge.target === selected.gene_id);
    const line = svgElement("line", {
      x1: source.x, y1: source.y, x2: target.x, y2: target.y,
      class: `graph-edge ${edge.direction || "positive"}${touchesSelected ? " focus-edge" : selected ? " context-edge" : ""}${edge.absolute_r >= 0.8 ? " strong" : ""}`,
    });
    const title = svgElement("title");
    title.textContent = `${edge.source} — ${edge.target}: r = ${Number(edge.pearson_r).toFixed(3)}`;
    line.append(title);
    svg.append(line);
  }

  const degreeValues = nodes.map((node) => Number(node.degree || 0));
  const maxDegree = Math.max(1, ...degreeValues);
  for (const node of nodes) {
    const point = positions.get(node.gene_id);
    const group = svgElement("g", {
      class: `graph-node${node.is_selected ? " selected" : ""}${node.is_module_hub ? " hub" : ""}`,
      tabindex: interactive && !node.is_selected ? "0" : "-1",
      role: interactive && !node.is_selected ? "button" : "img",
      "aria-label": `${node.symbol}, ${node.module_id || "module unavailable"}${node.is_module_hub ? ", module hub" : ""}`,
    });
    const degree = Number(node.degree || 0);
    const radius = node.is_selected ? 14 : 6 + (degree / maxDegree) * 5;
    if (node.is_module_hub && !node.is_selected) {
      const d = radius * 1.1;
      group.append(svgElement("path", { d: `M ${point.x} ${point.y - d} L ${point.x + d} ${point.y} L ${point.x} ${point.y + d} L ${point.x - d} ${point.y} Z` }));
    } else {
      group.append(svgElement("circle", { cx: point.x, cy: point.y, r: radius }));
    }
    const title = svgElement("title");
    title.textContent = `${node.symbol} · ${node.module_id || "module not assigned"}${node.degree == null ? "" : ` · ${node.degree} displayed-threshold neighbors`}`;
    group.append(title);
    const label = svgElement("text", {
      x: point.labelX, y: point.labelY,
      "text-anchor": point.anchor,
      class: nodes.length > 35 && !node.is_selected ? "dense-label" : "",
    });
    label.textContent = node.symbol;
    group.append(label);
    if (interactive && !node.is_selected) {
      const openGene = () => searchAndShowGene(node.symbol);
      group.addEventListener("click", openGene);
      group.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          openGene();
        }
      });
    }
    svg.append(group);
  }
}

async function searchAndShowGene(gene) {
  input.value = gene;
  document.querySelector("#geneTab").click();
  form.requestSubmit();
}

function renderSuggestions(items) {
  suggestions.replaceChildren();
  if (!items || items.length === 0) {
    suggestions.hidden = true;
    return;
  }
  for (const item of items) {
    const li = document.createElement("li");
    li.setAttribute("role", "option");
    const choice = document.createElement("button");
    choice.type = "button";
    const symbol = document.createElement("span");
    symbol.className = "suggestion-symbol";
    symbol.textContent = item.symbol;
    const id = document.createElement("span");
    id.className = "suggestion-id";
    id.textContent = item.gene_id;
    choice.append(symbol, id);
    choice.addEventListener("click", () => {
      input.value = item.symbol;
      suggestions.hidden = true;
      form.requestSubmit();
    });
    li.append(choice);
    suggestions.append(li);
  }
  suggestions.hidden = false;
}

function renderGene(payload) {
  const gene = payload.gene;
  setText("#resultTitle", `${gene.symbol} co-expression profile`);
  setText("#geneSymbol", gene.symbol);
  setText("#geneId", gene.gene_id);
  setText("#geneUniverse", gene.analysis_universe);

  const moduleLabel = gene.module_id === "M0" ? "Not assigned" : gene.module_id;
  setText("#moduleId", moduleLabel);
  setText("#moduleSize", gene.module_size == null ? "Below the 10-gene module reporting minimum" : `${gene.module_size} genes`);
  const stats = document.querySelector("#moduleStats");
  stats.replaceChildren();
  if (gene.module_summary) {
    for (const [label, value] of [
      ["Internal edges", gene.module_summary.n_internal_edges],
      ["Mean degree", prettyNumber(gene.module_summary.mean_intramodule_degree, 1)],
      ["Density", prettyNumber(gene.module_summary.internal_density, 3)],
    ]) {
      const item = document.createElement("span");
      const strong = document.createElement("strong");
      strong.textContent = String(value);
      item.append(strong, document.createTextNode(` ${label}`));
      stats.append(item);
    }
  } else {
    const note = document.createElement("span");
    note.textContent = "Residual small community";
    stats.append(note);
  }

  setText("#withinDegree", gene.within_module_degree);
  setText("#withinStrength", prettyNumber(gene.within_module_strength, 2));
  setText("#fullDegree", gene.full_threshold_network_degree);
  setText("#moduleKme", prettyNumber(gene.module_kme, 3));
  const connectivityScope = "Within-module metrics use positive r ≥ 0.65; signed-network degree counts both signs at |r| ≥ 0.65.";
  setText("#boundaryNote", gene.boundary_gene
    ? `Boundary gene: its strongest eigengene match is another module. ${connectivityScope}`
    : connectivityScope);
  const badge = document.querySelector("#hubBadge");
  badge.hidden = !gene.is_module_hub;
  badge.textContent = gene.is_module_hub ? `Module hub · rank ${gene.module_hub_rank}` : "";

  neighborRows.replaceChildren();
  for (const neighbor of payload.neighbors) {
    const row = document.createElement("tr");
    const geneCell = document.createElement("td");
    const symbol = document.createElement("span");
    symbol.className = "neighbor-symbol";
    symbol.textContent = neighbor.symbol;
    const id = document.createElement("span");
    id.className = "neighbor-id";
    id.textContent = neighbor.gene_id;
    geneCell.append(symbol, id);
    row.append(geneCell);

    appendCell(row, prettyNumber(neighbor.pearson_r, 3), "correlation");
    const directionCell = document.createElement("td");
    const direction = document.createElement("span");
    direction.className = `direction ${neighbor.direction}`;
    direction.textContent = neighbor.direction;
    directionCell.append(direction);
    row.append(directionCell);
    appendCell(row, neighbor.module_id === "M0" ? "—" : neighbor.module_id);
    const edgeCell = document.createElement("td");
    const edge = document.createElement("span");
    edge.className = `edge-tag ${neighbor.passes_primary_threshold ? "yes" : ""}`.trim();
    edge.textContent = neighbor.passes_primary_threshold ? "Included" : "Below threshold";
    edgeCell.append(edge);
    row.append(edgeCell);
    neighborRows.append(row);
  }
  setText("#neighborsTitle", `Top correlated genes · ${payload.neighbors_returned}`);
  renderGeneEnrichment(gene, payload.module_enrichment);
  const localNetwork = payload.local_network;
  setText("#networkNote", `${localNetwork.displayed_neighbors} of ${localNetwork.all_thresholded_neighbors} genes meet |r| ≥ ${prettyNumber(localNetwork.threshold_abs_r, 2)}${localNetwork.truncated ? " · display capped at 50 neighbors" : ""}. Links among displayed neighbors are included when they pass the same threshold.`);
  renderGraph(document.querySelector("#geneNetwork"), localNetwork, { interactive: true, radial: true });
  results.hidden = false;
}

function renderGeneEnrichment(gene, enrichment) {
  const container = document.querySelector("#geneEnrichment");
  const empty = document.querySelector("#geneEnrichmentEmpty");
  container.replaceChildren();
  const terms = enrichment?.terms || [];
  empty.hidden = terms.length > 0;
  if (!terms.length) {
    empty.textContent = gene.module_id === "M0"
      ? "This gene is in the residual, unreported community; no module enrichment is assigned."
      : "No module-wide terms passed the joint global FDR cutoff.";
    return;
  }
  for (const term of terms) {
    const card = document.createElement("article");
    card.className = "term-card";
    const library = document.createElement("span");
    library.className = "term-library";
    library.textContent = term.library_label;
    const title = document.createElement("h3");
    title.className = "term-title";
    title.textContent = term.term;
    const stats = document.createElement("div");
    stats.className = "term-stats";
    for (const [label, value] of [
      ["Overlap", `${term.overlap} genes`],
      ["Fold", `${prettyNumber(term.fold_enrichment, 2)}×`],
      ["Joint FDR", prettyFdr(term.joint_fdr)],
    ]) {
      const item = document.createElement("span");
      const strong = document.createElement("strong");
      strong.textContent = value;
      item.append(document.createTextNode(`${label} `), strong);
      stats.append(item);
    }
    const overlapNote = document.createElement("p");
    overlapNote.className = `gene-overlap-note${term.gene_in_overlap ? "" : " absent"}`;
    overlapNote.textContent = term.gene_in_overlap
      ? `${gene.symbol} is among the overlapping genes.`
      : `${gene.symbol} is not among this term’s overlapping genes.`;
    card.append(library, title, stats, overlapNote);
    container.append(card);
  }
}

function showModuleNotice(message, kind = "") {
  const panel = document.querySelector("#moduleNotice");
  panel.textContent = message;
  panel.className = `notice ${kind}`.trim();
  panel.hidden = false;
}

function renderModule(payload) {
  currentModulePayload = payload;
  document.querySelector("#moduleNotice").hidden = true;
  document.querySelector("#moduleResults").hidden = false;
  setText("#moduleGeneCount", payload.n_genes.toLocaleString());
  setText("#moduleEdgeCount", payload.internal_positive_edges.toLocaleString());
  setText("#moduleMeanDegree", prettyNumber(payload.mean_positive_neighbors_per_gene, 1));
  setText("#moduleDensity", prettyNumber(payload.internal_density_at_threshold, 3));
  setText("#moduleGraphTitle", `${payload.module_id} · top ${payload.displayed_top_genes} genes`);
  renderGraph(document.querySelector("#moduleNetwork"), payload, { interactive: false });

  const rows = document.querySelector("#moduleGeneRows");
  rows.replaceChildren();
  for (const gene of payload.top_genes) {
    const row = document.createElement("tr");
    const geneCell = document.createElement("td");
    const link = document.createElement("button");
    link.type = "button";
    link.className = "module-gene-button";
    link.textContent = gene.symbol;
    link.addEventListener("click", () => searchAndShowGene(gene.symbol));
    geneCell.append(link);
    row.append(geneCell);
    appendCell(row, gene.within_module_neighbors_at_threshold);
    appendCell(row, prettyNumber(gene.within_module_strength_at_threshold, 2));
    appendCell(row, gene.is_module_hub ? "Hub" : "—", gene.is_module_hub ? "hub-yes" : "");
    rows.append(row);
  }
  renderModuleEnrichment();
}

function renderModuleEnrichment() {
  const rows = document.querySelector("#moduleEnrichmentRows");
  const empty = document.querySelector("#moduleEnrichmentEmpty");
  rows.replaceChildren();
  if (!currentModulePayload) return;
  const filter = document.querySelector("#enrichmentFilter").value;
  const terms = currentModulePayload.enrichment?.terms || [];
  const visible = terms.filter((term) => filter === "ALL" || term.library === filter);
  for (const term of visible) {
    const row = document.createElement("tr");
    appendCell(row, term.library_label, "enrichment-library");
    const termCell = appendCell(row, term.term, "enrichment-term");
    termCell.title = `${term.library_name} · ${term.term}`;
    appendCell(row, `${term.overlap} / ${currentModulePayload.n_genes}`);
    appendCell(row, `${prettyNumber(term.fold_enrichment, 2)}×`);
    appendCell(row, prettyFdr(term.joint_fdr), "enrichment-fdr");
    const overlapCell = appendCell(row, `${term.overlap_genes.join(", ")}${term.overlap_gene_count > term.overlap_genes.length ? ` + ${term.overlap_gene_count - term.overlap_genes.length} more` : ""}`, "overlap-symbols");
    overlapCell.title = `${term.overlap_gene_count} overlapping symbols; showing up to 12.`;
    rows.append(row);
  }
  empty.hidden = visible.length > 0;
}

async function requestModule() {
  if (!moduleSelect.value) return;
  const version = ++moduleRequestVersion;
  document.querySelector("#moduleResults").hidden = true;
  document.querySelector("#moduleNotice").hidden = true;
  try {
    const response = await fetch("/api/module", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        module_id: moduleSelect.value,
        threshold: Number(moduleThreshold.value),
        top_genes: Number(topGeneCount.value),
      }),
    });
    const data = await response.json();
    if (version !== moduleRequestVersion) return;
    if (!response.ok) {
      showModuleNotice(data.message || "Module data could not be loaded.", "error");
      return;
    }
    renderModule(data);
  } catch (_error) {
    if (version === moduleRequestVersion) showModuleNotice("Could not reach the local gene explorer.", "error");
  }
}

async function loadModuleOptions() {
  try {
    const response = await fetch("/api/modules");
    if (!response.ok) throw new Error("Module list unavailable");
    const data = await response.json();
    moduleSelect.replaceChildren();
    for (const module of data.modules) {
      const option = document.createElement("option");
      option.value = module.module_id;
      option.textContent = `${module.module_id} · ${module.n_genes.toLocaleString()} genes`;
      moduleSelect.append(option);
    }
    await requestModule();
  } catch (_error) {
    showModuleNotice("Could not load the locked module list.", "error");
  }
}

function activateView(view) {
  const isGene = view === "gene";
  document.querySelector("#geneView").hidden = !isGene;
  document.querySelector("#moduleView").hidden = isGene;
  document.querySelector("#geneTab").classList.toggle("active", isGene);
  document.querySelector("#moduleTab").classList.toggle("active", !isGene);
  document.querySelector("#geneTab").setAttribute("aria-selected", String(isGene));
  document.querySelector("#moduleTab").setAttribute("aria-selected", String(!isGene));
}

document.querySelector("#geneTab").addEventListener("click", () => activateView("gene"));
document.querySelector("#moduleTab").addEventListener("click", () => activateView("module"));
geneThreshold.addEventListener("input", () => {
  document.querySelector("#geneThresholdValue").value = Number(geneThreshold.value).toFixed(2);
  if (currentGeneQuery) form.requestSubmit();
});
moduleThreshold.addEventListener("input", () => {
  document.querySelector("#moduleThresholdValue").value = Number(moduleThreshold.value).toFixed(2);
  requestModule();
});
moduleSelect.addEventListener("change", requestModule);
topGeneCount.addEventListener("change", requestModule);
document.querySelector("#enrichmentFilter").addEventListener("change", renderModuleEnrichment);

async function requestSuggestions(version) {
  const query = input.value.trim();
  if (query.length < 2 || query.length > 64) {
    if (version === suggestionVersion) renderSuggestions([]);
    return;
  }
  try {
    const response = await fetch(`/api/suggest?q=${encodeURIComponent(query)}`);
    if (version !== suggestionVersion) return;
    if (!response.ok) return renderSuggestions([]);
    const data = await response.json();
    if (version !== suggestionVersion) return;
    renderSuggestions(data.suggestions);
  } catch (_error) {
    if (version === suggestionVersion) renderSuggestions([]);
  }
}

input.addEventListener("input", () => {
  const version = ++suggestionVersion;
  window.clearTimeout(suggestionTimer);
  suggestionTimer = window.setTimeout(() => requestSuggestions(version), 180);
});

input.addEventListener("keydown", (event) => {
  if (event.key === "Escape") suggestions.hidden = true;
});

document.addEventListener("click", (event) => {
  if (!suggestions.contains(event.target) && event.target !== input) suggestions.hidden = true;
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const gene = input.value.trim();
  window.clearTimeout(suggestionTimer);
  suggestionVersion++;
  if (!gene) {
    showNotice("Enter a gene symbol or Ensembl ID.", "error");
    return;
  }
  currentGeneQuery = gene;
  clearNotice();
  suggestions.hidden = true;
  results.hidden = true;
  button.disabled = true;
  button.querySelector("span:first-child").textContent = "Searching…";
  try {
    const response = await fetch("/api/gene", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ gene, network_threshold: Number(geneThreshold.value) }),
    });
    const data = await response.json();
    if (!response.ok) {
      if (data.suggestions?.length) {
        renderSuggestions(data.suggestions);
        showNotice(`${data.message} Choose a suggestion or check the spelling.`, "error");
      } else {
        showNotice(data.message || "Gene lookup failed. Check the identifier and try again.", "error");
      }
      return;
    }
    renderGene(data);
    showNotice(`${data.method} · ${data.neighbors_returned} strongest neighbors shown.`, "success");
  } catch (_error) {
    showNotice("Could not reach the local gene explorer. Confirm that the app is running.", "error");
  } finally {
    button.disabled = false;
    button.querySelector("span:first-child").textContent = "Search gene";
  }
});

fetch("/api/health")
  .then((response) => response.json())
  .then((data) => {
    const status = document.querySelector("#datasetStatus");
    const dot = document.querySelector(".status-dot");
    if (data.status === "ok") {
      status.textContent = `${data.genes.toLocaleString()} genes · ${data.samples} samples`;
      dot.classList.add("ready");
    } else {
      status.textContent = "Analysis data unavailable";
    }
  })
  .catch(() => {
    document.querySelector("#datasetStatus").textContent = "App connection unavailable";
  });

loadModuleOptions();
