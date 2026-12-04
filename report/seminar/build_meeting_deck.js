// Builds the meeting summary of the seminar report in two styles with the same content:
//   STYLE=classic   (default) -> templates/MIS_seminar_literature_review.pptx           (intro-deck look: black, orange, Zilla Slab)
//   STYLE=editorial           -> templates/MIS_seminar_literature_review_editorial.pptx (main website look: sand, vermillion, Bebas Neue)
// Run from the repository root:  node report/seminar/build_meeting_deck.js   (then python report/seminar/finalize_deck.py)
// Needs pptxgenjs (set NODE_PATH to a folder that has it installed if it is not global).
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..", "..");
const STYLE = (process.env.STYLE || "classic").toLowerCase();
const STYLES = {
  // Palette of the team's intro deck (templates/MIS_intro_presentation.pptx)
  classic: { file: "MIS_seminar_literature_review.pptx", logo: "mis-logo-dark.png",
    BG: "000000", CARD: "11112F", LINE: "11112F", ORANGE: "F26B1D", LAV: "A9AAC4", WHITE: "FFFFFF", RED: "FE5757", ON_ACCENT: "FFFFFF",
    BORDER: "33334F", HEAD: "Zilla Slab", BODY: "Arial", TITLE_SIZE: 32, ROUND: true },
  // Palette and fonts of the editorial website (docs/index.html, "shio" colors)
  editorial: { file: "MIS_seminar_literature_review_editorial.pptx", logo: "mis-logo-light.png",
    BG: "E8DFD0", CARD: "F3EEE4", LINE: "B9B2A6", ORANGE: "D75C43", LAV: "4F5A66", WHITE: "292D30", RED: "182C46", ON_ACCENT: "F3EEE4",
    BORDER: "C9C0B2", HEAD: "Bebas Neue", BODY: "Plus Jakarta Sans", TITLE_SIZE: 40, ROUND: false },
};
const T = STYLES[STYLE];
if (!T) throw new Error(`Unknown STYLE "${STYLE}", use classic or editorial`);
const OUT = path.join(ROOT, "templates", T.file);
const LOGO = path.join(ROOT, "docs", "assets", "branding", T.logo);
const { BG, CARD, ORANGE, LAV, WHITE, RED, ON_ACCENT, HEAD, BODY } = T;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in, same as the intro deck
pres.author = "Allen & Luca (Group 4)";
pres.title = "Seminar: Literature Review & Report Draft" + (STYLE === "editorial" ? " (Editorial)" : "");
pres.subject = "MIS seminar progress";
pres.theme = { headFontFace: HEAD, bodyFontFace: BODY };

// ---------- layouts ----------
pres.defineSlideMaster({
  title: "MIS_TITLE",
  background: { color: BG },
  objects: [{ image: { path: LOGO, x: 0.6, y: 6.55, w: 1.24, h: 0.6 } }],
});
pres.defineSlideMaster({
  title: "MIS_CONTENT",
  background: { color: BG },
  margin: [0.5, 0.6, 0.8, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.4, w: 11.0, h: 0.85,
        fontFace: HEAD, fontSize: T.TITLE_SIZE, bold: T.ROUND, color: WHITE, align: "left", valign: "middle", margin: 0 }, text: "" } },
    { image: { path: LOGO, x: 11.74, y: 6.82, w: 1.03, h: 0.5 } },
  ],
  slideNumber: { x: 0.6, y: 6.95, w: 0.6, h: 0.3, fontFace: BODY, fontSize: 10, color: LAV },
});

const tb = (o) => Object.assign({ isTextBox: true, fontFace: BODY, color: WHITE, margin: 0, valign: "top" }, o);
// Classic: rounded navy cards. Editorial: square ivory cards with a thin rule, like the website's editorial-card.
const card = (s, name, x, y, w, h, fill = CARD) =>
  s.addShape(T.ROUND ? pres.shapes.ROUNDED_RECTANGLE : pres.shapes.RECTANGLE, Object.assign(
    { objectName: name, x, y, w, h, fill: { color: fill }, line: { color: fill === CARD ? T.LINE : fill, width: T.ROUND ? 0 : 0.75 } },
    T.ROUND ? { rectRadius: 0.12 } : {}));
const badge = (s, name, txt, x, y, d = 0.62, fill = ORANGE, size = 16) => {
  s.addShape(pres.shapes.OVAL, { objectName: name + " circle", x, y, w: d, h: d, fill: { color: fill }, line: { color: fill } });
  s.addText(txt, tb({ objectName: name, x, y, w: d, h: d, fontFace: HEAD, fontSize: size, bold: true, align: "center", valign: "middle", color: ON_ACCENT }));
};
const content = (title, section) => {
  const s = pres.addSlide({ masterName: "MIS_CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  return s;
};

// ---------- 1. Title ----------
pres.addSection({ title: "Intro" });
{
  const s = pres.addSlide({ masterName: "MIS_TITLE", sectionTitle: "Intro" });
  s.addText("SEMINAR PROGRESS  ·  CYCLE 03", tb({ objectName: "Kicker", x: 0.6, y: 1.5, w: 10, h: 0.4, fontSize: 14, bold: true, color: ORANGE, charSpacing: 3 }));
  s.addText("Literature Review & Report Draft", tb({ objectName: "Title", x: 0.6, y: 2.0, w: 12, h: 1.1, fontFace: HEAD, fontSize: 44, bold: true }));
  s.addText("Remove the Oven, Break the Robot? Testing object explanations of robot policies with sparse autoencoders",
    tb({ objectName: "Subtitle", x: 0.6, y: 3.2, w: 11, h: 0.9, fontSize: 20, color: LAV }));
  s.addText("Allen & Luca  ·  Group 4  ·  Supervisor: Paul Mattes  ·  Intuitive Robots Lab, KIT  ·  WS 2026/27",
    tb({ objectName: "Byline", x: 0.6, y: 4.5, w: 12, h: 0.4, fontSize: 14, color: WHITE }));
  s.addNotes("Since the last meeting we finished the paper reading and wrote a full first draft of the seminar report. This deck summarizes what we read, what the papers agree on, and what that means for the Praktikum.");
}

// ---------- 2. What we did ----------
{
  const s = content("Since last meeting", "Intro");
  const stats = [
    ["11", "core papers read", "P1-P11, plus SIR and ILSE"],
    ["4", "paper families", "SAE design, causality, vision SAEs, robot-policy SAEs"],
    ["7", "page report draft", "8 sections, comparison table, references"],
    ["7", "step blueprint", "for the Praktikum, each step tied to a paper"],
  ];
  stats.forEach(([n, l, d], i) => {
    const x = 0.6 + i * 3.08;
    card(s, `Stat card ${i + 1}`, x, 1.7, 2.85, 3.3);
    s.addText(n, tb({ objectName: `Stat ${i + 1} number`, x: x + 0.3, y: 1.95, w: 2.3, h: 1.2, fontFace: HEAD, fontSize: 66, bold: true, color: ORANGE }));
    s.addText(l, tb({ objectName: `Stat ${i + 1} label`, x: x + 0.3, y: 3.15, w: 2.4, h: 0.75, fontSize: 18, bold: true, valign: "bottom" }));
    s.addText(d, tb({ objectName: `Stat ${i + 1} detail`, x: x + 0.3, y: 3.95, w: 2.4, h: 1.0, fontSize: 14, color: LAV }));
  });
  s.addText([
    { text: "Report: ", options: { bold: true, color: ORANGE } },
    { text: "linked on the website (Seminar page, both versions) as docs/seminar_report.pdf. Draft status: not yet in the IRL LaTeX template.", options: { color: WHITE } },
  ], tb({ objectName: "Report note", x: 0.6, y: 5.4, w: 12, h: 0.8, fontSize: 15 }));
  s.addNotes("Numbers on this slide: 11 core papers, organized into four families; the report draft is 7 A4 pages with 8 sections; the blueprint has 7 steps. The PDF is on the website; it still has to be moved into the lab's LaTeX template.");
}

// ---------- 3. The question ----------
pres.addSection({ title: "Literature" });
{
  const s = content("Two routes to an object explanation", "Literature");
  card(s, "Explicit route card", 0.6, 1.6, 5.9, 4.6);
  card(s, "Implicit route card", 6.83, 1.6, 5.9, 4.6);
  s.addText("Explicit: SIR", tb({ objectName: "Explicit title", x: 0.95, y: 1.85, w: 5.2, h: 0.55, fontFace: HEAD, fontSize: 26, bold: true, color: ORANGE }));
  s.addText([
    { text: "Scene graph, selector keeps a top-k set of objects", options: { bullet: true, breakLine: true } },
    { text: "Readable kept set; exposed dataset biases", options: { bullet: true, breakLine: true } },
    { text: "ILSE: excluded objects still leak into the action; closing the leaks costs up to 24 % relative success (CALVIN)", options: { bullet: true, breakLine: true } },
    { text: "No design point meets D, R and C at once", options: { bullet: true } },
  ], tb({ objectName: "Explicit bullets", x: 0.95, y: 2.55, w: 5.2, h: 3.5, fontSize: 16, paraSpaceAfter: 8 }));
  s.addText("Implicit: SAE readout", tb({ objectName: "Implicit title", x: 7.18, y: 1.85, w: 5.3, h: 0.55, fontFace: HEAD, fontSize: 26, bold: true, color: ORANGE }));
  s.addText([
    { text: "Policy untouched: no success cost, no labels", options: { bullet: true, breakLine: true } },
    { text: "SAE splits ResNet-18 layer4 (4×4×512) into sparse features", options: { bullet: true, breakLine: true } },
    { text: "Ground features to objects, read a latent kept set", options: { bullet: true, breakLine: true } },
    { text: "Open: is the readout what the policy actually uses?", options: { bullet: true } },
  ], tb({ objectName: "Implicit bullets", x: 7.18, y: 2.55, w: 5.3, h: 3.5, fontSize: 16, paraSpaceAfter: 8 }));
  s.addNotes("SIR selects explicitly and is readable, but ILSE shows every explicit design trades one condition against another. The implicit route leaves the policy untouched and passes Discovery by construction. The literature is about how to earn back the guarantee that the readout is what the policy uses.");
}

// ---------- 4. Four families ----------
{
  const s = content("What we read: four families", "Literature");
  const fam = [
    ["SAE design", "P3 TopK · P5 BatchTopK · P6 JumpReLU", "How to train the dictionary; variable sparsity per cell; no slot competition"],
    ["SAE causality", "P4 Sparse Feature Circuits", "Error term in the graph, attribution patching, feature vs. random ablation"],
    ["Vision SAEs", "P7 Concept-SAE · P8 ConvNeXt · P9 Cones · P10 MSAE · P11 USAE", "Spatial grounding, pixel/part/object granularity, cross-view alignment"],
    ["Robot-policy SAEs", "P1 Event-grounded · P2 Not all features", "Closed-loop splicing and ablation in VLAs; what breaks"],
  ];
  fam.forEach(([t, p, d], i) => {
    const x = 0.6 + (i % 2) * 6.23, y = 1.6 + Math.floor(i / 2) * 2.45;
    card(s, `Family card ${i + 1}`, x, y, 5.9, 2.2);
    badge(s, `Family badge ${i + 1}`, String(i + 1), x + 0.3, y + 0.3);
    s.addText(t, tb({ objectName: `Family ${i + 1} title`, x: x + 1.15, y: y + 0.3, w: 4.5, h: 0.6, fontFace: HEAD, fontSize: 22, bold: true, valign: "middle" }));
    s.addText(p, tb({ objectName: `Family ${i + 1} papers`, x: x + 1.15, y: y + 0.92, w: 4.5, h: 0.6, fontSize: 14, color: ORANGE, bold: true }));
    s.addText(d, tb({ objectName: `Family ${i + 1} use`, x: x + 1.15, y: y + 1.6, w: 4.5, h: 0.55, fontSize: 14, color: LAV }));
  });
  s.addNotes("The gap: robot-policy SAE papers study transformer VLAs, vision SAE papers study classification or pooled embeddings, LLM SAE papers assume text tokens. Nobody has used spatial SAEs on a ResNet-18 inside a visuomotor policy.");
}

// ---------- 5. Comparison table ----------
{
  const s = content("Nobody combines all three ingredients", "Literature");
  const hdr = (t) => ({ text: t, options: { bold: true, color: ORANGE, fill: { color: CARD } } });
  const yes = { text: "yes", options: { color: ORANGE, bold: true } }, no = { text: "–", options: { color: LAV } };
  const rows = [
    [hdr("Paper"), hdr("Model"), hdr("Spatial CNN tap"), hdr("Object grounding"), hdr("Closed-loop test")],
    ["P1 Event-grounded", "OpenVLA, π0.5", no, no, yes],
    ["P2 Not all features", "6 VLAs", no, no, yes],
    ["P7 Concept-SAE", "ResNet-18", yes, "predicted masks", no],
    ["P8 ConvNeXt aircraft", "ConvNeXt-T", yes, "top cell", no],
    ["P9-P11 Cones, MSAE, USAE", "ResNet, ViT, CLIP", no, "concept labels", no],
    ["P3-P6 SAE design, circuits", "LLMs", no, no, no],
    [{ text: "Ours", options: { bold: true, color: ORANGE } }, "ResNet-18 + MDT", yes, { text: "simulator masks", options: { color: ORANGE, bold: true } }, yes],
  ];
  s.addTable(rows, {
    x: 0.6, y: 1.6, w: 12.1, colW: [3.2, 2.5, 2.0, 2.4, 2.0],
    fontFace: BODY, fontSize: 15, color: WHITE, border: { type: "solid", pt: 0.75, color: T.BORDER },
    fill: { color: BG }, rowH: 0.52, valign: "middle", margin: [0, 0.12, 0, 0.12],
  });
  s.addText("Full table with tap, SAE variant and causal test per paper: report, Table 1.",
    tb({ objectName: "Table source", x: 0.6, y: 6.1, w: 10, h: 0.35, fontSize: 12, color: LAV }));
  s.addNotes("Condensed from Table 1 of the report. Spatial CNN tap, exact object grounding and closed-loop causal tests have not been combined before. That is the contribution of our Praktikum.");
}

// ---------- 6-9. Findings ----------
pres.addSection({ title: "Findings" });
{
  const s = content("Finding 1: low MSE is not a working policy", "Findings");
  const st = [["≈ 0 %", "OpenVLA success after splicing the SAE in, at several layers, despite good MSE", "P1"],
              ["89.9 → 3.3 %", "π0.5 success with a mean-pooled SAE instead of a spatial one", "P2"]];
  st.forEach(([n, d, p], i) => {
    const x = 0.6 + i * 6.23;
    card(s, `Fidelity card ${i + 1}`, x, 1.6, 5.9, 2.9);
    s.addText(n, tb({ objectName: `Fidelity stat ${i + 1}`, x: x + 0.35, y: 1.85, w: 5.2, h: 1.2, fontFace: HEAD, fontSize: 46, bold: true, color: i ? RED : ORANGE }));
    s.addText(d, tb({ objectName: `Fidelity text ${i + 1}`, x: x + 0.35, y: 3.1, w: 4.6, h: 1.0, fontSize: 16 }));
    s.addText(p, tb({ objectName: `Fidelity source ${i + 1}`, x: x + 5.0, y: 3.1, w: 0.6, h: 0.4, fontSize: 14, bold: true, color: LAV, align: "right" }));
  });
  s.addText([
    { text: "For us: ", options: { bold: true, color: ORANGE } },
    { text: "measure closed-loop success with the SAE spliced in before any interpretation, and tap before GAP. If spliced success collapses, nothing downstream is interpretable.", options: { color: WHITE } },
  ], tb({ objectName: "Fidelity takeaway", x: 0.6, y: 4.9, w: 12.1, h: 1.0, fontSize: 18 }));
  s.addNotes("Strongest single result of the survey. A closed-loop policy compounds small action errors, so offline reconstruction metrics are not enough.");
}
{
  const s = content("Finding 2: one feature is the wrong unit", "Findings");
  card(s, "Blur chart card", 0.6, 1.6, 6.6, 4.5);
  s.addChart(pres.charts.BAR, [{ name: "Prediction flips", labels: ["Suppress one feature", "Blur random region", "Blur feature region"], values: [0, 4.5, 22.0] }], {
    objectName: "P8 intervention chart", x: 0.8, y: 1.75, w: 6.2, h: 4.2, barDir: "bar",
    chartColors: [ORANGE], showValue: true, dataLabelPosition: "outEnd", dataLabelColor: WHITE, dataLabelFontSize: 14, dataLabelFormatCode: '0.0"%"',
    showTitle: true, title: "P8 (ConvNeXt, 7×7 pre-GAP): predictions flipped", titleColor: WHITE, titleFontSize: 15, titleFontFace: "+mn-lt",
    catAxisLabelColor: WHITE, catAxisLabelFontSize: 13, catAxisLabelFontFace: "+mn-lt", valAxisHidden: true,
    valGridLine: { style: "none" }, catGridLine: { style: "none" }, showLegend: false, valAxisMaxVal: 28, dataLabelFontFace: "+mn-lt",
  });
  s.addText("28-92 %", tb({ objectName: "P2 stat", x: 7.6, y: 1.7, w: 5.1, h: 1.0, fontFace: HEAD, fontSize: 54, bold: true, color: ORANGE }));
  s.addText("of concept/task pairs in VLAs where ablating one feature had no effect (P2)", tb({ objectName: "P2 stat text", x: 7.6, y: 2.75, w: 5.1, h: 0.9, fontSize: 16 }));
  s.addText([
    { text: "For us: ", options: { bold: true, color: ORANGE } },
    { text: "ablate all latents grounded to an object, across every cell its mask covers, and compare with matched random live-latent sets and random image regions.", options: { color: WHITE } },
  ], tb({ objectName: "Unit takeaway", x: 7.6, y: 3.9, w: 5.1, h: 2.1, fontSize: 16 }));
  s.addNotes("Two independent results, CNN classifier (P8) and VLAs (P2), say the same thing: removing one feature rarely changes the output. Redundancy in overcomplete dictionaries, and objects span several cells.");
}
{
  const s = content("Finding 3: depth and ε undercut Removal", "Findings");
  const cols = [
    ["Spatial fusion at depth", "P7 drops the deepest ResNet-18 layers: features lose localization. Our layer4 cell sees far more than its 32×32 px patch.",
     "Ground with exact simulator masks (not boxes), per camera. Fall back to layer3 (8×8) if latents leave the mask."],
    ["Error term: fix and loophole", "Keeping ε makes splicing exact (P4, P2). But ε is computed from the full activation, so excluded objects can still reach the action through it.",
     "Run Removal twice: ε kept (effect of the edit) and ε masked for excluded cells (strict reading)."],
  ];
  cols.forEach(([t, p, u], i) => {
    const x = 0.6 + i * 6.23;
    card(s, `Pitfall card ${i + 1}`, x, 1.6, 5.9, 4.6);
    s.addText(t, tb({ objectName: `Pitfall ${i + 1} title`, x: x + 0.35, y: 1.85, w: 5.2, h: 0.6, fontFace: HEAD, fontSize: 24, bold: true, color: ORANGE }));
    s.addText(p, tb({ objectName: `Pitfall ${i + 1} problem`, x: x + 0.35, y: 2.6, w: 5.2, h: 1.6, fontSize: 16 }));
    s.addText("What we do", tb({ objectName: `Pitfall ${i + 1} label`, x: x + 0.35, y: 4.3, w: 5.2, h: 0.35, fontSize: 14, bold: true, color: LAV }));
    s.addText(u, tb({ objectName: `Pitfall ${i + 1} action`, x: x + 0.35, y: 4.7, w: 5.2, h: 1.3, fontSize: 16 }));
  });
  s.addNotes("Clean masks remove label noise but do not undo spatial fusion. The error-term problem is ILSE's presence/value leak in a new form.");
}
{
  const s = content("Finding 4: layer4 is inventory, not use", "Findings");
  const flow = [["Camera", "128×128"], ["ResNet-18", "language-blind"], ["layer4 + SAE", "latent kept set = visual inventory"], ["MDT head", "+ instruction (CLIP)"], ["Action", "use of objects"]];
  flow.forEach(([t, d], i) => {
    const x = 0.6 + i * 2.5, hi = i === 2;
    card(s, `Flow step ${i + 1}`, x, 1.9, 2.15, 1.7, hi ? ORANGE : CARD);
    s.addText(t, tb({ objectName: `Flow ${i + 1} title`, x: x + 0.15, y: 2.05, w: 1.85, h: 0.55, fontFace: HEAD, fontSize: 19, bold: true, align: "center", color: hi ? ON_ACCENT : WHITE }));
    s.addText(d, tb({ objectName: `Flow ${i + 1} detail`, x: x + 0.15, y: 2.65, w: 1.85, h: 0.85, fontSize: 13, color: hi ? ON_ACCENT : LAV, align: "center" }));
    if (i < flow.length - 1) s.addText("→", tb({ objectName: `Flow arrow ${i + 1}`, x: x + 2.15, y: 2.45, w: 0.35, h: 0.6, fontSize: 22, color: LAV, align: "center" }));
  });
  s.addText([
    { text: "Use has to be shown downstream: ", options: { bold: true, color: ORANGE, breakLine: true } },
    { text: "attribution through the action head (P4) and closed-loop ablation.", options: { bullet: true, breakLine: true } },
    { text: "SIR's selector is language-conditioned, ours is not: agreement of the two kept sets means the same objects, not the same mechanism.", options: { bullet: true } },
  ], tb({ objectName: "Inventory takeaway", x: 0.6, y: 4.1, w: 12.1, h: 2.0, fontSize: 17, paraSpaceAfter: 6 }));
  s.addNotes("In SIR's image baseline the instruction enters only in the action head. So anything we read at layer4 is task-independent: an inventory of what the encoder represents.");
}

// ---------- 10. D-R-C ----------
pres.addSection({ title: "Plan" });
{
  const s = content("D · R · C for a latent kept set", "Plan");
  const drc = [
    ["D", "Discovery", "Passes by construction: no labels. We still test alignment with task objects against a permutation baseline."],
    ["R", "Removal", "Zero the latents of excluded objects in all their cells, write back as residual delta; action must match a constructed input."],
    ["C", "Consequence", "Ablating the latent kept set must hurt success more than matched random latent sets and random regions."],
  ];
  drc.forEach(([l, t, d], i) => {
    const x = 0.6 + i * 4.15;
    card(s, `${t} card`, x, 1.6, 3.85, 4.5);
    badge(s, `${t} badge`, l, x + 0.35, 1.9, 0.9, ORANGE, 30);
    s.addText(t, tb({ objectName: `${t} title`, x: x + 0.35, y: 3.0, w: 3.2, h: 0.55, fontFace: HEAD, fontSize: 24, bold: true }));
    s.addText(d, tb({ objectName: `${t} test`, x: x + 0.35, y: 3.65, w: 3.2, h: 2.3, fontSize: 16, color: LAV }));
  });
  s.addNotes("Same three ILSE conditions as for SIR, translated to an SAE readout. Discovery is free; Removal and Consequence are where the findings from the literature bite.");
}

// ---------- 11. Blueprint ----------
{
  const s = content("Praktikum blueprint", "Plan");
  const steps = [
    ["Record", "layer3 + layer4 maps, both cameras, object masks"],
    ["Train SAE", "TopK + AuxK, then BatchTopK / JumpReLU (P3, P5, P6)"],
    ["Splice check", "closed-loop success with SAE in (P1)"],
    ["Ground", "in-mask share vs. chance, per camera (P7, P9, P10)"],
    ["Kept set", "active grounded objects; attribution rank (P4)"],
    ["D · R · C", "set ablations vs. random controls (P2, P8)"],
    ["Compare", "latent vs. SIR kept set per task (P11 opt.)"],
  ];
  steps.forEach(([t, d], i) => {
    const col = i < 4 ? 0 : 1, row = i < 4 ? i : i - 4;
    const x = 0.6 + col * 6.23, y = 1.55 + row * 1.2;
    badge(s, `Step ${i + 1} badge`, String(i + 1).padStart(2, "0"), x, y + 0.1, 0.7, i === 2 ? RED : ORANGE, 16);
    s.addText(t, tb({ objectName: `Step ${i + 1} title`, x: x + 0.95, y: y + 0.02, w: 4.9, h: 0.45, fontFace: HEAD, fontSize: 20, bold: true }));
    s.addText(d, tb({ objectName: `Step ${i + 1} detail`, x: x + 0.95, y: y + 0.48, w: 4.9, h: 0.5, fontSize: 14, color: LAV }));
  });
  s.addText("Step 3 is a gate: below the agreed threshold we move to layer3 before interpreting anything.",
    tb({ objectName: "Gate note", x: 6.83, y: 5.15, w: 5.9, h: 0.9, fontSize: 15, color: RED, bold: true }));
  s.addNotes("Each step names the paper that motivates it. Step 3 is the new gate that came out of P1.");
}

// ---------- 12. Questions for Paul ----------
{
  const s = content("Where we need your input", "Plan");
  const qs = [
    ["Checkpoint", "Can we use the trained image-only policy (12.93 % baseline), and which tasks should we focus on?"],
    ["Fidelity gate", "What spliced success, relative to the unmodified policy, would you accept before interpreting features?"],
    ["Layer", "Start at layer4 (4×4) as planned, or go to layer3 (8×8) right away given P7's spatial-fusion result?"],
    ["Report", "Is a literature-only report fine, and is the 8-section structure and author split what you expect?"],
  ];
  qs.forEach(([t, q], i) => {
    const x = 0.6 + (i % 2) * 6.23, y = 1.6 + Math.floor(i / 2) * 2.35;
    card(s, `Question card ${i + 1}`, x, y, 5.9, 2.1);
    badge(s, `Question badge ${i + 1}`, "?", x + 0.3, y + 0.3, 0.62, ORANGE, 20);
    s.addText(t, tb({ objectName: `Question ${i + 1} topic`, x: x + 1.15, y: y + 0.3, w: 4.5, h: 0.6, fontFace: HEAD, fontSize: 22, bold: true, valign: "middle" }));
    s.addText(q, tb({ objectName: `Question ${i + 1} text`, x: x + 1.15, y: y + 0.95, w: 4.5, h: 1.05, fontSize: 15, color: LAV }));
  });
  s.addNotes("Concrete decisions we need before the Praktikum starts in earnest.");
}

// ---------- 13. Next steps ----------
{
  const s = pres.addSlide({ masterName: "MIS_TITLE", sectionTitle: "Plan" });
  s.addText("NEXT TWO WEEKS", tb({ objectName: "Kicker", x: 0.6, y: 1.1, w: 10, h: 0.4, fontSize: 14, bold: true, color: ORANGE, charSpacing: 3 }));
  s.addText("Next steps", tb({ objectName: "Title", x: 0.6, y: 1.6, w: 12, h: 0.9, fontFace: HEAD, fontSize: 40, bold: true }));
  s.addText([
    { text: "Move the report into the IRL LaTeX template and split sections by author", options: { bullet: true, breakLine: true } },
    { text: "Lock the taxonomy and outline with you before the winter break", options: { bullet: true, breakLine: true } },
    { text: "Record layer3 / layer4 activations and masks from the image policy", options: { bullet: true, breakLine: true } },
    { text: "First TopK SAE per camera, then the splice check", options: { bullet: true } },
  ], tb({ objectName: "Next steps list", x: 0.6, y: 2.8, w: 11.5, h: 3.0, fontSize: 20, paraSpaceAfter: 12 }));
  s.addNotes("Dec 12-23 in the seminar schedule: taxonomy and outline sign-off. In parallel the first Praktikum steps: recording and a first SAE.");
}

pres.writeFile({ fileName: OUT }).then((f) => console.log("wrote", f));
