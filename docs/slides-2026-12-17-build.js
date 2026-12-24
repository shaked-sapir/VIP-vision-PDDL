const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.env.SKILL + "/scripts/apply_theme.js");

const OUT = process.argv[2];
const THEME = {
  name: "VIP noise",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1F2A30", lt1: "FFFFFF", dk2: "36454F", lt2: "EEF3F4",
    accent1: "0F7C8A", accent2: "C8443F", accent3: "E0A32E", accent4: "3E6FA8",
    accent5: "6E9A74", accent6: "7D5C96", hlink: "0F7C8A", folHlink: "7D5C96",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "PI-SAM under VLM noise, and the large corpora";
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85,
      fontSize: 30, bold: true, color: C.text1, valign: "middle", margin: 0 }, text: "" } },
    { text: { text: "Qwen3.8-27B, thinking on · GT init+final · 5 folds", options: {
      x: 0.6, y: 7.05, w: 8, h: 0.3, fontSize: 10, color: C.text2, margin: 0 } } },
  ],
  slideNumber: { x: 12.3, y: 7.05, w: 0.5, h: 0.3, fontSize: 10, color: C.text2 },
});

const BODY = 14;

function header(cells) {
  return cells.map((t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.accent1 }, align: "center", valign: "middle" } }));
}
function row(cells, i, opts = {}) {
  return cells.map((t, j) => {
    const o = { color: C.text1, valign: "middle", align: j === 0 ? "left" : "center" };
    if (i % 2 === 1) o.fill = { color: C.background2 };
    if (typeof t === "object") return { text: t.text, options: { ...o, ...t.options } };
    return { text: String(t), options: { ...o, ...(opts[j] || {}) } };
  });
}
function table(slide, rows, x, y, w, colW, fontSize, name, rowH) {
  slide.addTable(rows, { x, y, w, colW, fontSize, fontFace: "Calibri", border: { type: "solid", pt: 0.5, color: "D5DEE1" },
    rowH: rowH || 0.32, margin: 0.04, objectName: name });
}
function bullets(slide, items, x, y, w, h, name, size = BODY) {
  slide.addText(items.map((t, i) => {
    const runs = Array.isArray(t) ? t : [{ text: t }];
    return runs.map((r, k) => ({ text: r.text, options: { bullet: k === 0, bold: r.bold, color: r.color || C.text1,
      breakLine: k === runs.length - 1 && i < items.length - 1, paraSpaceAfter: 8 } }));
  }).flat(), { x, y, w, h, fontSize: size, valign: "top", isTextBox: true, objectName: name, margin: 0 });
}
function card(slide, x, y, w, h, title, lines, color, name) {
  slide.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.08, fill: { color: C.background2 },
    line: { color: color, width: 1.5 }, objectName: name + " card" });
  slide.addText(title, { x: x + 0.25, y: y + 0.15, w: w - 0.5, h: 0.45, fontSize: 16, bold: true, color, margin: 0,
    isTextBox: true, objectName: name + " title" });
  slide.addText(lines.map((l, i) => ({ text: l, options: { breakLine: i < lines.length - 1 } })),
    { x: x + 0.25, y: y + 0.65, w: w - 0.5, h: h - 0.8, fontSize: 14, color: C.text1, valign: "top", margin: 0,
      isTextBox: true, objectName: name + " body" });
}
function stat(slide, x, y, w, big, small, color, name) {
  slide.addText(big, { x, y, w, h: 0.75, fontSize: 30, bold: true, color, margin: 0, isTextBox: true, objectName: name + " number" });
  slide.addText(small, { x, y: y + 0.75, w, h: 0.6, fontSize: 13, color: C.text2, margin: 0, valign: "top", isTextBox: true, objectName: name + " label" });
}

// ---------------------------------------------------------------- section 1
pres.addSection({ title: "PI-SAM under VLM noise" });

// A. effect rule
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "PI-SAM under VLM noise" });
  s.addText("PI-SAM: one transition is enough to make a fluent an effect", { placeholder: "title" });
  s.addText("Same action, two transitions; fluent f appears in the next state of one and not of the other",
    { x: 0.6, y: 1.25, w: 12.1, h: 0.4, fontSize: 15, italic: true, color: C.text2, margin: 0, isTextBox: true, objectName: "question" });
  card(s, 0.6, 2.0, 3.9, 1.6, "Transition 1:  s ⊨ ¬f,  s′ ⊨ f",
    ["Both unmasked and f changed", "→ f is added as an effect"], C.accent1, "transition 1");
  card(s, 0.6, 4.0, 3.9, 1.6, "Transition 2:  s′ ⊨ ¬f",
    ["f is recorded as \"cannot be an effect\"", "→ never read when the model is built"], C.accent2, "transition 2");
  s.addShape(pres.ShapeType.rightArrow, { x: 4.75, y: 3.53, w: 0.7, h: 0.55, fill: { color: C.text2 }, line: { color: C.text2 }, objectName: "arrow" });
  s.addShape(pres.ShapeType.roundRect, { x: 5.7, y: 3.03, w: 2.4, h: 1.55, rectRadius: 0.08, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: "verdict card" });
  s.addText([{ text: "f is an effect", options: { bold: true, fontSize: 20, breakLine: true } }, { text: "whatever the other transitions show", options: { fontSize: 13 } }],
    { x: 5.85, y: 3.13, w: 2.1, h: 1.35, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: "verdict" });
  bullets(s, [
    [{ text: "Effects = union over transitions. ", bold: true }, { text: "Nothing ever removes an effect." }],
    [{ text: "Preconditions = intersection. ", bold: true }, { text: "One pre-state that shows a true precondition as false and unmasked removes it for good." }],
    [{ text: "\"Cannot be an effect\" ", bold: true }, { text: "is collected (every unmasked literal of s′ rules out its negation) but PI-SAM's final model never uses it." }],
    [{ text: "NPI-SAM ", bold: true, color: C.accent1 }, { text: "treats exactly this disagreement as a conflict, and its MILP repairs the observations until none is left." }],
  ], 8.5, 2.0, 4.2, 4.6, "rules");
  s.addNotes("Code: src/pi_sam/pi_sam_learning.py handle_effects (line 45) and sam_learning/core/matching_utils.py extract_discrete_effects_partial_observability (line 59). An effect needs its atom unmasked in both states.");
}

// B. degradation
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "PI-SAM under VLM noise" });
  s.addText("More trajectories make PI-SAM worse, by design", { placeholder: "title" });
  const sizes = ["10", "50", "100", "500", "2,000"];
  const data = [
    { name: "blocksworld", labels: sizes, values: [0.28, 0.28, 0.28, 0.28, 0.28] },
    { name: "depot", labels: sizes, values: [0.56, 0.44, 0.40, 0.39, 0.39] },
    { name: "gripper", labels: sizes, values: [0.68, 0.25, 0.26, 0.10, 0.10] },
    { name: "hanoi", labels: sizes, values: [0.08, 0.02, 0.02, 0.02, 0.02] },
    { name: "npuzzle", labels: sizes, values: [1.00, 0.82, 0.82, 0.34, 0.01] },
  ];
  s.addChart(pres.ChartType.line, data, {
    x: 0.6, y: 1.3, w: 6.6, h: 5.5, objectName: "PI-SAM solved by training size",
    showTitle: true, title: "PI-SAM: share of test problems solved", titleFontSize: 14, titleColor: HEX.dk1, titleFontFace: "+mn-lt",
    chartColors: [HEX.accent4, HEX.accent3, HEX.accent2, HEX.accent6, HEX.accent1], lineSize: 2.5, lineDataSymbolSize: 7,
    catAxisTitle: "training trajectories", showCatAxisTitle: true, catAxisTitleFontSize: 12, catAxisTitleColor: HEX.dk2,
    valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.25, valAxisLabelFormatCode: "0.00",
    catAxisLabelColor: HEX.dk2, valAxisLabelColor: HEX.dk2, catAxisLabelFontSize: 12, valAxisLabelFontSize: 12,
    catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", catAxisTitleFontFace: "+mn-lt",
    valGridLine: { color: "D5DEE1", size: 0.5 }, catGridLine: { style: "none" },
    showLegend: true, legendPos: "b", legendFontSize: 12, legendFontFace: "+mn-lt", legendColor: HEX.dk2,
  });
  bullets(s, [
    [{ text: "Monotone, one-strike rules: ", bold: true }, { text: "each extra transition can only add an effect or drop a precondition, never undo one." }],
    [{ text: "So with noise, wrong literals pile up with data, then level off ", bold: true }, { text: "(once every harmful error has occurred)." }],
  ], 7.6, 1.3, 5.1, 1.9, "mechanism");
  const rows = [header(["Wrong literals in model", "size 10", "size 2,000"]),
    ...[["hanoi", "12.6 / 4.2", "20 / 7"], ["npuzzle", "0 / 0", "2 / 2"], ["gripper", "0 / 0.4", "0 / 2"],
      ["depot", "3.6 / 0.8", "4 / 2"], ["blocksworld", "0 / 1", "0 / 1"]].map((r, i) => row(r, i))];
  table(s, rows, 7.6, 3.35, 5.1, [2.3, 1.4, 1.4], 13, "wrong literals table", 0.36);
  s.addText("spurious effects / lost true preconditions, mean over 5 folds. Small corpora (3-8 trajectories): hanoi and depot already collect them (hanoi 1.2 / 1.2 at 3 → 2.0 / 3.0 at 8); the other three have none.",
    { x: 7.6, y: 5.65, w: 5.1, h: 1.1, fontSize: 11, color: C.text2, margin: 0, valign: "top", isTextBox: true, objectName: "table note" });
}

// C. which errors
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "PI-SAM under VLM noise" });
  s.addText("A handful of misread frames is enough to break PI-SAM", { placeholder: "title" });
  stat(s, 0.6, 1.3, 3.0, "2 of 28,257", "npuzzle move transitions behind a wrong literal", C.accent2, "npuzzle stat");
  stat(s, 3.9, 1.3, 3.0, "11 of 11,473", "gripper pick transitions that removed (free ?g)", C.accent2, "gripper stat");
  stat(s, 7.2, 1.3, 2.6, "0", "of them on the ground-truth trajectories", C.accent1, "gt stat");
  stat(s, 10.1, 1.3, 2.6, "75%", "of depot load frames read (clear ?p) wrongly", C.accent3, "depot stat");
  const rows = [header(["Domain", "Wrong literal in PI-SAM's model (size 2,000, fold 0)", "Transitions supporting it"]),
    ...[
      ["npuzzle", "neighbor as effect of move; lost (neighbor ?from ?to), (at ?tile ?from)", "2-4 of 28,257 (0.01%)"],
      ["gripper", "lost (free ?g) from pick, (carry ?b ?g) from drop", "11 and 18 of ~11,470 (0.1-0.2%)"],
      ["hanoi", "static smaller-disc, smaller-peg as effects; lost on-disc, on-peg, clear-disc", "88-477 of 3,123-10,851 (1-4%)"],
      ["blocksworld", "lost (on ?x ?y) from unstack", "364 of 7,475 (4.9%)"],
      ["depot", "(clear ?p) as effect of load; (not (clear ?pl)) of drop", "2,150/2,879 (75%); 3,196/5,863 (55%)"],
      ["depot", "lost (in-truck ?p ?t) from unload, (on ?p ?q) from unstack", "410/2,889 (14%); 44/3,045 (1.4%)"],
    ].map((r, i) => row(r, i, { 1: { align: "left" } }))];
  table(s, rows, 0.6, 2.75, 12.1, [1.5, 7.2, 3.4], 13, "wrong literals by transitions", 0.4);
  bullets(s, [
    [{ text: "Rare, random errors ", bold: true }, { text: "(npuzzle, gripper): the chance of at least one grows with the data — hence the decline." }],
    [{ text: "Systematic errors ", bold: true }, { text: "(depot: a package in the crane read as not clear): a majority of transitions, so no arm can outvote them." }],
  ], 0.6, 6.0, 12.1, 0.95, "reading", 13);
}

// D. PI-SAM vs ROSAME
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "PI-SAM under VLM noise" });
  s.addText("Why VLM noise hurts PI-SAM and not ROSAME", { placeholder: "title" });
  card(s, 0.6, 1.35, 3.85, 1.85, "PI-SAM: logical, safe", ["Takes every observation at face value.", "One contradicting transition is final."], C.accent2, "pisam");
  card(s, 4.65, 1.35, 3.85, 1.85, "ROSAME: statistical", ["Fits one model to all transitions.", "A literal wrong in a few of thousands is outvoted; more data helps."], C.accent4, "rosame");
  card(s, 8.7, 1.35, 4.0, 1.85, "NPI-SAM: logical + repair", ["Repairs the conflicting observations first, then learns like PI-SAM.", "Solves 1.00 in four domains at every size."], C.accent1, "npisam");
  const rows = [header(["Size 2,000", "PI-SAM", "ROSAME", "ROSAME+MILP"]),
    ...[["blocksworld", "0 / 1", "0 / 0", "0 / 0"], ["gripper", "0 / 2", "0 / 0", "0 / 0"], ["hanoi", "20 / 7", "0 / 0", "0 / 0"],
      ["npuzzle", "2 / 2", "0 / 0", "0 / 0"], ["depot", "4 / 2", "2 / 0", "2 / 0"]].map((r, i) => row(r, i, { 1: { color: C.accent2, bold: true } }))];
  table(s, rows, 0.6, 3.6, 7.9, [2.2, 1.9, 1.9, 1.9], 14, "wrong literals by arm", 0.42);
  s.addText("spurious effects / lost true preconditions in the learned model, mean over 5 folds", { x: 0.6, y: 6.25, w: 7.9, h: 0.3, fontSize: 11, color: C.text2, margin: 0, isTextBox: true, objectName: "table note" });
  bullets(s, [
    [{ text: "Hanoi with ROSAME: ", bold: true }, { text: "0.4 wrong effects at size 10 → 0 at 2,000." }],
    [{ text: "Depot fails for every arm ", bold: true }, { text: "(ROSAME 0.46 solved at every size): the VLM's errors there are systematic." }],
  ], 8.9, 3.6, 3.8, 2.6, "notes", 14);
}

// ---------------------------------------------------------------- section 2
pres.addSection({ title: "Large corpora" });

// E. VLM arms solved: one chart per domain, NPI-SAM highlighted
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Large corpora" });
  s.addText("Large corpora, VLM arms: NPI-SAM stays at the top as data grows", { placeholder: "title" });
  const sizes = ["10", "50", "100", "500", "2,000"];
  const R = {
    blocksworld: [[0.28, 0.28, 0.28, 0.28, 0.28], [1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [1, 1, 1, 1, 1]],
    depot: [[0.56, 0.44, 0.40, 0.39, 0.39], [0.99, 0.77, 0.88, 0.95, 0.85], [0.46, 0.46, 0.46, 0.46, 0.46], [0.44, 0.41, 0.43, 0.41, 0.46]],
    gripper: [[0.68, 0.25, 0.26, 0.10, 0.10], [1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [1, 1, 1, 1, 1]],
    hanoi: [[0.08, 0.02, 0.02, 0.02, 0.02], [1, 1, 1, 1, 1], [0.74, 1, 1, 1, 1], [0.83, 1, 1, 1, 1]],
    npuzzle: [[1, 0.82, 0.82, 0.34, 0.01], [1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [1, 1, 1, 1, 1]],
  };
  const arms = ["PI-SAM", "NPI-SAM", "ROSAME", "ROSAME+MILP"];
  const pos = [[0.6, 1.3], [4.75, 1.3], [8.9, 1.3], [0.6, 4.15], [4.75, 4.15]];
  Object.entries(R).forEach(([d, vals], k) => {
    const [x, y] = pos[k];
    const order = [0, 2, 3, 1]; // NPI-SAM drawn last, on top
    const data = order.map((a) => ({ name: arms[a], labels: sizes, values: vals[a] }));
    s.addChart(pres.ChartType.line, data, {
      x, y, w: 3.95, h: 2.75, objectName: d + " solved chart",
      showTitle: true, title: d, titleFontSize: 13, titleColor: HEX.dk1, titleFontFace: "+mn-lt",
      chartColors: [HEX.accent2, HEX.accent4, HEX.accent6, HEX.accent1], lineSize: 2, lineDataSymbolSize: 5,
      valAxisMinVal: 0, valAxisMaxVal: 1.05, valAxisMajorUnit: 0.25, valAxisLabelFormatCode: "0.00",
      catAxisLabelColor: HEX.dk2, valAxisLabelColor: HEX.dk2, catAxisLabelFontSize: 10, valAxisLabelFontSize: 10,
      catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
      valGridLine: { color: "D5DEE1", size: 0.5 }, catGridLine: { style: "none" }, showLegend: false,
    });
  });
  const legend = [["NPI-SAM (ours)", C.accent1], ["ROSAME", C.accent4], ["ROSAME+MILP", C.accent6], ["PI-SAM", C.accent2]];
  legend.forEach(([t, col], i) => {
    s.addShape(pres.ShapeType.rect, { x: 9.1, y: 4.35 + i * 0.42, w: 0.35, h: 0.08, fill: { color: col }, line: { color: col }, objectName: t + " legend line" });
    s.addText(t, { x: 9.6, y: 4.2 + i * 0.42, w: 3.1, h: 0.38, fontSize: 13, bold: i === 0, color: C.text1, margin: 0, valign: "middle", isTextBox: true, objectName: t + " legend" });
  });
  s.addText("share of test problems solved vs training trajectories; mean over 5 folds. Where only two lines show, both ROSAME arms are at 1.00 under NPI-SAM.",
    { x: 9.1, y: 6.0, w: 3.6, h: 0.9, fontSize: 11, color: C.text2, margin: 0, valign: "top", isTextBox: true, objectName: "chart note" });
}

// F. time
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Large corpora" });
  s.addText("Large corpora, VLM arms: time to learn", { placeholder: "title" });
  const T = [
    ["blocksworld", [["10", "0 s", "34 s", "6 s", "44 s"], ["100", "2 s", "2.0 min", "32 s", "1.7 min"], ["2,000", "40 s", "18.9 min", "10.7 min", "21.4 min"]]],
    ["depot", [["10", "1 s", "1.6 min", "10 s", "2.0 min"], ["100", "6 s", "5.4 min", "54 s", "3.1 min"], ["2,000", "2.0 min", "60 min*", "18.2 min", "44.2 min"]]],
    ["gripper", [["10", "0 s", "2 s", "6 s", "53 s"], ["100", "2 s", "2.3 min", "49 s", "2.3 min"], ["2,000", "58 s", "28.4 min", "19.1 min", "39.9 min"]]],
    ["hanoi", [["10", "1 s", "1.5 min", "10 s", "2.3 min"], ["100", "6 s", "5.9 min", "51 s", "3.2 min"], ["2,000", "1.9 min", "60 min*", "16.9 min", "37.2 min"]]],
    ["npuzzle", [["10", "1 s", "6 s", "8 s", "3.6 min"], ["100", "10 s", "8.8 min", "47 s", "4.6 min"], ["2,000", "3.5 min", "60 min*", "17.2 min", "37.4 min"]]],
  ];
  const rows = [header(["Domain", "Size", "PI-SAM", "NPI-SAM", "ROSAME", "ROSAME+MILP"])];
  T.forEach(([d, rs], g) => rs.forEach((r, k) => {
    const rr = row([k === 0 ? d : "", ...r], g);
    if (k === 0) rr[0].options.bold = true;
    rows.push(rr);
  }));
  table(s, rows, 0.6, 1.3, 8.3, [1.6, 1.0, 1.35, 1.45, 1.35, 1.55], 12, "time table", 0.3);
  s.addText("median learning time over 5 folds; sizes 50 and 500 in docs/image-experiments-large-qwen.md", { x: 0.6, y: 6.25, w: 8.3, h: 0.3, fontSize: 11, color: C.text2, margin: 0, isTextBox: true, objectName: "table note" });
  bullets(s, [
    [{ text: "* NPI-SAM is anytime: ", bold: true }, { text: "at 60 min it hit the run's budget (3,600 s) and returned its best model so far." }],
    [{ text: "ROSAME arms ", bold: true }, { text: "stop when the training loss plateaus (large-corpora setting), at most 2,000 epochs." }],
    [{ text: "PI-SAM ", bold: true }, { text: "learns in seconds to minutes — one pass over the data." }],
  ], 9.3, 1.3, 3.4, 5.0, "time notes", 14);
}

// G. image arms
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Large corpora" });
  s.addText("Large corpora, image arms: now at 64×64, as in the authors' code", { placeholder: "title" });
  stat(s, 0.6, 1.3, 2.9, "250", "runs at 64×64, batch 128: 5 sizes × 5 folds × 2 arms", C.accent1, "runs stat");
  stat(s, 3.8, 1.3, 2.9, "10-22 min", "per run without MILP, size 10 (npuzzle 92 min)", C.accent4, "dl stat");
  stat(s, 7.0, 1.3, 2.9, "57-115 min", "per run with MILP, size 10; all 5,000 epochs", C.accent4, "milp stat");
  stat(s, 10.2, 1.3, 2.5, "21-22 Dec", "all sizes done (500 running, 2,000 queued)", C.accent3, "eta stat");
  const rows = [header(["Size 10", "ROSAME-I 26: original → 64×64", "+MILP: original → 64×64", "NPI-SAM"]),
    ...[["blocksworld", "0.35 → 1.00 (every fold)", "1.00 → 1.00", "1.00"], ["depot", "0.87 → 0.72", "0.86 → 0.95", "0.99"], ["gripper", "0.23 → 0.40", "0.16 → 0.16", "1.00"],
      ["hanoi", "1.00 → 1.00", "1.00 → 1.00", "1.00"], ["npuzzle", "0.60 → 0.80", "1.00 → running", "1.00"]].map((r, i) => row(r, i, { 3: { color: C.accent1, bold: true } }))];
  table(s, rows, 0.6, 2.95, 7.6, [1.55, 2.55, 2.3, 1.2], 13, "size 10 comparison", 0.4);
  s.addText("share of test problems solved, mean over 5 folds; NPI-SAM on the same 10 trajectories as the VLM arm", { x: 0.6, y: 5.45, w: 7.6, h: 0.3, fontSize: 11, color: C.text2, margin: 0, isTextBox: true, objectName: "table note" });
  bullets(s, [
    [{ text: "Image size: ", bold: true }, { text: "each frame resized to a 64×64 square on the [0, 1] tensor (their TraceResize); identical output to theirs." }],
    [{ text: "Without MILP, folds swing between all and nothing ", bold: true }, { text: "(npuzzle fold 1: 0 → 1, fold 3: 1 → 0)." }],
    [{ text: "The loss is within 5% of its lowest ", bold: true }, { text: "after 500-1,200 of the 5,000 epochs." }],
    [{ text: "At 64×64 the text labels of depot and gripper ", bold: true }, { text: "(ball numbers, crate names) are unreadable." }],
  ], 8.6, 2.95, 4.1, 4.0, "image notes", 13);
  s.addText("Original size, 5,000 epochs: sizes 10 and 50 done (96 of 100 runs); size 100 on hold until the 64×64 runs finish.",
    { x: 0.6, y: 5.9, w: 7.6, h: 0.8, fontSize: 13, color: C.text2, margin: 0, valign: "top", isTextBox: true, objectName: "original size note" });
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
