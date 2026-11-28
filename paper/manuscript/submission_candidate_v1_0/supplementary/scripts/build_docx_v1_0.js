// Formatter v1.0: manuscript_v1_0.md -> manuscript_v1_0.docx (venue-neutral, single column, A4).
// Usage: node build_docx_v1_0.js <manuscript.md> <package_dir> <out.docx> <inventory.json>
// Formatting only: every paragraph, list item, table cell, figure, equation and reference in the Markdown is emitted.
const fs = require("fs");
const path = require("path");
const D = require("docx");
const [, , MD, PKG, OUT, INV] = process.argv;
const md = fs.readFileSync(MD, "utf8").replace(/\r\n/g, "\n");
const FONT = "Cambria", SANS = "Calibri", MONO = "Consolas";
const PAGE_W = 11906, PAGE_H = 16838, MARGIN = 1440, TEXT_W = PAGE_W - 2 * MARGIN;
const inv = { headings: [], tables: [], figures: [], equations: [], references: 0, paragraphs: 0, list_items: 0 };

// ---------------------------------------------------------------- inline LaTeX -> runs (subscripts/superscripts)
const SYM = { "\\cdot": "·", "\\mid": "|", "\\ge": "≥", "\\le": "≤", "\\Delta": "Δ", "\\in": "∈", "\\#": "#", "\\{": "{", "\\}": "}",
  "\\big": "", "\\Big": "", "\\left": "", "\\right": "", "\\,": " ", "\\;": " ", "\\tfrac": "", "\\qquad": "    " };
function latexRuns(tex, base) {
  let s = tex.replace(/\\(mathrm|text|operatorname)\{([^}]*)\}/g, "$2");
  for (const [k, v] of Object.entries(SYM)) s = s.split(k).join(v);
  const runs = [];
  const re = /([_^])(\{[^}]*\}|.)/g;
  let last = 0, m;
  while ((m = re.exec(s))) {
    if (m.index > last) runs.push(new D.TextRun({ text: s.slice(last, m.index), italics: true, ...base }));
    const t = m[2].replace(/^\{|\}$/g, "");
    runs.push(new D.TextRun({ text: t, italics: true, ...(m[1] === "_" ? { subScript: true } : { superScript: true }), ...base }));
    last = re.lastIndex;
  }
  if (last < s.length) runs.push(new D.TextRun({ text: s.slice(last), italics: true, ...base }));
  return runs;
}
// ---------------------------------------------------------------- inline markdown
function inline(text, base = {}) {
  const runs = [];
  text = text.replace(/\\\*/g, "\u0000");
  const re = /(\$([^$]+)\$|\*\*(.+?)\*\*|`([^`]+)`|\*([^*]+?)\*)/g;
  let last = 0, m;
  const push = (t, o) => { if (t) runs.push(new D.TextRun({ text: t.replace(/\u0000/g, "*"), ...base, ...o })); };
  while ((m = re.exec(text))) {
    push(text.slice(last, m.index), {});
    if (m[2] !== undefined) runs.push(...latexRuns(m[2], base));
    else if (m[3] !== undefined) m[3].split(/\*([^*]+)\*/).forEach((seg, i) => push(seg, i % 2 ? { bold: true, italics: true } : { bold: true }));
    else if (m[4] !== undefined) push(m[4], { font: MONO, size: 19 });
    else if (m[5].includes("`")) runs.push(...inline(m[5], { ...base, italics: true }));
    else push(m[5], { italics: true });
    last = re.lastIndex;
  }
  push(text.slice(last), {});
  return runs;
}
const P = (children, o = {}) => new D.Paragraph({ children, ...o });

// ---------------------------------------------------------------- display equations (native Word math, per \tag)
const MR = (t) => new D.MathRun(t);
const sub = (b, s) => new D.MathSubScript({ children: [MR(b)], subScript: [MR(s)] });
const frac = (n, d) => new D.MathFraction({ numerator: n, denominator: d });
const EQ = {
  1: [[MR("route(s) = "), new D.MathSubScript({ children: [MR("argmax")], subScript: [MR("r∈{ANI,CON}")] }), MR(" "), sub("P", "k"), MR("(r∣s),   if max("), sub("P", "k"), MR("(ANI∣s), "), sub("P", "k"), MR("(CON∣s)) ≥ "), sub("t", "k")],
      [MR("route(s) = NONE,   otherwise")]],
  2: [[sub("f", "j"), MR("(s) = "), sub("a", "j"), MR("(s)   if route(s) = ANI")],
      [sub("f", "j"), MR("(s) = "), sub("c", "j"), MR("(s)   if route(s) = CON")],
      [sub("f", "j"), MR("(s) = "), sub("v", "j"), MR("(s)   if route(s) = NONE")]],
  3: [[MR("BA = "), frac([sub("recall", "S"), MR(" + "), sub("recall", "NS")], [MR("2")]), MR(",     "), sub("ΔBA", "j"), MR(" = BA("), sub("f", "j"), MR(") − BA("), sub("v", "j"), MR(")")]],
};
function equation(n) {
  inv.equations.push(n);
  const none = { style: D.BorderStyle.NONE, size: 0, color: "FFFFFF" }, nb = { top: none, bottom: none, left: none, right: none };
  const wNum = 800, wEq = TEXT_W - 2 * wNum;
  return new D.Table({ width: { size: TEXT_W, type: D.WidthType.DXA }, columnWidths: [wNum, wEq, wNum], borders: { ...nb, insideHorizontal: none, insideVertical: none },
    rows: [new D.TableRow({ cantSplit: true, children: [
      new D.TableCell({ width: { size: wNum, type: D.WidthType.DXA }, borders: nb, children: [P([])] }),
      new D.TableCell({ width: { size: wEq, type: D.WidthType.DXA }, borders: nb, verticalAlign: D.VerticalAlign.CENTER,
        children: EQ[n].map((line) => new D.Paragraph({ alignment: D.AlignmentType.CENTER, spacing: { before: 40, after: 40 }, children: [new D.Math({ children: line })] })) }),
      new D.TableCell({ width: { size: wNum, type: D.WidthType.DXA }, borders: nb, verticalAlign: D.VerticalAlign.CENTER, children: [P([new D.TextRun(`(${n})`)], { alignment: D.AlignmentType.RIGHT })] }),
    ] })] });
}
// ---------------------------------------------------------------- tables
function table(lines, capRuns) {
  const cells = (r) => r.replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
  const aligns = cells(lines[1]).map((c) => (/:$/.test(c) ? "r" : "l"));
  const rows = [cells(lines[0]), ...lines.slice(2).map(cells)];
  const ncol = rows[0].length;
  const len = Array.from({ length: ncol }, (_, c) => Math.max(...rows.map((r) => (r[c] || "").replace(/[*`]/g, "").length)));
  const w = len.map((l) => Math.min(Math.max(l, 8), 70)), sum = w.reduce((a, b) => a + b, 0);
  const widths = w.map((x) => Math.floor((TEXT_W * x) / sum)); widths[ncol - 1] += TEXT_W - widths.reduce((a, b) => a + b, 0);
  const rule = (sz) => ({ style: D.BorderStyle.SINGLE, size: sz, color: "000000" }), none = { style: D.BorderStyle.NONE, size: 0, color: "FFFFFF" };
  const fs = ncol >= 7 ? 16 : ncol >= 6 ? 17 : 18;
  const trs = rows.map((r, ri) => new D.TableRow({ tableHeader: ri === 0, cantSplit: true, children: r.map((cell, ci) => new D.TableCell({
    width: { size: widths[ci], type: D.WidthType.DXA }, margins: { top: 40, bottom: 40, left: 70, right: 70 },
    shading: ri === 0 ? { type: D.ShadingType.CLEAR, fill: "EDEDED", color: "auto" } : undefined,
    borders: { top: ri === 0 ? rule(12) : none, bottom: ri === 0 ? rule(6) : ri === rows.length - 1 ? rule(12) : none, left: none, right: none },
    children: [P(inline(cell || "", ri === 0 ? { bold: true, size: fs } : { size: fs }), { alignment: aligns[ci] === "r" ? D.AlignmentType.RIGHT : D.AlignmentType.LEFT, spacing: { before: 0, after: 0, line: 240 } })],
  })) }));
  inv.tables.push({ rows: rows.length, cols: ncol, cells: rows.flat().map((c) => c.replace(/[*`]/g, "")) });
  const out = [];
  if (capRuns) out.push(P(capRuns, { style: "Caption" }));
  out.push(new D.Table({ width: { size: TEXT_W, type: D.WidthType.DXA }, columnWidths: widths, rows: trs }), P([], { spacing: { before: 0, after: 100 } }));
  return out;
}
// ---------------------------------------------------------------- figures
function pngSize(buf) { return { w: buf.readUInt32BE(16), h: buf.readUInt32BE(20) }; }
function figure(alt, src) {
  const buf = fs.readFileSync(path.join(PKG, src));
  const { w, h } = pngSize(buf);
  const maxW = h / w > 0.6 ? 420 : 600, width = Math.min(maxW, w), height = Math.round((h / w) * width);
  inv.figures.push(alt.split(".")[0]);
  const m = /^(Figure \d+\.)\s*(.*)$/s.exec(alt);
  return [P([new D.ImageRun({ type: "png", data: buf, transformation: { width, height }, altText: { title: m[1], description: m[2], name: m[1] } })],
            { alignment: D.AlignmentType.CENTER, spacing: { before: 160, after: 60 }, keepNext: true }),
          P([new D.TextRun({ text: m[1] + " ", bold: true }), ...inline(m[2])], { style: "Caption", spacing: { before: 0, after: 200 } })];
}
// ---------------------------------------------------------------- parse
const lines = md.split("\n");
const children = [];
let i = 0, numInstance = 0, inRefs = false;
const listStack = [];
const flush = () => { listStack.length = 0; };
let pendingCaption = null;
while (i < lines.length) {
  const l = lines[i];
  let m;
  if (l.trim() === "") { let k = i + 1; while (k < lines.length && lines[k].trim() === "") k++; if (!/^\s*(\d+\.|[-*])\s+/.test(lines[k] || "")) flush(); i++; continue; }
  if ((m = /^# (.*)$/.exec(l))) {
    children.push(P([new D.TextRun(m[1])], { style: "TitleX" })); inv.headings.push(m[1]); i++; continue;
  }
  if ((m = /^## (.*)$/.exec(l))) {
    flush(); inv.headings.push(m[1]); inRefs = /^References/.test(m[1]);
    const unnumbered = !/^\d/.test(m[1]);
    children.push(P([new D.TextRun(m[1])], { heading: D.HeadingLevel.HEADING_1, pageBreakBefore: inRefs, alignment: /^Abstract/.test(m[1]) ? D.AlignmentType.CENTER : undefined }));
    i++; continue;
  }
  if ((m = /^### (.*)$/.exec(l))) { flush(); inv.headings.push(m[1]); children.push(P([new D.TextRun(m[1])], { heading: D.HeadingLevel.HEADING_2 })); i++; continue; }
  if ((m = /^!\[(.+)\]\((.+)\)\s*$/.exec(l))) { flush(); children.push(...figure(m[1], m[2])); i++; continue; }
  if (/^\$\$/.test(l)) { // display equation (possibly multi-line) ending with $$
    let block = l; while (!/\$\$\s*$/.test(block.replace(/^\$\$/, "")) && i + 1 < lines.length) { i++; block += "\n" + lines[i]; }
    const tag = /\\tag\{(\d+)\}/.exec(block); children.push(equation(Number(tag[1]))); i++; continue;
  }
  if ((m = /^\*\*Table (\d+)\.\*\*\s*(.*)$/.exec(l))) { flush(); pendingCaption = [new D.TextRun({ text: `Table ${m[1]}. `, bold: true }), ...inline(m[2])]; i++; continue; }
  if (/^\|/.test(l)) {
    flush(); const tl = []; while (i < lines.length && /^\|/.test(lines[i])) { tl.push(lines[i]); i++; }
    children.push(...table(tl, pendingCaption)); pendingCaption = null; continue;
  }
  if ((m = /^(\s*)([-*]|\d+\.)\s+(.*)$/.exec(l))) {
    const level = m[1].length >= 2 ? 1 : 0, ordered = /\d+\./.test(m[2]);
    if (!listStack[level] || listStack[level].ordered !== ordered) { listStack[level] = { ordered, inst: ++numInstance }; }
    listStack.length = level + 1;
    children.push(P(inline(m[3]), { style: "Body", numbering: { reference: ordered ? "num" : "bul", level, instance: listStack[level].inst }, spacing: { after: 50 } }));
    inv.list_items++; i++; continue;
  }
  if (/^\s{2,}\S/.test(l) && listStack.length) { children.push(P(inline(l.trim()), { style: "Body", indent: { left: 540 } })); inv.paragraphs++; i++; continue; }
  flush();
  if (inRefs) { children.push(P(inline(l), { style: "Ref" })); inv.references++; }
  else if (/^\*\*Keywords:\*\*/.test(l)) children.push(P(inline(l), { style: "Body", spacing: { before: 120, after: 240 } }));
  else if (/^\*\*\[Author/.test(l)) children.push(P(inline(l), { alignment: D.AlignmentType.CENTER, spacing: { after: 80 } }));
  else if (/^\*Submission candidate/.test(l)) children.push(P(inline(l, { size: 17, color: "595959" }), { alignment: D.AlignmentType.CENTER, spacing: { after: 240 } }));
  else { children.push(P(inline(l), { style: "Body" })); inv.paragraphs++; }
  i++;
}
// ---------------------------------------------------------------- document
const doc = new D.Document({
  creator: "[Author placeholder]", title: inv.headings[0], description: "Submission candidate v1.0 (venue-neutral)",
  styles: {
    default: { document: { run: { font: FONT, size: 22 }, paragraph: { spacing: { line: 288 } } },
      heading1: { run: { font: SANS, size: 26, bold: true, color: "1F3864" }, paragraph: { spacing: { before: 320, after: 120 }, keepNext: true, keepLines: true } },
      heading2: { run: { font: SANS, size: 23, bold: true, color: "1F3864" }, paragraph: { spacing: { before: 220, after: 90 }, keepNext: true, keepLines: true } } },
    paragraphStyles: [
      { id: "Body", name: "Body Text X", basedOn: "Normal", run: { font: FONT, size: 22 }, paragraph: { spacing: { after: 120, line: 300 }, alignment: D.AlignmentType.JUSTIFIED } },
      { id: "TitleX", name: "Title X", basedOn: "Normal", run: { font: FONT, size: 34, bold: true }, paragraph: { alignment: D.AlignmentType.CENTER, spacing: { before: 120, after: 200, line: 360 } } },
      { id: "Caption", name: "Caption X", basedOn: "Normal", run: { font: SANS, size: 18 }, paragraph: { spacing: { before: 160, after: 80 }, keepNext: true, alignment: D.AlignmentType.LEFT } },
      { id: "Ref", name: "Reference", basedOn: "Normal", run: { font: FONT, size: 19 }, paragraph: { indent: { left: 360, hanging: 360 }, spacing: { after: 90, line: 260 } } },
    ],
  },
  numbering: { config: [
    { reference: "bul", levels: [
      { level: 0, format: D.LevelFormat.BULLET, text: "•", alignment: D.AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } },
      { level: 1, format: D.LevelFormat.BULLET, text: "–", alignment: D.AlignmentType.LEFT, style: { paragraph: { indent: { left: 1080, hanging: 270 } } } }] },
    { reference: "num", levels: [
      { level: 0, format: D.LevelFormat.DECIMAL, text: "%1.", alignment: D.AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 360 } } } },
      { level: 1, format: D.LevelFormat.LOWER_LETTER, text: "(%2)", alignment: D.AlignmentType.LEFT, style: { paragraph: { indent: { left: 1080, hanging: 360 } } } }] },
  ] },
  sections: [{
    properties: { page: { size: { width: PAGE_W, height: PAGE_H }, margin: { top: MARGIN, bottom: MARGIN, left: MARGIN, right: MARGIN, header: 708, footer: 708 } } },
    headers: { default: new D.Header({ children: [P([new D.TextRun({ text: "NLI-guided specialist routing for LLM judges of RAG faithfulness · submission candidate v1.0", size: 16, color: "7F7F7F", font: SANS })], { alignment: D.AlignmentType.CENTER })] }) },
    footers: { default: new D.Footer({ children: [P([new D.TextRun({ children: [D.PageNumber.CURRENT, " / ", D.PageNumber.TOTAL_PAGES], size: 18, font: SANS })], { alignment: D.AlignmentType.CENTER })] }) },
    children,
  }],
});
D.Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(OUT, buf); fs.writeFileSync(INV, JSON.stringify(inv, null, 1)); console.log("written", OUT, buf.length); });
