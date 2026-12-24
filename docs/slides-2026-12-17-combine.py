"""The user's Google deck plus the new slides, in the deck's own layouts and style."""
import copy
import sys

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

SRC, OUT, IMG = sys.argv[1], sys.argv[2], sys.argv[3]
prs = Presentation(SRC)
orig = list(prs.slides)  # 1 title, 2 flow, 3 setup, 4-8 small corpus, 9 large (outdated), 10 rates
LAYOUT = orig[1].slide_layout

NPI, PIS, ROS, RSM = "8E7CC3", "F1C232", "1155CC", "FF9900"
RSI, RSIM = "FF9900", "E06666"
GREY = "666666"


def new_slide(title):
    s = prs.slides.add_slide(LAYOUT)
    for ph in list(s.placeholders):
        if ph.placeholder_format.type != 1 and "Title" not in ph.name and ph.placeholder_format.idx != 0:
            ph._element.getparent().remove(ph._element)
    t = s.shapes.title
    t.left, t.top, t.width, t.height = 131700, 85025, 8520600, 572700
    t.text = title
    bodyPr = t.text_frame._txBody.find(qn("a:bodyPr"))
    for child in list(bodyPr):
        bodyPr.remove(child)
    fit = etree.SubElement(bodyPr, qn("a:normAutofit"))
    fit.set("fontScale", "90000")
    for k, v in (("anchor", "t"), ("lIns", "91425"), ("tIns", "91425"), ("rIns", "91425"), ("bIns", "91425"), ("wrap", "square")):
        bodyPr.set(k, v)
    p0 = t.text_frame.paragraphs[0]
    p0.alignment = 1
    return s


def set_bullet(paragraph, char="-", level=0):
    pPr = paragraph._p.get_or_add_pPr()
    pPr.set("marL", str(457200 + level * 457200))
    pPr.set("indent", str(-342900))
    for tag in ("a:buNone", "a:buChar", "a:buAutoNum"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    bu = etree.SubElement(pPr, qn("a:buChar"))
    bu.set("char", char)


def text(s, x, y, w, h, items, size=17, bullets=True, color=None):
    """items: list of str or list of (text, bold, color) runs; tuples (level, item) for sub-bullets."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, it in enumerate(items):
        level = 0
        if isinstance(it, tuple) and isinstance(it[0], int):
            level, it = it
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        runs = [(it, False, None)] if isinstance(it, str) else it
        for t, b, c in runs:
            r = p.add_run()
            r.text = t
            r.font.size = Pt(size)
            r.font.bold = b
            if c or color:
                r.font.color.rgb = RGBColor.from_string(c or color)
        if bullets:
            set_bullet(p, "-", level)
        p.space_after = Pt(4)
    return tb


def legend(s, x, y, parts, size=18):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(9.0), Inches(0.5))
    p = tb.text_frame.paragraphs[0]
    for i, (t, c) in enumerate(parts):
        r = p.add_run()
        r.text = t + (", " if i < len(parts) - 1 else "")
        r.font.size = Pt(size)
        r.font.color.rgb = RGBColor.from_string(c)


def table(s, x, y, w, rows, col_w, size=10, row_h=0.27, bold_cols=(), color_cols=None, fills=()):
    shape = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row_h * len(rows)))
    tbl = shape.table
    style = shape._element.graphic.graphicData.tbl.tblPr
    sid = style.find(qn("a:tableStyleId"))
    if sid is None:
        sid = etree.SubElement(style, qn("a:tableStyleId"))
    sid.text = "{5940675A-B579-460E-94D1-54222C63F5DA}"  # No Style, Table Grid
    style.set("firstRow", "0")
    style.set("bandRow", "0")
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.05)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.text = str(val)
            if (i, j) in fills:
                cell.fill.solid()
                cell.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0x00)
            for p in cell.text_frame.paragraphs:
                p.font.size = Pt(size)
                for r in p.runs:
                    r.font.size = Pt(size)
                    r.font.bold = (i == 0) or (j in bold_cols)
                    r.font.color.rgb = RGBColor(0, 0, 0)
                    if color_cols and j in color_cols and i > 0:
                        r.font.color.rgb = RGBColor.from_string(color_cols[j])
    return shape


def note(s, x, y, w, t, size=11):
    return text(s, x, y, w, 0.35, [t], size=size, bullets=False, color=GREY)


# ---------------------------------------------------------------- title date
for ph in orig[0].placeholders:
    if ph.text_frame.text.strip() == "10.12.26":
        ph.text_frame.paragraphs[0].runs[0].text = "17.12.26"

# ---------------------------------------------------------------- new slides
# R. rates on the training frames
s_rates = new_slide("qwen, thinking on: mask/flip rates on the training data")
table(s_rates, 0.2, 0.8, 9.6, [
    ["domain", "small corpus\n(10 problems)\nmask % / flip %", "small: worst predicate\n(flip %)", "large corpus\n(2,500 problems)\nmask % / flip %", "large: worst predicate\n(flip %; false pos. / false neg.)"],
    ["blocksworld", "0.00 / 0.13", "on 0.2", "0.014 / 0.48", "on 0.78 (23 / 5,143)"],
    ["depot", "0.00 / 2.78", "clear 8.5", "0.00 / 3.30", "clear 15.46 (14,906 / 43,193)"],
    ["gripper", "0.00 / 0.00", "none", "0.00 / 0.024", "free 0.077 (28 / 28)"],
    ["hanoi", "0.00 / 0.82", "clear-disc 2.4", "0.00 / 0.91", "smaller-disc 1.79 (4,998 / 4,998)"],
    ["npuzzle", "0.00 / 0.15", "neighbor 0.3", "0.006 / 0.005", "neighbor 0.007 (22 / 155)"],
], [1.25, 1.95, 1.75, 1.95, 2.7], size=11, row_h=0.32)
note(s_rates, 0.21, 3.4, 9.6, "interior frames only (the init and final frames are GT and not classified); large corpus: 26,425-37,579 interior frames per domain, 1.0-5.3 M atoms", size=10)
text(s_rates, 0.21, 3.8, 9.6, 1.7, [
    "almost no masking; flips 0-3.3%, larger on the large corpus in blocksworld and depot",
    "depot: 34% of true clear facts read false on the large corpus (the small corpus had almost only false positives)",
    "one answer per distinct image, so an error repeats in every frame that shows it (hanoi: 20,000 flipped atoms from 81 answers)",
], size=13)

# A. PI-SAM effect rule
s_a = new_slide("pi-sam: one transition makes a fluent an effect")
text(s_a, 0.21, 0.8, 9.6, 0.45, [[("question: same action, two transitions; fluent f appears in the next state of one and not of the other. is f an effect?", False, NPI)]], size=15, bullets=False)
text(s_a, 0.21, 1.4, 9.6, 3.9, [
    [("yes. ", True, None), ("transition 1 (s ⊨ ¬f, s′ ⊨ f, both unmasked) adds f as an effect", False, None)],
    (1, "transition 2 (s′ ⊨ ¬f) records f as \"cannot be an effect\", but pi-sam's final model never reads that set"),
    [("effects = union over transitions: ", True, None), ("nothing ever removes an effect", False, None)],
    [("preconditions = intersection: ", True, None), ("one pre-state that shows a true precondition as false (unmasked) removes it for good", False, None)],
    [("npi-sam ", True, NPI), ("treats exactly this disagreement as a conflict, and its MILP repairs the observations until none is left", False, None)],
    (1, "code: src/pi_sam/pi_sam_learning.py (handle_effects), sam_learning matching_utils.py"),
], size=16)

# B. degradation
s_b = new_slide("pi-sam: more traces make it worse, by design")
text(s_b, 0.21, 0.8, 9.6, 1.05, [
    "pi-sam's rules are monotone and one-strike: each extra transition can only add an effect or drop a precondition",
    "with noise, wrong literals pile up as data grows, then level off",
], size=15)
legend(s_b, 0.21, 1.85, [("npi-sam", NPI), ("pisam", PIS)], size=16)
s_b.shapes.add_picture(IMG + "strip_large_pisam.png", Inches(0.17), Inches(2.3), width=Inches(9.67))
note(s_b, 0.21, 3.95, 9.6, "large corpus, vlm solving ratio vs training traces (10-2,000); dotted = mean, band = min-max of 5 folds")
table(s_b, 0.25, 4.35, 9.5, [
    ["wrong literals in pi-sam's model (spurious effects / lost preconditions)", "blocksworld", "depot", "gripper", "hanoi", "npuzzle"],
    ["10 traces → 2,000 traces", "0/1 → 0/1", "3.6/0.8 → 4/2", "0/0.4 → 0/2", "12.6/4.2 → 20/7", "0/0 → 2/2"],
], [3.5, 1.15, 1.25, 1.2, 1.3, 1.1], size=10, row_h=0.42)

# C. which errors
s_c = new_slide("pi-sam: a handful of misread frames is enough")
table(s_c, 0.17, 0.8, 9.66, [
    ["domain", "wrong literal in pi-sam's model (2,000 traces, fold 0)", "transitions supporting it"],
    ["npuzzle", "neighbor as effect of move; lost (neighbor ?from ?to), (at ?tile ?from)", "2-4 of 28,257 (0.01%)"],
    ["gripper", "lost (free ?g) from pick, (carry ?b ?g) from drop", "11 and 18 of ~11,470 (0.1-0.2%)"],
    ["hanoi", "static smaller-disc, smaller-peg as effects; lost on-disc, on-peg, clear-disc", "88-477 of 3,123-10,851 (1-4%)"],
    ["blocksworld", "lost (on ?x ?y) from unstack", "364 of 7,475 (4.9%)"],
    ["depot", "(clear ?p) as effect of load; (not (clear ?pl)) of drop", "2,150/2,879 (75%); 3,196/5,863 (55%)"],
    ["depot", "lost (in-truck ?p ?t) from unload, (on ?p ?q) from unstack", "410/2,889 (14%); 44/3,045 (1.4%)"],
], [1.15, 5.6, 2.91], size=10, row_h=0.34)
text(s_c, 0.21, 3.35, 9.6, 2.1, [
    "on the ground-truth trajectories every count above is 0: all of it is vlm error",
    [("rare, random errors ", True, None), ("(npuzzle, gripper): the chance of at least one grows with the data, hence the decline", False, None)],
    [("systematic errors ", True, None), ("(depot: a package in the crane read as not clear): a majority of transitions, so no arm can outvote them", False, None)],
], size=15)

# D. pisam vs rosame
s_d = new_slide("why vlm noise hurts pi-sam and not rosame")
text(s_d, 0.21, 0.8, 9.6, 1.9, [
    [("pi-sam: ", True, PIS), ("logical and safe; every observation is taken at face value, one contradiction is final", False, None)],
    [("rosame: ", True, ROS), ("statistical; fits one model to all transitions, so a literal wrong in a few of thousands is outvoted, and more data helps", False, None)],
    [("npi-sam: ", True, NPI), ("repairs the conflicting observations first, then learns like pi-sam", False, None)],
], size=15)
table(s_d, 0.25, 2.85, 6.0, [
    ["2,000 traces", "pi-sam", "rosame", "rosame+MILP"],
    ["blocksworld", "0 / 1", "0 / 0", "0 / 0"],
    ["gripper", "0 / 2", "0 / 0", "0 / 0"],
    ["hanoi", "20 / 7", "0 / 0", "0 / 0"],
    ["npuzzle", "2 / 2", "0 / 0", "0 / 0"],
    ["depot", "4 / 2", "2 / 0", "2 / 0"],
], [1.5, 1.5, 1.5, 1.5], size=11, row_h=0.3)
note(s_d, 0.21, 4.75, 6.2, "spurious effects / lost true preconditions in the learned model, mean of 5 folds")
text(s_d, 6.45, 2.85, 3.4, 2.2, [
    "rosame on hanoi: 0.4 wrong effects at 10 traces → 0 at 2,000",
    "depot is hard for every arm (rosame 0.46 at every size): its errors are systematic",
], size=13)

# D2. depot
s_dep = new_slide("why rosame fails on depot (large corpus)")
table(s_dep, 0.2, 0.8, 5.2, [
    ["wrong precondition (2,000 traces)", "pi-sam", "npi-sam", "rosame", "rosame+MILP"],
    ["unload requires (clear ?p)", "0/5", "1/5", "5/5", "5/5"],
    ["drop requires (clear ?pl)", "0/5", "1/5", "5/5", "5/5"],
], [1.85, 0.6, 0.7, 0.7, 1.35], size=10, row_h=0.3)
table(s_dep, 5.6, 0.8, 4.2, [
    ["pre-state fact (fold 0)", "ground truth", "vlm reads true"],
    ["(clear ?p) before unload\n(package in the truck)", "false in all 2,889", "70.5%"],
    ["(clear ?pl) before drop", "true in 5,862 of 5,863", "57.8%"],
], [1.75, 1.45, 1.0], size=10, row_h=0.3)
note(s_dep, 0.21, 2.05, 9.6, "left: folds (of 5) whose learned model has the precondition; neither is in the reference domain", size=10)
text(s_dep, 0.21, 2.45, 9.6, 3.0, [
    [("rosame follows the majority: ", True, ROS), ("the package reads as clear in 70% of unload pre-states, so \"the package must be clear\" becomes a precondition of unload. a package in a truck is never clear, so unload can never apply and no plan can take a package out of a truck: likely why rosame stays at 0.46", False, None)],
    [("pi-sam keeps a precondition only if every transition supports it: ", True, PIS), ("the 852 unloads that show the package not clear remove it for good. false positives cannot create preconditions; rare false negatives on true ones are what hurt pi-sam", False, None)],
    [("the MILP does not rescue rosame: ", True, RSM), ("its minimal repair agrees with the 70% majority. npi-sam learns preconditions with pi-sam's rule after its repair (kept in 1 fold of 5)", False, None)],
    "elsewhere vlm errors are rare and scattered, so rosame's averaging wins; depot's are systematic",
], size=13)

# L1. large corpus vlm
s_l1 = new_slide("large corpus (10-2,000 traces): vlm solving ratio")
text(s_l1, 0.21, 0.8, 9.6, 1.25, [
    "npi-sam: 1.00 in blocksworld, gripper, hanoi and npuzzle at every size; depot 0.77-0.99",
    "rosame and rosame+milp: 1.00 except depot (0.41-0.46) and hanoi at 10 traces",
    "pisam degrades as data grows (npuzzle 1.00 → 0.01)",
], size=15)
legend(s_l1, 0.21, 2.2, [("npi-sam", NPI), ("pisam", PIS), ("rosame", ROS), ("rosame+MILP", RSM)])
s_l1.shapes.add_picture(IMG + "strip_large_vlm.png", Inches(0.17), Inches(2.75), width=Inches(9.67))
note(s_l1, 0.21, 4.45, 9.6, "all 4 arms x 5 sizes x 5 folds are in; dotted = mean, band = min-max of 5 folds")

# L2. time
s_l2 = new_slide("large corpus: time to learn (vlm arms)")
rows = [["domain", "traces", "pi-sam", "npi-sam", "rosame", "rosame+MILP"]]
T = [("blocksworld", [("10", "0 s", "34 s", "6 s", "44 s"), ("100", "2 s", "2.0 min", "32 s", "1.7 min"), ("2,000", "40 s", "18.9 min", "10.7 min", "21.4 min")]),
     ("depot", [("10", "1 s", "1.6 min", "10 s", "2.0 min"), ("100", "6 s", "5.4 min", "54 s", "3.1 min"), ("2,000", "2.0 min", "60 min*", "18.2 min", "44.2 min")]),
     ("gripper", [("10", "0 s", "2 s", "6 s", "53 s"), ("100", "2 s", "2.3 min", "49 s", "2.3 min"), ("2,000", "58 s", "28.4 min", "19.1 min", "39.9 min")]),
     ("hanoi", [("10", "1 s", "1.5 min", "10 s", "2.3 min"), ("100", "6 s", "5.9 min", "51 s", "3.2 min"), ("2,000", "1.9 min", "60 min*", "16.9 min", "37.2 min")]),
     ("npuzzle", [("10", "1 s", "6 s", "8 s", "3.6 min"), ("100", "10 s", "8.8 min", "47 s", "4.6 min"), ("2,000", "3.5 min", "60 min*", "17.2 min", "37.4 min")])]
for d, rs in T:
    for k, r in enumerate(rs):
        rows.append([d if k == 0 else "", *r])
table(s_l2, 0.25, 0.8, 6.3, rows, [1.25, 0.75, 0.95, 1.05, 1.05, 1.25], size=9, row_h=0.26)
text(s_l2, 6.75, 0.8, 3.1, 4.2, [
    "median over 5 folds",
    "* npi-sam is anytime: at 60 min it hit its budget (3,600 s) and returned its best model",
    "rosame arms stop when the training loss plateaus, at most 2,000 epochs",
    "pi-sam: one pass over the data",
], size=13)

# L3a. original vs 64x64 examples
s_img = new_slide("image arms: original size vs 64x64, per domain")
s_img.shapes.add_picture(IMG + "resize_examples.png", Inches(0.3), Inches(0.72), width=Inches(9.4))
note(s_img, 0.21, 4.95, 9.6, "one frame per domain; bottom row = each frame after the ICAPS-26 preparation (bilinear 64x64 square), enlarged without smoothing. depot and gripper's labels become unreadable; hanoi is squeezed sideways", size=10)

# L3. image arms
s_l3 = new_slide("large corpus: image arms (rosame-I 26), 10 traces")
text(s_l3, 0.21, 0.8, 9.6, 1.6, [
    "now at 64x64 with batch 128, exactly as the authors' code prepares the frames (their TraceResize)",
    (1, "250 runs (5 sizes x 5 folds x 2 arms); sizes 10-100 complete, 500 running, 2,000 queued; ETA ~21-22 Dec"),
    (1, "size 10: 10-22 min per run without MILP (npuzzle 92), 57-115 min with MILP; all 5,000 epochs"),
    "original image size, 5,000 epochs: sizes 10 and 50 done; size 100 on hold until the 64x64 runs finish",
], size=14)
legend(s_l3, 0.21, 2.45, [("npi-sam", NPI), ("rosame-I", RSI), ("rosame-I+MILP", RSIM)], size=16)
table(s_l3, 0.25, 2.95, 7.2, [
    ["10 traces", "rosame-I: original → 64x64", "rosame-I+MILP: original → 64x64", "npi-sam"],
    ["blocksworld", "0.35 → 1.00 (every fold)", "1.00 → 1.00", "1.00"],
    ["depot", "0.87 → 0.72", "0.86 → 0.95", "0.99"],
    ["gripper", "0.23 → 0.40", "0.16 → 0.16", "1.00"],
    ["hanoi", "1.00 → 1.00", "1.00 → 1.00", "1.00"],
    ["npuzzle", "0.60 → 0.80", "1.00 → running", "1.00"],
], [1.3, 2.25, 2.65, 1.0], size=11, row_h=0.3, color_cols={3: NPI}, bold_cols=(3,))
text(s_l3, 7.6, 2.95, 2.3, 2.3, [
    "without MILP, folds swing between all and nothing",
    "at 64x64 depot and gripper's text labels are unreadable",
    "gripper +MILP at 64x64 loses (at-robby ?r) in pick and drop",
], size=12)

def image_size_slide(n, lines, rows, notes):
    sl = new_slide(f"large corpus: image arms (rosame-I 26), {n} traces")
    text(sl, 0.21, 0.8, 9.6, 1.4, lines, size=14)
    legend(sl, 0.21, 2.25, [("npi-sam", NPI), ("rosame-I", RSI), ("rosame-I+MILP", RSIM)], size=16)
    table(sl, 0.25, 2.75, 7.2, [[f"{n} traces", "rosame-I: original → 64x64", "rosame-I+MILP: original → 64x64", "npi-sam"], *rows],
          [1.3, 2.25, 2.65, 1.0], size=11, row_h=0.3, color_cols={3: NPI}, bold_cols=(3,))
    note(sl, 0.21, 4.65, 7.3, "share of test problems solved, mean over 5 folds unless marked; 64x64 runs all 5,000 epochs", size=10)
    text(sl, 7.6, 2.75, 2.3, 2.6, notes, size=12)
    return sl


s_l50 = image_size_slide(50, [
    "64x64, batch 128: complete (all 5 folds of every domain and arm)",
    (1, "minutes per run: 13-26 without MILP (npuzzle 98), 62-123 with MILP (npuzzle 343)"),
    "original size, 5,000 epochs: 4 runs still pending (depot x2, gripper, hanoi)",
], [
    ["blocksworld", "1.00 → 1.00", "1.00 → 1.00", "1.00"],
    ["depot", "0.83 (4 folds) → 0.88", "1.00 (4 folds) → 1.00", "0.77"],
    ["gripper", "1.00 (4 folds) → 1.00", "1.00 → 0.16", "1.00"],
    ["hanoi", "1.00 → 1.00", "1.00 (4 folds) → 1.00", "1.00"],
    ["npuzzle", "1.00 → 1.00", "1.00 → 1.00", "1.00"],
], [
    "both arms solve nearly everything at 50 traces, at either size",
    "gripper +MILP at 64x64: pick and drop lose (at-robby ?r) in every fold and size, so plans fail",
])

s_l100 = image_size_slide(100, [
    "64x64, batch 128: complete; depot +MILP fold 4 resumed from its checkpoint after a node failure",
    (1, "minutes per run: 21-35 without MILP (npuzzle 109), 66-129 with MILP (npuzzle 274)"),
    "original size: only depot without MILP done (1.00); the rest on hold until the 64x64 runs finish",
], [
    ["blocksworld", "— → 1.00", "— → 1.00", "1.00"],
    ["depot", "1.00 → 1.00", "— → 1.00", "0.88"],
    ["gripper", "— → 1.00", "— → 0.16", "1.00"],
    ["hanoi", "— → 1.00", "— → 1.00", "1.00"],
    ["npuzzle", "— → 1.00", "— → 1.00", "1.00"],
], [
    "at 64x64 every domain-arm pair solves 1.00, except gripper +MILP (0.16)",
    "depot: 64x64 image arms 1.00, npi-sam 0.88",
])

# P64. full 64x64 results on the large corpus
import json as _json
SUMM = _json.load(open(IMG + "px64_summary.json"))
SIZES64 = [10, 50, 100, 500, 2000]
DOMS64 = ["blocksworld", "depot", "gripper", "hanoi", "npuzzle"]
ARMS64 = [("npi-sam (vlm)", "NPI-SAM"), ("rosame-I", "ROSAME-I 26"), ("rosame-I+MILP", "ROSAME-I+MILP 26")]
def v64(d, arm, n, m, budget="5000ep", fmt="{:.2f}"):
    x = SUMM.get(f"{d}|{arm}|{budget}|{n}", {}).get(m)
    return fmt.format(x[0]) if x else "—"

s_g1 = new_slide("large corpus, image arms at 64x64: solving ratio")
text(s_g1, 0.21, 0.8, 9.6, 1.3, [
    "both image arms solve 1.00 from 50 traces up in blocksworld, depot, hanoi and npuzzle; depot beats npi-sam from 100 traces up (1.00 vs 0.88-0.95)",
    "gripper +MILP stays at 0.16 until 2,000 traces (pick and drop lose (at-robby ?r))",
    "all 250 runs trained the full 5,000 epochs; batch 128, frames as in the ICAPS-26 code",
], size=13)
legend(s_g1, 0.21, 2.15, [("npi-sam (vlm arm)", NPI), ("rosame-I", RSI), ("rosame-I+MILP", RSIM)], size=16)
s_g1.shapes.add_picture(IMG + "px64_solving.png", Inches(0.17), Inches(2.65), width=Inches(9.67))
note(s_g1, 0.21, 4.35, 9.6, "share of test problems solved vs training traces; dotted = mean, band = min-max of 5 folds", size=10)

s_g2 = new_slide("large corpus, image arms at 64x64: predictive applicability")
legend(s_g2, 0.21, 0.72, [("npi-sam (vlm arm)", NPI), ("rosame-I", RSI), ("rosame-I+MILP", RSIM)], size=14)
note(s_g2, 0.21, 1.1, 9.6, "precision: actions the model says apply that really apply", size=11)
s_g2.shapes.add_picture(IMG + "px64_app_precision.png", Inches(0.17), Inches(1.4), width=Inches(9.67))
note(s_g2, 0.21, 3.1, 9.6, "recall: actions that really apply that the model also allows", size=11)
s_g2.shapes.add_picture(IMG + "px64_app_recall.png", Inches(0.17), Inches(3.4), width=Inches(9.67))
note(s_g2, 0.21, 5.08, 9.6, "image arms never block a real action (recall 1.00) but over-allow at 10 traces; npi-sam is safe (precision 1.00) and under-allows in depot and gripper", size=10)

QWEN_TOK_PER_S = 437.0   # first pass on one 48 GB RTX 6000 Ada: 5.85 M completion tokens in 13,380 s
QWEN_TOK_PER_IMG = {"blocksworld": 1008, "depot": 1804, "gripper": 1316, "hanoi": 2395, "npuzzle": 3990}
TRAIN_IMG = _json.load(open(IMG + "train_images.json"))
TRAIN_RATES = _json.load(open(IMG + "train_rates.json"))

def mean64(d, arm, n, m, budget="5000ep"):
    x = SUMM.get(f"{d}|{arm}|{budget}|{n}", {}).get(m)
    return x[0] if x else None

def best_cells(first_row, arms, metric, lower_better, fmt):
    """Yellow cells: per domain block and size, every arm tied with the best displayed value."""
    fills = set()
    for b, d in enumerate(DOMS64):
        for j, n in enumerate(SIZES64):
            shown = [fmt(mean64(d, key, n, metric)) if mean64(d, key, n, metric) is not None else None for _, key in arms]
            vals = [float(v) for v in shown if v is not None]
            if not vals:
                continue
            best = min(vals) if lower_better else max(vals)
            for i, v in enumerate(shown):
                if v is not None and float(v) == best:
                    fills.add((first_row + b * len(arms) + i, 2 + j))
    return fills

f2 = lambda v: f"{v:.2f}"
rows = [["domain", "arm", *[f"{n:,}" for n in SIZES64]]]
for d in DOMS64:
    for i, (lab, key) in enumerate(ARMS64):
        rows.append([d if i == 0 else "", lab, *[v64(d, key, n, "solving_ratio") for n in SIZES64]])
s_t1 = new_slide("large corpus, image arms at 64x64: solving ratio (table)")
table(s_t1, 0.25, 0.75, 9.5, rows, [1.45, 1.75, 1.26, 1.26, 1.26, 1.26, 1.26], size=10, row_h=0.27,
      fills=best_cells(1, ARMS64, "solving_ratio", False, f2))
note(s_t1, 0.21, 5.15, 9.6, "share of test problems solved, mean over 5 folds (yellow = best per domain and size, higher is better); image arms after 5,000 epochs, npi-sam on the qwen trajectories of the same corpora", size=10)

rows = [["domain", "arm", *[f"{n:,}" for n in SIZES64]]]
for d in DOMS64:
    for i, (lab, key) in enumerate(ARMS64):
        rows.append([d if i == 0 else "", lab, *[v64(d, key, n, "false_plans_ratio") + " / " + v64(d, key, n, "unsolvable_ratio") for n in SIZES64]])
s_t2 = new_slide("large corpus, 64x64: false plans / no plan (table)")
table(s_t2, 0.25, 0.75, 9.5, rows, [1.45, 1.75, 1.26, 1.26, 1.26, 1.26, 1.26], size=9, row_h=0.27,
      fills=best_cells(1, ARMS64, "false_plans_ratio", True, f2))
note(s_t2, 0.21, 5.15, 9.6, "false plans / no plan found: share of test problems where the model's plan fails in reality / where it finds none (mean over 5 folds); yellow = lowest false-plans ratio per domain and size", size=10)

def minutes(v):
    return f"{v / 60:.1f}" if v < 600 else f"{v / 60:.0f}"
rows = [["domain", "arm", *[f"{n:,}" for n in SIZES64]]]
for d in DOMS64:
    for i, (lab, key) in enumerate(ARMS64):
        rows.append([d if i == 0 else "", lab, *[minutes(mean64(d, key, n, "learning_time_seconds")) for n in SIZES64]])
s_t3 = new_slide("large corpus, 64x64: training time, 3,600 s snapshot")
table(s_t3, 0.25, 0.72, 6.2, rows, [1.25, 1.45, 0.7, 0.7, 0.7, 0.7, 0.7], size=8, row_h=0.19,
      fills=best_cells(1, ARMS64, "learning_time_seconds", True, minutes))
note(s_t3, 0.21, 3.78, 6.3, "minutes per run, mean of 5 folds; yellow = fastest; npi-sam's budget is 60 min", size=9)
qrows = [["qwen translation", *[f"{n:,}" for n in SIZES64]]]
for d in DOMS64:
    cells = []
    for n in SIZES64:
        sec = TRAIN_IMG[f"{d}|{n}"]["distinct"] * QWEN_TOK_PER_IMG[d] / QWEN_TOK_PER_S
        cells.append(f"{sec / 60:.0f} min" if sec < 5400 else f"{sec / 3600:.1f} h")
    qrows.append([d, *cells])
table(s_t3, 0.25, 4.12, 6.2, qrows, [2.7, 0.7, 0.7, 0.7, 0.7, 0.7], size=8, row_h=0.19)
note(s_t3, 6.55, 4.12, 3.3, "qwen time to turn a training set into vlm trajectories, one 48 GB card: distinct classified images in the set x qwen's measured tokens per image of that domain / 437 tokens/s. each distinct image is classified once; endpoint frames are not classified", size=9)
snap = [["where the 3,600 s snapshot differs", "3,600 s", "5,000 ep"]]
for d in DOMS64:
    for lab, key in ARMS64[1:]:
        for n in SIZES64:
            a, b = v64(d, key, n, "solving_ratio", budget="3600s"), v64(d, key, n, "solving_ratio")
            if a != b:
                snap.append([f"{d}, {lab}, {n:,} traces", a, b])
table(s_t3, 6.55, 0.72, 3.3, snap, [2.0, 0.65, 0.65], size=9, row_h=0.3)
note(s_t3, 6.55, 0.72 + 0.42 * len(snap) + 0.15, 3.3, "everywhere else the model at 3,600 s already solves as much as after 5,000 epochs", size=10)

rrows = [["domain", "rate", *[f"{n:,}" for n in SIZES64]]]
for d in DOMS64:
    rrows.append([d, "mask", *[f"{100 * TRAIN_RATES[f'{d}|{n}']['mask']:.3f}%" for n in SIZES64]])
    rrows.append(["", "flip", *[f"{100 * TRAIN_RATES[f'{d}|{n}']['flip']:.3f}%" for n in SIZES64]])
s_t4 = new_slide("large corpus: qwen mask/flip rates on each training set")
table(s_t4, 0.25, 0.75, 9.5, rrows, [1.6, 1.0, 1.38, 1.38, 1.38, 1.38, 1.38], size=10, row_h=0.3)
note(s_t4, 0.21, 4.2, 9.6, "realised rates on the training trajectories each fold actually used, against ground truth, on the frames qwen classified (endpoints are given as ground truth); mean over 5 folds", size=10)
note(s_t4, 0.21, 4.6, 9.6, "the rates hardly change with the training size: depot ~3.1% flips, hanoi ~0.85%, blocksworld ~0.44%, gripper and npuzzle below 0.1%", size=10)

NPI_RATES = _json.load(open(IMG + "npisam_rates_summary.json"))
nrows = [["domain", "trajectories", *[f"{n:,}" for n in SIZES64]]]
for d in DOMS64:
    for i, (lab, pre) in enumerate([("qwen (before repair)", "before"), ("after MILP repair", "after")]):
        nrows.append([d if i == 0 else "", lab, *[f"{100 * NPI_RATES[f'{d}|{n}'][pre + '_mask']:.3f}% / {100 * NPI_RATES[f'{d}|{n}'][pre + '_flip']:.3f}%" for n in SIZES64]])
s_t5 = new_slide("large corpus: npi-sam's learner input, mask / flip")
table(s_t5, 0.25, 0.75, 9.5, nrows, [1.35, 1.9, 1.25, 1.25, 1.25, 1.25, 1.25], size=9, row_h=0.28)
text(s_t5, 0.21, 3.95, 9.6, 1.4, [
    "npi-sam's final model is learned by pi-sam from the best round's repaired subset only: 4 trajectories (m=4), at every training size",
    "the repair removes every flip in blocksworld, gripper, hanoi and npuzzle; depot keeps 0.3-1.1% of atoms flipped",
    "mask / flip against ground truth on the frames qwen classified (endpoints excluded), 4 trajectories x 5 folds pooled",
], size=12)

# N. next steps
s_n = new_slide("next steps")
text(s_n, 0.21, 0.8, 9.6, 4.6, [
    [("finish the 64x64 image runs ", True, None), ("(500 and 2,000 traces, ETA ~21-22 Dec), then compare with the original-size runs fold by fold", False, None)],
    [("a noisier vlm: gemma 4-E4B ", True, None), ("(flips 1-12% on the pre-check): small corpus done, large corpus next, to see how vlm noise moves each arm", False, None)],
    [("gemma 4-12B ", True, None), ("as clean as qwen with its own sampling settings; confirming npuzzle with a longer context first", False, None)],
    [("depot ", True, None), ("the one domain every arm finds hard: systematic misreading of clear; look at the frames and the prompt", False, None)],
], size=16)

# ---------------------------------------------------------------- order
new = [s_rates, s_a, s_b, s_c, s_d, s_dep, s_l1, s_l2, s_img, s_l3, s_l50, s_l100, s_g1, s_g2, s_t1, s_t2, s_t3, s_t4, s_t5, s_n]
order = [orig[0], orig[1], orig[2], orig[9], s_rates, *orig[3:8], s_a, s_b, s_c, s_d, s_dep, s_l1, s_l2, s_img, s_l3, s_l50, s_l100, s_g1, s_g2, s_t1, s_t2, s_t3, s_t4, s_t5, s_n]
sld = prs.slides._sldIdLst
ids = {s.slide_id: el for el in sld for s in prs.slides if int(el.get("id")) == s.slide_id}
els = [next(el for el in sld if int(el.get("id")) == s.slide_id) for s in order]
dropped = [el for el in sld if el not in els]  # orig[8], the outdated "large corpus" slide
for el in list(sld):
    sld.remove(el)
for el in els:
    sld.append(el)
for el in dropped:
    prs.part.drop_rel(el.get(qn("r:id")))
prs.save(OUT)
print("saved", OUT, "slides:", len(els), "dropped:", len(dropped))
