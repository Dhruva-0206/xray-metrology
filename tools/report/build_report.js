// Builds docs/report/xray_solder_bridge_report.docx from the text below and the committed figures.
// Every number here comes from a committed study report or results table; see Appendix A.
// Run: npm install && node build_report.js   (from tools/report)
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType,
  AlignmentType, HeadingLevel, BorderStyle, ShadingType, PageBreak, Footer, PageNumber,
  NumberFormat, TableOfContents, LevelFormat, ExternalHyperlink, VerticalAlign, TabStopType,
} = require("docx");

const ROOT = path.resolve(__dirname, "..", "..");
const FIG = path.join(ROOT, "docs", "figures");
const OUT = path.join(ROOT, "docs", "report", "xray_solder_bridge_report.docx");

const SERIF = "Georgia", SANS = "Arial";
const INK = "1F2328", NAVY = "10263D", SLATE = "475E74", RULE = "BBCBD7", SHADE = "EEF2F5";
const WIDTH = 9360; // US Letter with 1 inch margins

// ---------- inline markup: **bold**, *italic*, [[url|text]] ----------
function runs(text, base = {}) {
  const out = [];
  const re = /\*\*(.+?)\*\*|\*(.+?)\*|\[\[(.+?)\|(.+?)\]\]/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    if (m[1]) out.push(new TextRun({ ...base, text: m[1], bold: true }));
    else if (m[2]) out.push(new TextRun({ ...base, text: m[2], italics: true }));
    else out.push(new ExternalHyperlink({ link: m[3], children: [new TextRun({ text: m[4], style: "Hyperlink", ...base })] }));
    last = re.lastIndex;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out;
}

const body = [];
const P = (t, o = {}) => body.push(new Paragraph({ children: runs(t), ...o }));
const H1 = (t, first = false) => body.push(new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: !first, children: [new TextRun(t)] }));
const H2 = (t) => body.push(new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] }));
const H3 = (t) => body.push(new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun(t)] }));
const B = (items, ref = "bullets") => items.forEach((t) => body.push(new Paragraph({ numbering: { reference: ref, level: 0 }, children: runs(t) })));
const N = (items, ref) => B(items, ref);
const EQ = (t) => body.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 160 }, children: [new TextRun({ text: t, italics: true })] }));

let figNo = 0, tabNo = 0;
function FIGURE(file, widthIn, caption) {
  const buf = fs.readFileSync(path.join(FIG, file));
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  const px = widthIn * 96;
  figNo += 1;
  body.push(new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 160, after: 60 },
    children: [new ImageRun({ type: "png", data: buf, transformation: { width: px, height: Math.round(px * h / w) },
      altText: { title: `Figure ${figNo}`, description: caption, name: file } })] }));
  body.push(new Paragraph({ style: "Caption", children: runs(`**Figure ${figNo}.** ${caption}`) }));
}

const border = { style: BorderStyle.SINGLE, size: 4, color: RULE };
const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
function TABLE(caption, header, rows, rel, align) {
  tabNo += 1;
  body.push(new Paragraph({ style: "Caption", keepNext: true, spacing: { before: 200, after: 80 }, children: runs(`**Table ${tabNo}.** ${caption}`) }));
  const total = rel.reduce((a, b) => a + b, 0);
  const widths = rel.map((r) => Math.floor(WIDTH * r / total));
  widths[widths.length - 1] += WIDTH - widths.reduce((a, b) => a + b, 0);
  const cell = (t, i, head, last) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA },
    verticalAlign: VerticalAlign.CENTER,
    shading: head ? { fill: SHADE, type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 50, bottom: 50, left: 90, right: 90 },
    borders: { top: head ? border : none, bottom: head || last ? border : { style: BorderStyle.SINGLE, size: 2, color: "E3E9EE" }, left: none, right: none },
    children: [new Paragraph({ spacing: { before: 0, after: 0, line: 240 },
      alignment: (align[i] === "r") ? AlignmentType.RIGHT : AlignmentType.LEFT,
      children: runs(t, { font: SANS, size: 17, bold: head ? true : undefined }) })],
  });
  body.push(new Table({
    width: { size: WIDTH, type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, cantSplit: true, children: header.map((t, i) => cell(t, i, true, false)) }),
      ...rows.map((r, j) => new TableRow({ cantSplit: true, children: r.map((t, i) => cell(t, i, false, j === rows.length - 1)) }))],
  }));
  body.push(new Paragraph({ spacing: { before: 0, after: 120 }, children: [] }));
}

// =====================================================================
// FRONT MATTER
// =====================================================================
const title = [
  new Paragraph({ spacing: { before: 2400, after: 0 }, children: [] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 }, children: [new TextRun({ text: "Reading Connectivity in Sparse-View", font: SERIF, size: 44, bold: true, color: NAVY }), new TextRun({ text: "X-ray Inspection of Solder Bridges", break: 1, font: SERIF, size: 44, bold: true, color: NAVY })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 960 }, children: [new TextRun({ text: "Simulation studies of acquisition, equal-material controls and the gap to the ideal observer", font: SERIF, size: 26, italics: true, color: SLATE })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 80 }, children: [new TextRun({ text: "Dhruva Chakrabarty", font: SERIF, size: 28 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 80 }, children: [new TextRun({ text: "Independent undergraduate research", font: SERIF, size: 22, color: SLATE })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 1600 }, children: [new TextRun({ text: "Computational imaging and hardware assurance", font: SERIF, size: 22, color: SLATE })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 80 }, children: [new TextRun({ text: "Research report · December 2026", font: SERIF, size: 22 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 80 }, children: [new ExternalHyperlink({ link: "https://github.com/Dhruva-0206/xray-metrology", children: [new TextRun({ text: "github.com/Dhruva-0206/xray-metrology", style: "Hyperlink", size: 20 })] })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, children: [new ExternalHyperlink({ link: "https://xray-metrology-demo.vercel.app/", children: [new TextRun({ text: "xray-metrology-demo.vercel.app", style: "Hyperlink", size: 20 })] })] }),
];

const front = [];
const FP = (t, o = {}) => front.push(new Paragraph({ children: runs(t), ...o }));
front.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("Abstract")] }));
FP("A thin solder bridge between neighbouring joints is a short circuit. A hairline crack through a joint neck is the opposite failure: the joint looks connected when it is not. With only a few X-ray projections, both are hard to see, and an automated inspector must decide whether to release a part, flag it, or buy another view. This report asks, in simulation, whether such a detector reads connectivity or only where solder sits, and how close it comes to the information the measurements actually carry.");
FP("A two-dimensional sparse-view CT simulator generated matched joint pairs: open, bridged, and broken in several ways, every break keeping exactly the bridge's amount of solder. Each confirmatory study committed its protocol before generating data and its models and cutoffs before generating test scenes, and scored its test set once. An exact Poisson ideal observer bounds how well any detector could separate a bridge from its matched break.");
FP("The project's acquisition-policy detector did not read connectivity. When a bridge was cut and its material kept beside the opening, it still called a connection in 644 of 960 cases. Most of the apparent benefit of extra views came from the decision threshold rather than the measurements. The ideal observer showed that the 15 existing views carried far more bridge-versus-break information than the detectors used, and that the denoising network discarded part of it.");
FP("A patch classifier reading the raw and enhanced reconstructions, trained on varied break shapes with randomised scanner physics, was then tested on break shapes it never saw under nine scanner conditions. It called **25.2 percentage points fewer** of them bridges than the locked earlier detector, **[−27.2, −23.2]**, at unchanged sensitivity. Follow-up studies found that evenly spaced extra views help this classifier while views aimed at the joint do not, and that in a three-dimensional cone-beam simulation a learned classifier ranks 96.3% of held-out pairs correctly against 99.6% for the ideal observer.");
FP("All bridge and break labels are simulated. Real FICS and SegPCBX scans were used only for localization and measurement-stability studies. Electrical continuity on manufactured boards was not tested.");
front.push(new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: true, children: [new TextRun("Contents")] }));
front.push(new TableOfContents("Contents", { hyperlink: true, headingStyleRange: "1-2" }));
front.push(new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: true, children: [new TextRun("Note on scope")] }));
FP("This is an independent undergraduate project. It is not affiliated with, reviewed or endorsed by the University of Florida or by the providers of the datasets it uses. The FICS and SegPCBX images are not redistributed. All quantitative claims about bridges and breaks refer to simulated data, and every result is conditional on the simulator described in Chapter 3.");
FP("The report is a synthesis. Each chapter summarises one or more study reports in the repository, which hold the full tables, run identifiers and reproduction commands. Appendix A maps every chapter to its source record. Percentages are rounded half up to one decimal; changes between methods are in percentage points.");

// =====================================================================
// 1 INTRODUCTION
// =====================================================================
H1("1  Introduction", true);
H2("1.1  The inspection problem");
P("Ball-grid arrays and other dense packages hide their solder joints beneath the component, so X-ray imaging is the standard way to inspect them. Two failures matter here. A *bridge* is unwanted solder joining two neighbouring joints, which shorts them. An *interruption* is a crack or void that severs a joint neck, which can leave a connection that looks intact. A bridge must be caught; an interrupted neck must not be mistaken for a bridge or for a sound connection.");
P("Computed tomography resolves both in principle, but a full scan takes hundreds of projections. In-line inspection favours few views, and with few views the reconstruction is noisy and streaked. Learned enhancement makes the image cleaner, but it can also remove a thin feature or invent one. The question is not only whether a detector is accurate on average, but what it actually responds to, and whether the measurements contain information it ignores.");
H2("1.2  Research questions");
N([
  "**When is another projection worth acquiring?** Compare fixed and sequential scanning policies by missed bridges, false alarms and views used.",
  "**Does the detector read connectivity?** Break a bridge while keeping its material in place, and see whether the call changes.",
  "**Where is the missing information lost?** Compare the detector with an exact ideal observer on the same measurements.",
  "**Can a detector recover it, and does that survive new break shapes and different scanners?**",
  "**Do extra views help once the detector reads connectivity, and does it matter where they point?**",
  "**Does the gap between information and use carry over to three dimensions?**",
], "rq");
H2("1.3  Summary of findings");
B([
  "A fixed 15-view scan was competitive with adaptive scanning; the cost comparison was inconclusive. A follow-up showed that most of the apparent value of extra views was a threshold effect worth about ten times any angle or photon effect.",
  "The acquisition-policy detector judged where material sat, not whether it connected. A cut neck with its material kept nearby raised false alarms by 55.3 points over an ordinary open pair.",
  "The 15 views carried far more bridge-versus-break information than the detectors used. The denoising network discarded part of it; the raw reconstruction kept it.",
  "A patch classifier trained on varied breaks with randomised physics called 25.2 points fewer unseen break shapes bridges than the locked earlier detector, pooled over nine scanner conditions, at unchanged sensitivity. Each condition needed its own calibration.",
  "With that classifier, five evenly spaced extra views helped; five views aimed at the joint gave no net gain, and five repeats of one view hurt. The ideal observer barely separated the four acquisitions.",
  "In a 3D cone-beam simulation, a learned classifier kept 0.93 of the ideal observer's advantage on unseen break shapes, against 0.79 in 2D, with a gap of 3.3 points.",
]);
H2("1.4  What this report does not claim");
P("No detector here was tested on manufactured boards with known bridges or cracks, so nothing in this report is a physical detection rate. The simulators are idealised: monochromatic or effective-spectrum physics, known joint positions, and no circuit-board background. Held-out break families test generalisation to new simulated geometry, not to real defects. The methodological components (filtered backprojection, convolutional classifiers, boosted trees, likelihood-ratio observers) are standard. The contribution is a sequence of controlled, paired, prespecified comparisons.");
H2("1.5  Organisation");
P("Chapter 2 reviews related work. Chapter 3 describes the simulator, the detectors, the ideal observer and the evaluation protocol shared by every study. Chapters 4 to 8 follow the research in order: acquisition policy, the connectivity diagnosis, the recovery of connectivity evidence, targeted views and the 3D check. Chapter 9 reports the physical image studies, Chapter 10 discusses the evidence as a whole, and Chapter 11 concludes.");

// =====================================================================
// 2 BACKGROUND
// =====================================================================
H1("2  Background and related work");
H2("2.1  Sparse-view reconstruction");
P("Filtered backprojection inverts the Radon transform by ramp-filtering each projection and smearing it back across the image [1]. With few views, the inversion is underdetermined and streaks appear between the sampled angles. Its cone-beam analogue, the Feldkamp–Davis–Kress algorithm, is exact only in the plane of the source orbit and approximate away from it [2]. Learned post-processing can suppress streaks, but a network that is rewarded for clean images can also remove or invent fine structure that the measurements do not support [10, 11]. Both effects matter for a feature as small as a bridge neck.");
H2("2.2  Task-based evaluation and the ideal observer");
P("Image quality for a decision is best judged by performance on that decision rather than by pixel fidelity [3]. When both hypotheses are fully specified, the likelihood ratio of the raw data is the optimal test, and its error rate bounds every other detector working from the same measurements. This *signal-known-exactly* observer is not a practical inspector: it is told the exact shapes it must choose between. It answers a narrower question that is central to this report: is a failure caused by missing information or by unused information? Denoising has been shown to discard information needed for binary detection tasks in medical imaging [10].");
H2("2.3  Adaptive acquisition and stopping");
P("Choosing projection angles for a specific defect-detection task under a view budget has prior work in industrial CT [5], as do sequential angle selection with stopping rules [6] and joint allocation of angles and dose [7]. The acquisition studies in Chapter 4 therefore use a physics-based heuristic controller as a comparator rather than claiming a new selection method. Their contribution is a paired comparison of inspection decisions and cost on shared noisy measurements.");
H2("2.4  Solder-joint inspection");
P("Bridge detection on production BGA X-ray images has been reported with a staged detection framework [8], and few-shot segmentation of interconnects under varying acquisition strategies has been evaluated on C4 bumps and microbumps [9]. Whether opposing interfaces can be resolved at all has been studied in simulated industrial CT [12], and probability-of-detection analysis has been adapted to simulated X-ray inspection [13]. This project differs in two ways: it isolates connectivity from material amount with equal-material controls, and it compares every detector against an ideal-observer bound on the same measurements.");
H2("2.5  Position of this work");
P("The methodological novelty is low. Each component has precedent. What the studies add is a repeatable, task-level comparison: matched open, bridged and broken versions of the same joint pair; common noisy views shared across methods; locked comparators; an ideal-observer reference; and a strict order of protocol, lock and single scoring. The empirical findings are conditional on this simulator family. A search of web-indexed literature, summarised in the repository's novelty notes, did not find a prior study with this exact design, but that search was narrative rather than systematic.");

// =====================================================================
// 3 FRAMEWORK
// =====================================================================
H1("3  Simulation and evaluation framework");
P("Every study shares one simulator family and one evaluation discipline. This chapter describes both. Study-specific changes are noted in the chapter that uses them.");
H2("3.1  Scenes");
P("A scene is a 2D cross-section through a pair of curved solder joints, with nearby pads and a trace. The geometry is drawn on an 8× sub-pixel lattice and averaged to a 128 × 128 attenuation image. Each geometry yields an *open* version and a *bridged* twin that share every other parameter, so the two differ only by the connection. Bridge width runs from 0.5 to 5 pixels; separation, orientation, blur and photon count vary across scenes.");
P("A *shifted* domain changes several things at once: a larger range of orientations, different joint shapes and rectangular neighbouring pads. It is used as a test of robustness, never for training except where stated.");
FIGURE("inspection.png", 6.5, "A simulated joint pair with a three-pixel bridge, its 15 projections, the filtered backprojection and a close-up of the reconstructed gap. All panels come from the same simulated case.");
H2("3.2  Forward model and reconstruction");
P("The 2D forward model rotates the image and integrates attenuation along parallel rays. Line integrals become transmissions, receive detector blur and are drawn as Poisson counts at 2,000 or 20,000 incident photons per detector bin per view. A scan starts with 15 projections 12° apart over a half-turn. Reconstruction is ramp-filtered backprojection, followed by a residual convolutional network that was trained once on 15-view reconstructions and then frozen for every later study.");
P("Later studies add variation to the physics: an independently written ray-driven projector, fan-beam geometry reconstructed with the parallel pipeline, an effective polychromatic spectrum with beam hardening, scatter and detector crosstalk, and error in the assumed joint centres.");
H2("3.3  Matched equal-material variants");
P("Adding a bridge also adds attenuating material, so a detector could learn that *more material between the joints means bridge*. To break that shortcut, later studies generate several versions of each joint pair that hold the total amount of solder fixed:");
B([
  "**Open** and **bridge**: the original twins.",
  "**Central cut**: a band is removed through the middle of the bridge, and exactly the removed material is put back beside the remaining neck.",
  "**Flank deposit**: the bridge's material is added to the joint surfaces away from the neck, leaving the pair open.",
  "**Shaved bridge**: material is removed from the flanks of a bridged pair, keeping the neck intact.",
  "**Varied interruptions** (from Chapter 6): random cuts with offset, tilt, curvature, width and an optional second cut.",
  "**Held-out families**, never used in training: *staircase cracks* (two offset runs joined by a step) and *void chains* (overlapping round voids threaded on a hairline, like aligned porosity).",
]);
P("Every interruption is checked to sever the joints on the sub-pixel lattice, and every connected variant is checked to keep a path. These are labels about simulated geometry, not about electrical continuity, and a severed lattice need not stay visibly severed after reconstruction.");
H2("3.4  Detectors");
P("Three generations of detector appear in this report.");
B([
  "**V3 detector.** A gradient-boosted classifier on 26 features: the fitted gap shape, image preference, projection-count evidence against 12 candidate shapes, and scanner settings. Its operating threshold was locked on separate calibration scenes.",
  "**Combined neck detector.** The same architecture with 21 added features (a strongest-continuous-path score through the gap, and count evidence against interrupted-neck templates) and hard-negative training on central cuts, 47 features in all.",
  "**Patch classifier.** A four-layer convolutional network that reads 33 × 81 patches sampled between the two known joint centres from the raw filtered backprojection and the enhanced image, with a photon-level channel. Three seeds are averaged.",
]);
H2("3.5  The ideal observer");
P("For a matched pair of hypotheses, for example a bridge and its own central cut, the noiseless expected counts under each hypothesis are known exactly. The log-likelihood ratio of the observed Poisson counts is then the optimal statistic for telling them apart. Performance is summarised as within-pair two-alternative forced choice: the share of pairs in which a method scores the bridge above its matched break, with ties counted half. Comparing a detector with the ideal on the same pairs separates two kinds of failure:");
EQ("fraction of the ideal's advantage kept = (detector 2AFC − 0.5) / (ideal 2AFC − 0.5)");
P("A fraction near 1 means the detector uses almost everything the measurements offer; a low fraction with a high ideal means the information is present but unused.");
H2("3.6  The evaluation protocol");
P("Every confirmatory study followed the same order, recorded in Git history:");
N([
  "Commit the protocol and code, including endpoints, comparators and success criteria, before any study scene exists.",
  "Generate training and calibration scenes from fresh random keys. Train, choose each operating cutoff, and write a lock file holding model and cutoff digests. Commit the lock.",
  "Only then generate test scenes from separate keys, and score them once.",
  "Retire every key used. A scene whose random geometry fails a validity check (for example, a cut that does not sever) is replaced by an outcome-blind rule that derives a new key, and every replacement is logged.",
], "protocol");
P("Development work used separate throwaway keys and is reported as development only. Where an implementation change was needed after a protocol commit, the change and its reason are recorded in the study report.");
H2("3.7  Operating points and statistics");
P("Unless stated otherwise, each method uses the highest score cutoff that keeps 80% of connected pairs on its calibration scenes, so methods are compared at matched sensitivity. Confidence intervals are paired percentile bootstrap intervals [4] from 5,000 draws of whole scenes within each domain or condition, with domains weighted equally. Resampling whole scenes keeps all variants and flux levels of a geometry together, since they are not independent.");

// =====================================================================
// 4 ACQUISITION
// =====================================================================
H1("4  When is another projection worth acquiring?");
P("The first question was practical. Given a suspected bridge, should the inspector stop at 15 views or buy more? Three studies address it: a frozen acquisition holdout (V3), an equal-photon comparison and a threshold-only comparison.");
H2("4.1  Design of the V3 holdout");
P("A physics-based controller forecast how differently an open and a connected joint would appear at each unused angle, read the angle with the largest predicted separation, and updated its weights over plausible shapes. The classifier could stop at 15, 16, 17, 18, 20 or 25 views. Controls included uniform gap splitting, random angles and a static ranking. All policies shared the same noisy measurement for a given case and angle.");
P("A development sweep compared 33 policies over 210 combinations of prevalence, miss penalty and acquisition price, and its selection rule chose the initial 15-view scan. The rule, model hashes and protocol were recorded before the holdout was generated: 400 nominal and 400 shifted geometries, each with open and connected twins at both photon levels, 3,200 cases in total. The primary endpoint was the cost difference between 15 views and adaptive 95% stopping, with cost defined as:");
EQ("L = (5 · misses + false alarms) / cases + 0.01 · (mean views − 15)");
P("The weights are assumptions, not measured costs. The two domains and both classes receive equal weight.");
H2("4.2  Results");
TABLE("V3 holdout. Each row has 800 connected and 800 open cases.",
  ["Domain", "Policy", "Mean views", "Misses", "False alarms", "Sensitivity", "Specificity"],
  [["Nominal", "**Fixed 15**", "15.00", "115", "125", "85.6%", "84.4%"],
   ["Nominal", "Adaptive 95%", "19.76", "125", "124", "84.4%", "84.5%"],
   ["Nominal", "Adaptive 25", "25.00", "125", "124", "84.4%", "84.5%"],
   ["Shifted", "**Fixed 15**", "15.00", "221", "79", "72.4%", "90.1%"],
   ["Shifted", "Adaptive 95%", "19.52", "186", "123", "76.8%", "84.6%"],
   ["Shifted", "Adaptive 25", "25.00", "185", "127", "76.9%", "84.1%"]],
  [1.1, 1.4, 1, 0.9, 1.1, 1.1, 1.1], "llrrrrr");
P("The pooled cost difference was **−0.0208** per case, with a paired 95% interval of **[−0.0553, +0.0140]**. The interval includes zero, so the primary comparison was inconclusive. The fixed scan used 40% fewer views than a 25-view scan. Under shift, adaptive stopping caught 35 more bridges and raised 44 more false alarms. The fixed detector found only 47 of 160 shifted half-pixel bridges, even though its ROC AUC was 0.918, which shows how a ranking metric can hide failures at the operating threshold.");
FIGURE("holdout.png", 6.5, "Sensitivity by bridge width for nominal and shifted cases, and the paired cost difference. Negative cost values favour the fixed scan. The pooled interval spans zero.");
H2("4.3  Equal photons");
P("An improvement from 25 views over 15 could come from better angles or simply from more photons. A second study held the expected photon budget fixed. Starting from the same 15 views, it compared ten new adaptively chosen angles with ten repeated exposures of existing angles, on 320 fresh geometries (1,280 paired cases). Adaptive minus repeat was **+0.0008** per case, **[−0.038, +0.038]**: no evidence that choosing angles beat buying the same photons again.");
H2("4.4  Threshold only");
P("A third study asked whether a recalibrated threshold could replace extra measurements. The locked V3 cutoff targeted at most 12.5% false alarms; a cutoff fitted to the stated 5:1 miss cost on separate calibration scenes sits much lower. With that recalibration, the original 15-view detector had **lower** loss than 25 adaptive views given the same recalibration: **−0.032 [−0.056, −0.008]**. Moving the 15-view cutoff alone reduced loss by 0.31 per case, about ten times any acquisition effect, and cut missed bridges across both domains from 349 to 50. The price was specificity: 49.4% nominal and 66.0% shifted. That trade suits a screening step followed by review, not an automatic final call.");
H2("4.5  What these studies show");
P("Within this simulator, extra views bought little that a better-placed threshold could not buy for free. But these results say nothing about whether the detector reads connectivity. A detector that responds to the amount of material near the neck would behave the same way. Chapter 5 tests that directly.");

// =====================================================================
// 5 CONNECTIVITY DIAGNOSIS
// =====================================================================
H1("5  Does the detector read connectivity?");
H2("5.1  Equal-material controls");
P("The locked V3 detector and thresholds were applied, unchanged, to 480 fresh geometries with the five equal-material variants of Section 3.3 at two photon levels: 4,800 scans, 960 per variant. Bridge, central cut and flank deposit carry exactly the same integrated attenuation; so do open and shaved. If the detector read connectivity, the cut and flank should both look open.");
FIGURE("controls.png", 6.5, "The five equal-material variants of one simulated geometry, and the share of each called a bridge. Rates summarise 960 cases per variant.");
TABLE("Positive calls by variant. A positive call on an open, cut or flank case is a false alarm.",
  ["Variant", "Connected", "Called a bridge", "Rate [95% interval]"],
  [["Open", "No", "113 / 960", "11.8% [9.3, 14.3]"],
   ["Bridge", "Yes", "741 / 960", "77.2% [73.8, 80.5]"],
   ["**Central cut**", "No", "**644 / 960**", "**67.1% [63.3, 70.8]**"],
   ["Flank deposit", "No", "116 / 960", "12.1% [9.6, 14.7]"],
   ["Shaved bridge", "Yes", "740 / 960", "77.1% [73.5, 80.4]"]],
  [1.6, 1, 1.3, 1.8], "llrr");
P("The central cut raised false alarms by **55.3 points [51.2, 59.5]** over an ordinary open pair. Moving the same material onto the flanks left the false-alarm rate at 12.1%, close to the open pair's 11.8%. Total material cannot explain this pattern: the detector responded to material *at the neck*, whether or not it connected. Of 960 matched bridge and cut pairs, only 138 received the correct pair of calls.");
H2("5.2  Was the information there?");
P("After seeing this failure, a post hoc analysis computed an upper bound on the error of an ideal observer given the two exact noise-free alternatives, bridge and cut. For 498 of the 960 pairs the bound was at most 5%. On that subset the detector made 428 errors in 996 calls (43.0%). Lack of measurement signal could not explain most of the failures. This analysis was added after scoring and does not replace the primary endpoint.");
H2("5.3  A first repair: path features and hard negatives");
P("Two changes targeted the failure. A path-strength feature measures the strongest continuous route through the reconstructed gap, which is only as strong as its weakest pixel, and new count features compare the measurements with templates of interrupted necks. Separately, hard-negative training added central cuts to the training set. Four boosted models separated the two changes, on fresh development keys with the V3 holdout closed.");
P("With thresholds locked on calibration scenes, the combined model flagged **293 of 640** central cuts against **380** for the recalibrated V3 detector, a paired reduction of 13.6 points [9.1, 18.3]. Sensitivity rose from 70.9% to 75.9%, but false alarms on ordinary open pairs rose from 6.6% to 11.1%.");
FIGURE("neck.png", 6.5, "Central-cut false alarms at equal observed sensitivity (left, descriptive) and at locked calibration thresholds (right). Only the right panel measures how the operating point transfers.");
H2("5.4  Transfer to unfamiliar interruptions");
P("The saved models and cutoffs were then applied, with no retraining, to 300 new geometries with four unseen slit shapes (offset, oblique, wavy and double), 4,800 interrupted cases in the primary endpoint.");
FIGURE("unseen.png", 6.5, "Four unseen slit geometries and a centred reference, with false-alarm rates for the recalibrated V3 detector and the combined model. Parent gaps were limited to 1.5–6.5 pixels so the slits fit between the joints.");
TABLE("Locked detectors on unseen interruption shapes.",
  ["Locked detector", "False alarms on unseen cuts", "Sensitivity", "Intact ranked above cut"],
  [["Original V3 cutoff", "74.8%", "80.8%", "67.6%"],
   ["Recalibrated V3 (primary comparator)", "71.2%", "77.3%", "67.6%"],
   ["Hard negatives only", "66.0%", "75.3%", "71.4%"],
   ["New features and hard negatives", "67.3%", "74.7%", "73.3%"]],
  [2.4, 1.6, 1.1, 1.5], "lrrr");
P("The combined model reduced false alarms by 3.9 points [1.4, 6.2] but lost 2.6 points of sensitivity [0.1, 5.1], and two in three unseen cuts were still called bridges. Engineered features and one family of hard negatives had not taught the detector to recognise a break.");

// =====================================================================
// 6 RECOVERY
// =====================================================================
H1("6  Recovering connectivity evidence from the measurements");
H2("6.1  Where the information was lost");
P("Development pilots applied the ideal observer to bridge-versus-cut pairs. With the 15 existing views, the ideal observer's error averaged about 22% at 2,000 photons and 9% at 20,000. The locked detector made about 45% errors on the same pairs. Ten optimally placed extra angles would lower the ideal's error only to about 15% and 5%. The bottleneck was the detector, not the data.");
P("A channel ablation located part of the loss: a classifier given only the enhanced CNN image lost slit evidence that the raw filtered backprojection kept. The denoising network, trained to produce clean images, smoothed away the evidence that distinguishes a cut from a bridge.");
H2("6.2  A patch classifier on aligned reconstructions");
P("The new method (Section 3.4) samples both the raw and the enhanced reconstruction on a 33 × 81 grid aligned with the two known joint centres, so the neck always sits in the same place in its input. It is trained on the five matched controls, so that material amount and placement carry no label information, and only connectivity does.");
P("A first confirmatory study trained it on the central cut alone. On fresh central-cut scenes it more than halved nominal false alarms, from 52.5% to **24.5%**, at unchanged sensitivity, and the gain held against a refit of the combined detector on the same training data. Its prespecified primary endpoint, on four new slit shapes, was not met: −3.1 points [−6.5, +0.4]. The representation worked; the training set was too narrow.");
H2("6.3  Confirmatory study: unseen break shapes under nine scanner conditions");
P("The final 2D study widened training in two directions. Training scenes used varied interruptions (random offset, tilt, curvature, width and a second cut), and each was simulated with a random projector (the study projector, an independent ray-driven projector, or a fan beam), a random effective spectrum with scatter and crosstalk in half of the scenes, and up to 0.7 pixels of error in the assumed joint centres. The classifier trained on 3,000 such scenes.");
P("Testing used the two held-out families (staircase cracks and void chains) under nine conditions, two of them deliberately outside the training range: a closer fan-beam source and stronger hardening and scatter. Each condition had its own calibration and test scenes, 150 test scenes each. The comparator was the combined detector from Chapter 5, locked and unchanged. The success criterion required a pooled reduction in held-out shapes called bridges with an interval below zero, and no meaningful loss of sensitivity.");
FIGURE("report_conditions.png", 5.4, "Held-out break shapes called bridges under each condition, at each method's own calibration cutoff. Conditions marked with an asterisk lie outside the training range. Pooled values give each condition equal weight.");
TABLE("Confirmatory result by condition. Changes are new classifier minus locked combined detector, in points.",
  ["Condition", "New", "Locked", "Change [95% interval]", "Sensitivity change"],
  [["Standard", "23.3%", "46.3%", "−23.0 [−29.3, −16.7]", "+3.8"],
   ["Shifted geometry", "35.0%", "60.0%", "−25.0 [−31.4, −18.3]", "+0.5"],
   ["Independent projector", "23.8%", "49.7%", "−25.9 [−32.2, −19.5]", "+5.7"],
   ["Fan beam", "22.3%", "54.8%", "−32.4 [−38.9, −25.7]", "+0.5"],
   ["Fan beam, close source (out of range)", "19.3%", "59.4%", "−40.2 [−45.8, −34.2]", "−5.0"],
   ["Hardening and scatter", "37.3%", "60.4%", "−23.2 [−29.2, −16.8]", "+3.2"],
   ["Strong hardening and scatter (out of range)", "65.6%", "73.9%", "−8.3 [−12.8, −3.8]", "+2.0"],
   ["Centre error 0.5 px", "28.6%", "53.5%", "−24.9 [−31.3, −18.5]", "+2.5"],
   ["Fan, physics and centre error", "33.7%", "57.3%", "−23.7 [−29.8, −17.4]", "−3.2"],
   ["**Pooled**", "**32.1%**", "**57.3%**", "**−25.2 [−27.2, −23.2]**", "**+1.1 [−0.4, +2.6]**"]],
  [3.0, 0.9, 0.9, 1.9, 1.5], "lrrrr");
P("**The success criterion was met.** Pooled over nine conditions, the new classifier called 25.2 points fewer held-out break shapes bridges, at unchanged sensitivity. The reduction was significant under every condition, including both out-of-range settings. Against a refit of the 47-feature model on the same training scenes the pooled reduction was 20.3 points [18.4, 22.1], so the gain is not just more data. Open-pair false alarms rose slightly, by 1.6 points [0.4, 2.9].");
H3("Secondary findings");
B([
  "**Strong physics shrank the gain.** Under the strongest hardening and scatter every method degraded, including the ideal observer, whose within-pair accuracy fell from 0.97 to 0.92. The new classifier still called 8.3 points fewer held-out breaks bridges.",
  "**Calibration does not transfer.** Applying the standard-condition cutoff everywhere moved sensitivity by up to 25 points under strong physics. The comparison is only fair at matched sensitivity, and each scanner needs its own calibration scenes.",
  "**Most of the gain is consistency, not ranking.** Within-pair ranking was similar for the two methods (0.87 against 0.86 on held-out shapes under the standard condition, with the ideal at 0.97). The new classifier's advantage is that its scores mean the same thing across scenes, so one threshold separates bridges from breaks.",
]);
P("The last point leaves a gap: under the standard condition the classifier ranked 86.8% of held-out pairs correctly against 96.7% for the ideal, a gap of 9.9 points, keeping 0.79 of the ideal's advantage over chance. Chapter 8 returns to this number.");

// =====================================================================
// 7 ANGLES
// =====================================================================
H1("7  Do extra views help the new classifier?");
P("The acquisition studies of Chapter 4 used a detector that read placement. With a classifier that reads connectivity, extra views might matter more. This study compared four acquisitions at the same scenes and breaks, each with its own Poisson draws and its own classifier trained on 1,500 scenes reconstructed from that acquisition:");
TABLE("Acquisition arms.",
  ["Arm", "Projections", "Exposures"],
  [["base15", "The study's 15 uniform views", "15"],
   ["uniform20", "20 uniform views, 9° apart", "20"],
   ["targeted20", "The 15 views plus 5 at −12°, −6°, 0°, +6° and +12° from the joint axis", "20"],
   ["repeat20", "The 15 views plus 5 repeats of the existing view nearest the axis", "20"]],
  [1.1, 4.4, 1], "llr");
P("The aimed offsets were fixed from an earlier pilot before any scene for this study existed. The primary contrast compared aimed and repeated views, because at equal dose the only difference between them is angle.");
FIGURE("report_angles.png", 5.8, "Held-out break shapes called bridges in each arm (left) and the ideal observer's within-pair accuracy on the same pairs (right), pooled over 200 nominal and 200 shifted test scenes.");
P("The primary criterion was met: aimed views called **12.1 points fewer** held-out shapes bridges than repeated views, **[−14.5, −9.7]**, at unchanged sensitivity. But the other arms show why. Repeating a view made the classifier worse than the 15-view baseline (+12.6 points [+10.0, +15.2]). Aimed views gave no net gain over the baseline (+0.5 [−1.8, +2.8]) and cost 3.0 points of sensitivity. Five evenly spaced extra views helped most: **−6.8 [−9.2, −4.4]**, with no sensitivity change.");
P("The ideal observer ranked 96.6% to 97.3% of held-out pairs correctly in every arm. Five extra exposures added little information about these breaks, wherever they pointed. The large differences between arms are differences in how well each classifier could use its data. A plausible explanation, not tested here, is that both filtered backprojection and the fixed CNN assume evenly spaced angles; clustering or repeating views makes the sampling uneven and adds streaks. For practice, the study supports adding evenly spaced views, and not aiming extra views at the joint with this pipeline.");

// =====================================================================
// 8 CONE BEAM
// =====================================================================
H1("8  A three-dimensional cone-beam check");
H2("8.1  Question");
P("Real boards are three-dimensional, and a crack can run out of the plane of any slice. The 2D studies left a gap of 9.9 points between the classifier and the ideal observer. Does that gap grow, shrink or vanish in 3D?");
H2("8.2  Design");
B([
  "**Volumes.** 64³ voxels, supersampled 3× along each axis. Two superellipsoid joints are joined by a rectangular neck tilted up to ±15° out of the orbit plane. Eight versions share the same solder volume: open, bridge, shaved bridge, central cut, two random cut families, and the held-out staircase and void-chain families. Severing is checked with 26-connectivity.",
  "**Acquisition.** 15 cone-beam views over a full circular orbit at 2,000 and 20,000 photons per bin, reconstructed with the Feldkamp–Davis–Kress algorithm and sampled on a patch aligned to the joint centres.",
  "**Domains.** Mid-plane pairs lie within 2 voxels of the orbit plane; off-plane pairs lie 10 to 14 voxels away, where cone-beam sampling is incomplete. 300 test scenes each.",
  "**Detectors.** A 3D classifier (two convolution blocks with a position-aware linear read-out, three seeds) trained on 1,200 scenes of controls, central cuts and the two random families; and a placement baseline, the mean reconstructed density in the neck core.",
]);
P("During development, a 3D network with global pooling never left the base rate. It was replaced by the position-aware read-out before the protocol was committed, and the protocol records the change. The primary endpoint was the within-pair gap between the ideal observer and the classifier on held-out families: the classifier leaves information unused if the interval lies above zero, and the gap is smaller than in 2D if the upper limit lies below 9.9.");
H2("8.3  Results");
FIGURE("report_cone.png", 6.2, "Within-pair accuracy on held-out break families in 3D for the placement baseline, the 3D classifier and the ideal observer.");
TABLE("3D results on held-out break shapes. Intervals are paired whole-scene bootstrap intervals.",
  ["Held-out shapes", "Pooled", "Mid-plane", "Off-plane"],
  [["Ideal observer, pairs ranked correctly", "99.6% [99.3, 99.8]", "99.8%", "99.4%"],
   ["Classifier, pairs ranked correctly", "96.3% [95.5, 97.1]", "96.5%", "96.1%"],
   ["**Gap (primary)**", "**3.3 [2.5, 4.1]**", "3.3 [2.2, 4.5]", "3.3 [2.2, 4.6]"],
   ["Fraction of the ideal's advantage kept", "0.93 [0.92, 0.95]", "0.93", "0.93"],
   ["Held-out breaks called bridges", "6.4%", "5.7%", "7.2%"],
   ["Connected sensitivity", "81.1%", "83.7%", "78.5%"]],
  [2.6, 1.6, 1.1, 1.1], "lrrr");
P("**Both parts of the criterion were met.** The gap of 3.3 points is above zero, so the 3D classifier leaves measurable information unused, and it is well below the 2D gap of 9.9. The placement baseline left a gap of 9.0 points and called 92.8% of held-out breaks bridges, against 6.4% for the classifier, which also had 3.1 points higher sensitivity [0.1, 6.3]. Off-plane joints cost the ideal observer almost nothing (99.4% against 99.8%) and cost the classifier about five points of sensitivity at the shared cutoff.");
H2("8.4  Cautions");
P("The 2D and 3D simulators differ in more than dimension: volume size, neck cross-section, reconstruction and classifier design all change. The 3D task is also easier, since the ideal observer is near its ceiling and even the placement baseline keeps 0.82 of the ideal's advantage, more than the 2D classifier did. The fraction of the ideal's advantage adjusts for the ceiling but cannot remove that difference. The comparison shows that the gap need not grow in 3D; it does not isolate why it is smaller. Finally, 64³ volumes are coarse: some random training cuts are hairline slits a few voxels wide, and those left larger gaps (8.5 and 10.1 points) than the held-out families.");

// =====================================================================
// 9 PHYSICAL
// =====================================================================
H1("9  Physical X-ray studies");
P("A separate branch asked whether candidate locations and apparent gaps remain measurable on real X-ray images, from the FICS PCB [16] and SegPCBX [15] collections, as conditions change. It did not supply labels to the synthetic detectors, and it could not, since neither dataset identifies electrically confirmed bridges.");
TABLE("Physical image studies.",
  ["Study", "Evaluation", "Observation"],
  [["FICS depth stability", "12 regions across 81 reconstructed slices of one assembly", "Registered measurement coverage fell from 91.7% near the reference slice to 55.2% at offsets of 16 to 40 slices."],
   ["SegPCBX localization", "Two spatial folds over six PCB9 images, 422 solder annotations", "Intensity filtering matched 387 annotations among 595 proposals: 91.7% recall, F1 0.761."],
   ["SegPCBX metrology", "618 annotated neighbour edges", "On the 531 edges measured by both methods, intensity filtering and the disk baseline had the same 1.608 px mean absolute error."],
   ["SegPCBX depth", "Mutual nearest locations on aligned slices", "464 of 610 eligible measurements survived a one-slice offset; 157 survived four slices away."]],
  [1.4, 2.2, 3.4], "lll");
P("SAM 3 was also evaluated with text, visual-example and negative prompts [14]. On 299 matched pairs, mask refinement changed gap error from 1.716 to 1.692 pixels. The common lesson of these studies is about reporting: an apparent improvement in measurement error often came from measuring a different, easier population. Coverage must be reported alongside conditional error. These are repeated sites on few boards, not independent physical replicates.");

// =====================================================================
// 10 DISCUSSION
// =====================================================================
H1("10  Discussion");
H2("10.1  What the evidence supports");
P("Read in order, the studies tell a consistent story within this simulator. A detector built from good engineering components and a cost-aware acquisition policy performed respectably on average, yet it did not read the property that defines a bridge. It responded to solder at the neck. The measurements themselves were not the limit: an ideal observer separated bridges from matched breaks far better than any of the early detectors, and the denoising step discarded part of the evidence. A classifier that saw the raw reconstruction, aligned to the joints and trained on matched controls whose material carried no label information, closed much of that distance, and kept it under new break shapes, new projectors, fan-beam geometry, effective beam hardening with scatter and joint-position error.");
H2("10.2  Information against use");
P("The ideal observer was the most useful single tool in the project. It turned three ambiguous results into clear ones. The early failures were failures of use, not of information (Chapter 5). Extra views added little information, so differences between acquisition arms were differences in how classifiers used data (Chapter 7). And the remaining gap could be measured in both 2D and 3D (Chapter 8). Without that reference, each of these results would have invited a different and wrong conclusion: buy more views, aim the views better, or blame the scanner.");
H2("10.3  Calibration is part of the method");
P("Two results concern thresholds rather than detectors. In Chapter 4, moving a cutoff changed decision loss ten times more than any acquisition. In Chapter 6, a cutoff carried from one scanner condition to another moved sensitivity by up to 25 points. A detector's score is only meaningful with a calibration set drawn from the scanner it runs on, and comparisons between detectors are only fair at matched operating points.");
H2("10.4  Threats to validity");
B([
  "**Simulation.** Every label is a property of simulated geometry. Real solder has voids, intermetallics and irregular shapes; real boards add copper, components and scatter. The held-out families test new simulated geometry, not real defects.",
  "**Known joint pairs.** Every detector is given the pair to inspect and, for the patch classifier, its centres. Centre error of 0.5 pixels was tested; real localization errors may be larger.",
  "**Shared simulator family.** Training and test scenes come from related generators. Independent projectors and out-of-range physics reduce but do not remove that dependence.",
  "**Development changes.** Several studies needed an implementation change after the protocol commit (a template capacity fix, a restartable lock run, a 3D read-out change before the 3D protocol). Each is recorded with its reason; none touched an endpoint or a locked model after scoring began.",
  "**Multiplicity.** Each study had one prespecified primary endpoint. Secondary contrasts are reported without adjustment and should be read as descriptive.",
  "**Internal review only.** The work has been reviewed by its author and recorded in a critical review in the repository, but it has not been independently replicated.",
]);
H2("10.5  Practical reading");
P("In simulation, three practical suggestions follow. Feed the raw reconstruction to the decision, not only an enhanced image. Train against matched breaks that hold material fixed, with varied shapes and scanner physics. Calibrate per scanner, and if more views are bought, space them evenly unless the reconstruction is built for uneven sampling. Each of these needs confirmation on physical boards with independently established ground truth before it informs a production process.");

// =====================================================================
// 11 CONCLUSION
// =====================================================================
H1("11  Conclusion and future work");
P("This project began by asking when an extra X-ray view is worth buying and ended by asking what an inspection detector actually reads. In a controlled simulator with matched, equal-material variants and an exact ideal-observer reference, the early detectors judged material placement rather than connectivity, and the information they missed was present in the 15 existing views. A patch classifier on aligned raw and enhanced reconstructions, trained on varied breaks with randomised physics, called about a quarter of unseen break shapes bridges against about a half for the locked earlier detector, at the same sensitivity, under nine scanner conditions. Evenly spaced extra views helped it; aimed ones did not. In 3D, a learned classifier came within 3.3 points of the ideal observer on unseen break shapes.");
P("The natural next steps are, in order of value:");
N([
  "Real labelled bridge and crack scans, with continuity established independently of the X-ray images.",
  "Polychromatic 3D physics with board backgrounds and finer volumes, to test hairline cracks below the current voxel size.",
  "A reconstruction that weights unevenly spaced angles correctly, to test whether aimed views then help.",
  "Automatic joint localization, so that the detector no longer receives known centres.",
], "future");

// =====================================================================
// REFERENCES
// =====================================================================
H1("References");
[
  "[1]  A. C. Kak and M. Slaney. *Principles of Computerized Tomographic Imaging.* IEEE Press, 1988.",
  "[2]  L. A. Feldkamp, L. C. Davis and J. W. Kress. Practical cone-beam algorithm. *Journal of the Optical Society of America A*, 1(6):612–619, 1984.",
  "[3]  H. H. Barrett and K. J. Myers. *Foundations of Image Science.* Wiley, 2004.",
  "[4]  B. Efron and R. J. Tibshirani. *An Introduction to the Bootstrap.* Chapman & Hall, 1993.",
  "[5]  Task-adaptive angle selection for computed tomography-based defect detection. [[https://pmc.ncbi.nlm.nih.gov/articles/PMC11433431/|pmc.ncbi.nlm.nih.gov/articles/PMC11433431]]",
  "[6]  Dynamic angle selection and stopping in sequential CT, 2025. [[https://doi.org/10.3934/ammc.2025010|doi.org/10.3934/ammc.2025010]]",
  "[7]  Joint allocation of projection angles and dose, 2026. [[https://doi.org/10.1080/27690911.2026.2705107|doi.org/10.1080/27690911.2026.2705107]]",
  "[8]  An industrial X-ray inspection framework for SMT solder bridge detection in BGA assemblies, 2026. [[https://doi.org/10.1007/s00170-026-17943-8|doi.org/10.1007/s00170-026-17943-8]]",
  "[9]  Few-shot segmentation of advanced 3D IC structures under varying X-ray acquisition strategies. ISTFA 2026. [[https://doi.org/10.31399/asm.cp.istfa2026p0018|doi.org/10.31399/asm.cp.istfa2026p0018]]",
  "[10]  Assessing the impact of deep neural network-based image denoising on binary signal detection tasks. [[https://arxiv.org/abs/2104.14037|arXiv:2104.14037]]",
  "[11]  On hallucinations in tomographic image reconstruction. [[https://arxiv.org/abs/2012.00646|arXiv:2012.00646]]",
  "[12]  Simulation-based investigation of the metrological interface structural resolution capability of X-ray computed tomography scanners. *Journal of Sensors and Sensor Systems*, 12, 2023. [[https://jsss.copernicus.org/articles/12/1/2023/|jsss.copernicus.org/articles/12/1/2023]]",
  "[13]  Probability of detection in simulated X-ray inspection. [[https://doi.org/10.1080/10589759.2022.2071892|doi.org/10.1080/10589759.2022.2071892]]",
  "[14]  SAM 3, official repository. [[https://github.com/facebookresearch/sam3|github.com/facebookresearch/sam3]]",
  "[15]  SegPCBX dataset, PhysicalDB. [[https://physicaldb.ece.ufl.edu/index.php/segpcbx-dataset/|physicaldb.ece.ufl.edu]]",
].forEach((t) => body.push(new Paragraph({ style: "Reference", children: runs(t) })));
P("The FICS PCB X-ray images [16] and SegPCBX annotations [15] were used under their providers' terms and are not redistributed.", { spacing: { before: 160 } });
body.splice(body.length - 1, 0, new Paragraph({ style: "Reference", children: runs("[16]  FICS PCB X-ray dataset, Florida Institute for Cybersecurity Research, University of Florida.") }));

// =====================================================================
// APPENDICES
// =====================================================================
H1("Appendix A  Integrity record");
P("Each row names the study report that holds the full record, the commit that recorded its protocol before any study scene existed, the commit that recorded its locked models and cutoffs before any test scene existed, and the random-key range retired afterwards. Run identifiers for every step are in each study report and the development log.");
TABLE("Confirmatory studies and their records. None means the study froze an existing detector instead of writing a new lock.",
  ["Chapter", "Study report", "Protocol", "Lock", "Retired keys"],
  [["4", "docs/final_v3.md", "47d8685", "none (selection 584fe4b)", "70000–71399"],
   ["4", "docs/photon_study.md", "960701f", "none", "110000–111159"],
   ["4", "docs/threshold_study.md", "bd06f4e", "61df318", "120000–122399"],
   ["5", "docs/material_controls.md", "f1f75fa", "none", "80000–81239"],
   ["5", "docs/neck_study.md", "fbee0fc", "neck_lock.json", "90000–93159"],
   ["5", "docs/unseen_study.md", "0e259ef", "none", "100000–101149"],
   ["6", "docs/connect_study.md", "fbe629d", "7e6928b", "130000–147149"],
   ["6", "docs/final_study.md", "436cd92", "0567e70", "150000–188149"],
   ["7", "docs/angle_study.md", "46779aa", "5812545", "190000–195199"],
   ["8", "docs/cone_study.md", "cf965a2", "e966171", "200000–203799"]],
  [0.8, 2.3, 1.1, 1.7, 1.6], "lllll");
P("The repository's results checker re-derives the published aggregates from the committed CSV tables using only the Python standard library:");
body.push(new Paragraph({ style: "Code", children: [new TextRun("python tools/check_results.py")] }));

H1("Appendix B  Reproduction");
P("Scenes are generated from fixed keys, so a rerun regenerates the same data; it is a reproduction, not a new independent test. Model weights and scene banks stay local, and a rerun is checked against the digests in each committed lock. Each study report ends with its commands. The confirmatory 2D study, for example, runs:");
[
  "python -m src.log_run src.varied_bank final_train",
  "python -m src.log_run src.varied_bank cal_<condition>",
  "python -m src.log_run src.final_score --lock",
  "python -m src.log_run src.varied_bank test_<condition>",
  "python -m src.log_run src.final_score <lock SHA-256>",
].forEach((t) => body.push(new Paragraph({ style: "Code", children: [new TextRun(t)] })));
body.push(new Paragraph({ spacing: { after: 60 }, children: [] }));
P("The recorded environment used Python 3.14.2 on Windows with CPU PyTorch. The test suite (215 tests) runs with `python -m unittest discover -s tests`. The figures in this report are regenerated by `python -m src.readme_figures` and `python -m src.report_figures`, and the report itself by `node build_report.js` in `tools/report`.".replace(/`/g, ""));

H1("Appendix C  Glossary");
[
  ["2AFC", "Two-alternative forced choice: the share of matched pairs in which a method scores the bridge above its own break, ties counted half."],
  ["Bridge", "Simulated solder joining two neighbouring joints, with a connected path on the sub-pixel lattice."],
  ["Interruption, break", "A simulated cut or chain of voids that severs a bridge while keeping its material nearby."],
  ["Held-out families", "Staircase cracks and void chains, never used in training."],
  ["FBP", "Filtered backprojection, the ramp-filtered inverse of the parallel-beam projection."],
  ["FDK", "The Feldkamp–Davis–Kress cone-beam reconstruction."],
  ["Ideal observer", "The likelihood-ratio test between two exactly known hypotheses on the raw counts, which bounds every detector on the same data."],
  ["Lock", "A committed file of model and cutoff digests written before test scenes exist."],
  ["Sensitivity", "The share of connected pairs called bridges."],
  ["Placement baseline", "A score from reconstructed density at the neck, which responds to material regardless of connectivity."],
].forEach(([a, b]) => body.push(new Paragraph({ spacing: { after: 80 }, children: [new TextRun({ text: a + ". ", bold: true }), ...runs(b)] })));

// =====================================================================
// DOCUMENT
// =====================================================================
const footer = new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], font: SERIF, size: 18, color: SLATE })] })] });
const page = { size: { width: 12240, height: 15840 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } };
const bullet = (ref, fmt, text, left = 540, hang = 300) => ({ reference: ref, levels: [{ level: 0, format: fmt, text, alignment: AlignmentType.LEFT,
  style: { paragraph: { indent: { left, hanging: hang } } } }] });

const doc = new Document({
  creator: "Dhruva Chakrabarty",
  title: "Reading Connectivity in Sparse-View X-ray Inspection of Solder Bridges",
  description: "Research report",
  features: { updateFields: true },
  styles: {
    default: { document: { run: { font: SERIF, size: 22, color: INK }, paragraph: { spacing: { after: 140, line: 288 } } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: SERIF, size: 34, bold: true, color: NAVY }, paragraph: { spacing: { before: 0, after: 280 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: SERIF, size: 26, bold: true, color: NAVY }, paragraph: { spacing: { before: 300, after: 120 }, keepNext: true, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: SERIF, size: 22, bold: true, italics: true, color: NAVY }, paragraph: { spacing: { before: 200, after: 80 }, keepNext: true, outlineLevel: 2 } },
      { id: "Caption", name: "Caption", basedOn: "Normal", next: "Normal",
        run: { font: SERIF, size: 19, color: SLATE }, paragraph: { spacing: { before: 40, after: 220, line: 260 } } },
      { id: "Reference", name: "Reference", basedOn: "Normal",
        run: { font: SERIF, size: 20 }, paragraph: { spacing: { after: 100, line: 264 }, indent: { left: 540, hanging: 540 } } },
      { id: "Code", name: "Code", basedOn: "Normal",
        run: { font: "Consolas", size: 18 }, paragraph: { spacing: { after: 40 }, indent: { left: 360 } } },
    ],
  },
  numbering: { config: [
    bullet("bullets", LevelFormat.BULLET, "•"),
    bullet("rq", LevelFormat.DECIMAL, "RQ%1.", 900, 660), bullet("protocol", LevelFormat.DECIMAL, "%1."), bullet("future", LevelFormat.DECIMAL, "%1."),
  ] },
  sections: [
    { properties: { page }, children: title },
    { properties: { page: { ...page, pageNumbers: { start: 1, formatType: NumberFormat.LOWER_ROMAN } } }, footers: { default: footer }, children: front },
    { properties: { page: { ...page, pageNumbers: { start: 1, formatType: NumberFormat.DECIMAL } } }, footers: { default: footer }, children: body },
  ],
});

fs.mkdirSync(path.dirname(OUT), { recursive: true });
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(OUT, buf); console.log("wrote", OUT, buf.length, "bytes"); });
