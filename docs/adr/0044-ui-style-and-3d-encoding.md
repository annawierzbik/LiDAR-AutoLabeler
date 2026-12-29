# 0044 UI style and the encoding of the 3D view

Status: **proposed** (user request of 2026-12-29: direction points 1-5 accepted, with the additions
on status encoding, hints, button text and print size). Branch `ui-polish`. Not merged into `main`
until the user accepts the before and after screenshots in `docs/screenshots/`.

## Context
The annotation page is used for hours at a desktop and is dense. Before this change:
* colour encoded the **status** of a box (orange proposal, green accepted, cyan edited, magenta
  manual, violet interpolated, dark red rejected), and the class showed only in the label text;
* hints (ADR 0041) were coloured by class, in blue, yellow and turquoise;
* the frame strip marked "to review" in the same orange as proposals;
* the lines were 1 px (WebGL `LineBasicMaterial`), so a box was hard to see on a screenshot
  printed 16 cm wide;
* some contrasts were low: muted text on raised controls 4.8:1, button border on the panel 1.3:1,
  the "no boxes" mark on the strip 1.2:1;
* the pages loaded a web font, Schibsted Grotesk (vendored).

Constraints of the request, which take precedence over the ui-ux-pro-max skill's suggestions:
no CDN, no external fonts (system font only), no framework.

## Decision

### 1. Style and tokens
* One dark working theme, `web/static/theme.css`, linked by every page and holding the shared tokens:
  * background `#0F172A` (not pure black), panels `#1E293B`, controls `#283548`;
  * dividers `#334155`, control borders `#64748B` (3.1:1 on the panel, 3.8:1 on the background);
  * text `#E2E8F0` (14.5:1), muted text `#94A3B8` (7.0:1 on the background, 5.7:1 on panels).
* Green `#22C55E` is used only for accept and reviewed; red `#EF4444` only for reject and errors.
  Solid green and red buttons carry dark text `#0F172A` (7.8:1 and 4.7:1); white on `#22C55E`
  would fail. The track variants are outlined.
* Type: the system stack `system-ui, "Segoe UI", ...` and `ui-monospace, Consolas, ...`, with
  tabular numerals.
  * The annotation page has a 14 px base and nothing below 12 px.
  * Controls are at least 32 px high (WCAG 2.2 target size, at least 24 px).
* Focus is a 2 px ring. Transitions last 150 ms; none under `prefers-reduced-motion`.
* The Schibsted Grotesk files are removed from `web/static/vendor/`.

### 2. 3D view: colour = class, line style = status
* **Class colours** form a fixed palette with no green, red, amber or yellow:
  * Car `#67E8F9` (cyan), Pedestrian `#EC4899` (pink), Cyclist `#9F67FF` (violet), any other
    class `#B0B0B0` (grey).
  * Revision before the merge (user remarks of 2026-12-29): the first palette had Cyclist
    `#A5B4FC`, a light blue next to the cyan Car (ΔE 9.3 in deuteranopia). A violet Cyclist cannot
    sit next to a magenta Pedestrian (protanopia removes the red and both turn violet-blue), so
    Pedestrian moved from magenta `#D946EF` to pink. Yellow was the best separated free hue but
    reads like the amber hint, so it was ruled out. The other-class grey went from `#CBD5E1` to
    `#B0B0B0`: the old one was 3.9 from Car in protanopia.
  * Check (OKLab ΔE×100, simulated with the Machado 2009 matrices, severity 1), smallest pairwise
    distance over normal / deutan / protan / tritan: 9.2 between classes (Pedestrian - other class,
    deutan; Car - Cyclist is at least 26.9), 13.3 from any class to the hint amber, 11.5 from any
    box colour to the point colours. Every pair is at least 15.7 in all three of normal, deutan and
    protan, except Pedestrian - other class (9.2 deutan) and Car - other class (11.8 deutan).
    `docs/screenshots/after/palette_cvd.png` shows the palette normal, in deuteranopia and in
    protanopia.
  * Every class colour has at least 4.9:1 contrast on the background.
  * The class name is also in every label, so class is never shown by colour alone.
* **Status** is shown by the line, in the class colour:

  | status | line |
  |---|---|
  | pending (proposal) | dashed, 0.70 m dash / 0.40 m gap |
  | interpolated | dots, 0.16 / 0.24 m |
  | accepted, edited, manual | solid |
  | rejected (shown only with "show rejected") | thin (1.5 px), 35 % opacity, label struck through |

* Normal line width is 3 CSS px. The lines are drawn with three.js `LineSegments2` /
  `LineMaterial`:
  * widths are in pixels;
  * dashes are in metres, built on the box's real dimensions, so a dash does not stretch with the box;
  * a box narrower than 1.6 m (the smaller of length and width) gets proportionally shorter dashes,
    down to 0.4 times, so a pedestrian's 0.6 m edge still shows the pattern. The first lengths
    (0.45 / 0.30 m and 0.12 / 0.18 m at 2.5 px) were not recognisable at the default zoom.
* **Selection:** a thicker line (4 px) in the same colour and dash pattern, on a light outline
  (`#F8FAFC`, 6.5 px). The label of the selected box is inverted.
* **Hints** (ADR 0041) are amber `#F59E0B` dashed columns for every class; amber appears in no class
  palette. The suggested class is in the label, and the label's colour bar is dashed. The selected
  hint gets the light outline and the ground ring.
* **Points** are coloured by height on a muted, dark ramp: `#3E4E66` (slate blue, ground) to
  `#3F5D5A` (grey teal) to `#6E664F` (grey sand, above 1 m), 2.1-3.1:1 on the background. The
  first version used neutral slate (no height colour); the blue to yellow ramp before it competed
  with the boxes. Low saturation and lightness below every box colour keep the boxes on top.
* **Legend:** in the bottom-left corner of the view, with two columns ("Colour: class",
  "Line: status").
  * It also shows the hint and the selection.
  * Its samples are drawn like the 3D lines.
  * It can be hidden with the "Legend" switch; the choice is kept in localStorage.
* The same line samples replace the status dots in the counts, the box list and the inspector. In
  the list, the square in front of a box is its class colour.

### 3. Frame strip
* "To review" is light diagonal hatching, readable without colour, so it no longer clashes with
  amber.
* "Reviewed" is solid green; "no boxes" is the panel colour with an outlined swatch in the key.

### 4. Home and admin pages
* A top bar on its own strip in the panel colour (`.topbar` in `theme.css`), with the app name,
  the user and Log out. The page content sits below it. The admin page has the same bar.
* Home is split in two columns:
  * left, "Open a sequence": the mode, the detector and the sequence list with the Open buttons;
  * right: "Upload a sequence" and "Register a server folder" (admins only).
* Mode and detector are chosen on cards with native radio buttons, so the arrow keys work. They
  replace the two selects, which overlapped at laptop widths.
  * Each detector card shows the name, the description and a "default" badge.
  * Name and description on the card are short plain-language texts kept in `home.html` per registry
    id (e.g. "PointPillars - OpenPCDet weights, trained on all of KITTI"), without internal
    references (experiment ids, ADR numbers, training-split names). The registry and the API are
    unchanged; an id without a text shows the registry's name and description.
  * An unavailable model is a disabled card with its reason; an unknown status gets a note.
  * The e2e and smoke tests and the screenshot script select by `input[name=mode]` and
    `input[name=model]`.
* The decorative LiDAR-rings picture on home is removed; the two-column layout has no room for it.
* Login uses the same tokens; its layout is unchanged.
* On admin, the "confirm" text was amber and is now the error red.

### 5. Print size
* `scripts/capture_screenshots.py` uses a 1280 × 800 viewport at device scale 2.5, which gives
  3200 px. At 16 cm width:
  * the 14 px legend text is about 6.5 pt;
  * a 3 px line is about 0.4 mm.
* The before and after sets in `docs/screenshots/` were both taken this way, on the same session
  state: frame 2 and frame 3 of KITTI 0012 in assisted mode.

## Vendored code
`three-0.160.0/examples/jsm/lines/{LineSegments2,LineSegmentsGeometry,LineMaterial}.js` come
unchanged from the npm package `three@0.160.0`, the release of the files already vendored (MIT).
They are served from `/static/vendor/`; there is no CDN.

## Consequences
* Nothing changed in detection, tracking, interpolation, export, evaluation, the API or the
  session format. Only `web/static`, the tests that drive or check the pages
  (`tests/test_web/test_static.py`, the home-page selectors in `tests/e2e` and `tests/smoke`) and
  the screenshot script changed.
* Annotators used to the old colours have to relearn the encoding. The legend is on by default for
  that reason.
* Screenshots taken before this ADR (e.g. in the thesis drafts) show the old encoding.
