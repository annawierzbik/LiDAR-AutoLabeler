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
* **Class colours** form a fixed palette with no green, red or amber:
  * Car `#67E8F9`, Pedestrian `#D946EF`, Cyclist `#A5B4FC`, any other class `#CBD5E1`.
  * Check (OKLab ΔE×100, simulated with the Machado 2009 matrices, severity 1): the smallest pairwise
    distance, normal / protan / deutan / tritan, is 9.3 between classes, 11.6 to the hint amber and
    11.4 to the point colours.
  * Every colour has at least 5:1 contrast on the background.
  * The class name is also in every label, so class is never shown by colour alone.
* **Status** is shown by the line, in the class colour:

  | status | line |
  |---|---|
  | pending (proposal) | dashed, 0.45 m dash / 0.30 m gap |
  | interpolated | short dashes, 0.12 / 0.18 m |
  | accepted, edited, manual | solid |
  | rejected (shown only with "show rejected") | thin (1.5 px), 35 % opacity, label struck through |

* Normal line width is 2.5 CSS px. The lines are drawn with three.js `LineSegments2` /
  `LineMaterial`:
  * widths are in pixels;
  * dashes are in metres, built on the box's real dimensions, so a dash does not stretch with the box.
* **Selection:** a thicker line (3.5 px) in the same colour and dash pattern, on a light outline
  (`#F8FAFC`, 5.5 px). The label of the selected box is inverted.
* **Hints** (ADR 0041) are amber `#F59E0B` dashed columns for every class; amber appears in no class
  palette. The suggested class is in the label, and the label's colour bar is dashed. The selected
  hint gets the light outline and the ground ring.
* **Points** are neutral slate by height (`#7A8BA3` low to `#C3CDDB` high) instead of the blue to
  yellow ramp, so class colours and amber stand out.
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
  * a 2.5 px line is about 0.3 mm.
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
