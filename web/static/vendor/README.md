# Vendored front-end assets

Served by the web app under `/static/vendor/`, so the pages work without internet access.

| Asset | Version | Source | License |
|---|---|---|---|
| `three-0.160.0/build/three.module.js`, `three-0.160.0/examples/jsm/controls/OrbitControls.js`, `three-0.160.0/examples/jsm/lines/{LineSegments2,LineSegmentsGeometry,LineMaterial}.js` | three.js 0.160.0 (r160), the version the page used from jsDelivr | `https://cdn.jsdelivr.net/npm/three@0.160.0/` | MIT, `three-0.160.0/LICENSE` |

The three `lines/` modules (wide and dashed box edges, docs/adr/0044) were taken unchanged from the npm package `three@0.160.0` (`npm pack three@0.160.0`), the same release as the other three.js files.
The pages use the system font stack (`theme.css`); no web font is vendored.
