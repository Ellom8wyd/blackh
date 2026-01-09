# Schwarzschild Black Hole with Accretion Disk

Interactive real-time visualization of a Schwarzschild black hole with a relativistic accretion disk, implemented in WebGL2 with GPU-accelerated ray tracing.

![Black Hole Demo](https://via.placeholder.com/800x400/0a0a0f/4a9eff?text=Schwarzschild+Black+Hole+Renderer)

## Live Demo

After deployment to GitHub Pages, your demo will be available at:

```
https://<username>.github.io/<repo>/
```

## Features

- **Real-time GPU ray tracing** of photon geodesics in Schwarzschild spacetime
- **Accretion disk** with configurable geometry and Novikov-Thorne inspired emissivity
- **Relativistic effects**: gravitational redshift and Doppler beaming (individually toggleable)
- **Interactive controls**: mass, camera position, FOV, disk parameters
- **Presets** for different viewing scenarios
- **No server required**: runs entirely in the browser via GitHub Pages

---

## Table of Contents

1. [Physics Background](#physics-background)
2. [Implementation Details](#implementation-details)
3. [Code Structure](#code-structure)
4. [GitHub Pages Deployment](#github-pages-deployment)
5. [Running Locally](#running-locally)
6. [Browser Compatibility](#browser-compatibility)
7. [Extending to Kerr (Spinning) Black Holes](#extending-to-kerr-spinning-black-holes)
8. [Testing](#testing)
9. [License](#license)

---

## Physics Background

### Physical Constants (SI Units)

The simulation uses exact values for fundamental constants:

| Constant | Symbol | Value | Units |
|----------|--------|-------|-------|
| Gravitational constant | G | 6.67430 × 10⁻¹¹ | m³ kg⁻¹ s⁻² |
| Speed of light | c | 299,792,458 | m s⁻¹ |
| Solar mass | M☉ | 1.98847 × 10³⁰ | kg |

### Schwarzschild Radius

The Schwarzschild radius defines the event horizon of a non-rotating black hole:

$$r_s = \frac{2GM}{c^2}$$

For a solar-mass black hole:
- r_s(1 M☉) = **2953.3393820668784 m** ≈ **2.953 km**

For a 10 M☉ black hole:
- r_s(10 M☉) ≈ **29.53 km**

### Schwarzschild Metric

The spacetime geometry around a non-rotating, uncharged black hole is described by the Schwarzschild metric (in spherical coordinates, c = G = 1):

$$ds^2 = -\left(1 - \frac{r_s}{r}\right)dt^2 + \frac{dr^2}{1 - r_s/r} + r^2(d\theta^2 + \sin^2\theta \, d\phi^2)$$

### Photon Geodesics

For null geodesics (photon paths where ds² = 0), we have conserved quantities:

- **Energy**: $E = \left(1 - \frac{r_s}{r}\right)\frac{dt}{d\lambda}$
- **Angular momentum**: $L = r^2 \sin^2\theta \frac{d\phi}{d\lambda}$
- **Impact parameter**: $b = L/E$

The first-order ODE system for numerical integration:

```
dr/dλ = p_r
dθ/dλ = p_θ / r²
dφ/dλ = L / (r² sin²θ)

dp_r/dλ = L²(1/r³ - 3/(2r⁴)) + p_θ²/r³
dp_θ/dλ = L² cos(θ) / (r² sin³θ)
```

### RK4 Integration

We use the classical 4th-order Runge-Kutta method:

```
k₁ = h × f(tₙ, yₙ)
k₂ = h × f(tₙ + h/2, yₙ + k₁/2)
k₃ = h × f(tₙ + h/2, yₙ + k₂/2)
k₄ = h × f(tₙ + h, yₙ + k₃)
yₙ₊₁ = yₙ + (k₁ + 2k₂ + 2k₃ + k₄)/6
```

**Step size heuristic**: `Δλ = min(0.02 × r, Δλ_max) × scale`

**Rationale**: Near the black hole, spacetime curvature is large, requiring smaller steps. The coefficient 0.02 ensures ~50 steps per orbit at any radius. `Δλ_max` (default 0.5) prevents overshooting far from the hole.

---

## Accretion Disk Model

### Geometry

- **Type**: Geometrically thin disk in the equatorial plane (θ = π/2)
- **Inner radius**: r_in = ISCO = 3r_s (Innermost Stable Circular Orbit for Schwarzschild)
- **Outer radius**: r_out (configurable, default 100r_s)

### Emissivity

Local specific intensity follows a power law inspired by the Novikov-Thorne model:

$$I_{em}(r) \propto r^{-p}$$

Default p = 3, corresponding to surface flux in a thin disk where temperature T ∝ r^(-3/4).

### Relativistic Corrections

#### 1. Gravitational Redshift

$$g_{grav} = \sqrt{1 - \frac{r_s}{r}}$$

**Limitations**: This formula is exact for a static emitter at radius r. The actual disk material orbits the black hole, so this is an approximation. The true redshift includes contributions from the orbital motion (see Doppler factor).

**Range**: 0 at the horizon (r = r_s) → 1 at infinity

#### 2. Keplerian Orbital Velocity

$$v = \sqrt{\frac{GM}{r}} = c\sqrt{\frac{r_s}{2r}}$$

**Approximation**: This is the Newtonian circular orbit velocity. For r ≳ 3r_s, relativistic corrections are ≲10%. This approximation is acceptable for visualization purposes.

#### 3. Doppler Factor

$$D = \frac{1}{\gamma(1 - \vec{v} \cdot \hat{n}/c)}$$

where γ = 1/√(1 - v²/c²) is the Lorentz factor, and v⃗·n̂ is the line-of-sight velocity component.

**Sign convention**:
- v⃗·n̂ > 0 (approaching): D > 1 → **blueshift**
- v⃗·n̂ < 0 (receding): D < 1 → **redshift**

#### 4. Total Frequency Ratio

$$g_{total} = g_{grav} \times D$$

Observed frequency: ν_obs = g_total × ν_em

#### 5. Intensity Transformation

For relativistic beaming of surface brightness:

$$I_{obs} = g_{total}^3 \times I_{em}$$

The cube arises from the transformation of specific intensity (I/ν³ is Lorentz invariant).

---

## Code Structure

```
blackh/
├── index.html          # Main HTML with embedded shaders
├── styles.css          # UI styling
├── main.js             # Application logic, physics, WebGL renderer
├── shaders/
│   ├── vertex.glsl     # Vertex shader (fullscreen quad)
│   └── fragment.glsl   # Fragment shader (ray tracing)
├── tests/
│   └── test_physics.html  # Physics validation tests
├── README.md           # This documentation
├── LICENSE             # MIT License
└── deploy.sh           # Optional deployment script
```

### Code → Equations Mapping

| File | Function/Section | Physics |
|------|-----------------|---------|
| `main.js:15-22` | `CONSTANTS` | G, c, M☉ values |
| `main.js:28-30` | `schwarzschildRadius()` | r_s = 2GM/c² |
| `main.js:372-396` | `gravitationalRedshift()` | g_grav = √(1 - r_s/r) |
| `main.js:398-412` | `keplerianVelocity()` | v/c = √(r_s/(2r)) |
| `main.js:414-426` | `dopplerFactor()` | D = 1/(γ(1 - v·n/c)) |
| `shaders/fragment.glsl:68-90` | `geodesicDerivatives()` | ODE system |
| `shaders/fragment.glsl:95-130` | `rk4Step()` | RK4 integrator |
| `shaders/fragment.glsl:170-220` | `getDiskColor()` | Relativistic corrections |

---

## GitHub Pages Deployment

### Option 1: Deploy from `main` Branch (Recommended)

This repository is structured for direct deployment from the repository root.

```bash
# Clone or initialize repository
git init
git add .
git commit -m "Initial black hole accretion-disk demo"

# Push to GitHub
git branch -M main
git remote add origin https://github.com/<username>/<repo>.git
git push -u origin main
```

Then in GitHub:
1. Go to **Settings** → **Pages**
2. Under "Source", select:
   - Branch: `main`
   - Folder: `/ (root)`
3. Click **Save**

Your site will be live at: `https://<username>.github.io/<repo>/`

### Option 2: Deploy to `gh-pages` Branch

If you prefer a separate deployment branch:

```bash
# From your main branch
git checkout --orphan gh-pages

# Remove any extra files not needed for deployment
git rm -rf node_modules .gitignore  # if present

# Commit and push
git add .
git commit -m "Deploy to GitHub Pages"
git push -u origin gh-pages

# Return to main branch
git checkout main
```

### Custom Domain (Optional)

To use a custom domain:

1. Create a file named `CNAME` in the repo root:
   ```
   yourdomain.com
   ```

2. Configure DNS:
   - Add a CNAME record pointing to `<username>.github.io`
   - Or add A records for GitHub Pages IPs

### Deployment Script (Optional)

A `deploy.sh` script is provided for convenience:

```bash
./deploy.sh
```

This script will:
1. Verify git status
2. Commit any changes
3. Push to origin
4. Use `gh` CLI to enable Pages if available

---

## Running Locally

### Simple Method

Just open `index.html` in a modern browser:

```bash
# macOS
open index.html

# Linux
xdg-open index.html

# Windows
start index.html
```

### With Local Server (Recommended for Development)

```bash
# Python 3
python -m http.server 8000

# Python 2
python -m SimpleHTTPServer 8000

# Node.js (if npx available)
npx serve .

# Then open http://localhost:8000
```

---

## Browser Compatibility

### Requirements

- **WebGL2** (required for full quality)
- Modern browser: Chrome 56+, Firefox 51+, Safari 15+, Edge 79+

### WebGL2 Support Check

The application automatically checks for WebGL2 support and falls back to WebGL1 with reduced quality if necessary.

To check your browser's WebGL support:
1. Visit [https://get.webgl.org/webgl2/](https://get.webgl.org/webgl2/)
2. Or check `chrome://gpu` in Chrome

### Known Limitations

- **Mobile devices**: May have reduced performance; lower quality preset recommended
- **Safari**: WebGL2 support requires Safari 15+ (macOS Monterey / iOS 15)
- **Integrated GPUs**: May struggle with "High" or "Ultra" quality settings

---

## Extending to Kerr (Spinning) Black Holes

To extend this simulation to rotating black holes (Kerr metric), the following changes are required:

### 1. Metric Changes

Replace Schwarzschild metric with Kerr metric in Boyer-Lindquist coordinates:

$$ds^2 = -\left(1 - \frac{r_s r}{\Sigma}\right)dt^2 - \frac{2r_s r a \sin^2\theta}{\Sigma}dt\,d\phi + \frac{\Sigma}{\Delta}dr^2 + \Sigma\,d\theta^2 + \frac{A\sin^2\theta}{\Sigma}d\phi^2$$

where:
- a = J/(Mc) is the spin parameter
- Σ = r² + a²cos²θ
- Δ = r² - r_s r + a²
- A = (r² + a²)² - a²Δsin²θ

### 2. ISCO Modification

For Kerr black holes, the ISCO depends on spin:
- Prograde orbit: r_ISCO → r_s/2 as a → M (extremal)
- Retrograde orbit: r_ISCO → 4.5r_s as a → M

### 3. Geodesic Equations

The Carter constant Q becomes essential:

$$Q = p_\theta^2 + \cos^2\theta\left(a^2(1-E^2) + \frac{L^2}{\sin^2\theta}\right)$$

### 4. Frame Dragging

Add azimuthal velocity component to disk material due to frame dragging.

### References

- Bardeen, J. M., Press, W. H., & Teukolsky, S. A. (1972). "Rotating Black Holes"
- Cunningham, C. T. (1975). "The Effects of Redshifts and Focusing on the Spectrum of an Accretion Disk Around a Kerr Black Hole"

---

## Testing

Open `tests/test_physics.html` in a browser to run physics validation tests.

### Test Suite

| Test | Description | Expected |
|------|-------------|----------|
| Test A | r_s(1 M☉) calculation | 2953.3393820668784 ± 1e-6 m |
| Test B | Doppler asymmetry | approaching_intensity ≥ 1.01 × receding_intensity |
| Test C | HTTP load test | index.html accessible |

### Running Tests

```bash
# Open in browser
open tests/test_physics.html

# Or with Python server
python -m http.server 8000
# Then visit http://localhost:8000/tests/test_physics.html
```

---

## Performance Tips

1. **Start with "Medium" quality** and increase if your GPU handles it well
2. **Reduce camera distance** to see disk details without needing high step counts
3. **Disable trajectory visualization** when not debugging
4. **Use Firefox** for potentially better WebGL2 performance on some systems

---

## References

1. Schwarzschild, K. (1916). "Über das Gravitationsfeld eines Massenpunktes nach der Einsteinschen Theorie"
2. Novikov, I. D., & Thorne, K. S. (1973). "Astrophysics of Black Holes"
3. Luminet, J.-P. (1979). "Image of a Spherical Black Hole with Thin Accretion Disk"
4. Cunningham, C. T., & Bardeen, J. M. (1973). "The Optical Appearance of a Star Orbiting an Extreme Kerr Black Hole"

---

## License

MIT License - See [LICENSE](LICENSE) file for details.

---

## Author

Created with Claude (Anthropic)

For issues or contributions, please open a GitHub issue or pull request.
