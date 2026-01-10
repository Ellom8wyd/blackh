/**
 * Schwarzschild Black Hole with Accretion Disk - Main Application
 *
 * Interactive real-time renderer using WebGL2 for GPU-accelerated ray tracing.
 * Implements backward ray tracing of photon geodesics in Schwarzschild spacetime
 * with a thin accretion disk model including relativistic effects.
 *
 * @author Claude (Anthropic)
 * @license MIT
 * @see README.md for physics equations and documentation
 */

// ============================================================
// PHYSICAL CONSTANTS (SI Units)
// ============================================================
// These are the exact values used throughout the simulation.
// All calculations are performed in SI units, then converted to
// geometric units (r_s = 1) for the GPU shader.
// ============================================================

export const CONSTANTS = {
    /** Gravitational constant: 6.67430 × 10⁻¹¹ m³ kg⁻¹ s⁻² */
    G: 6.67430e-11,

    /** Speed of light: 299,792,458 m s⁻¹ (exact by definition) */
    c: 299792458,

    /** Solar mass: 1.98847 × 10³⁰ kg */
    M_sun: 1.98847e30,
};

/**
 * Calculate Schwarzschild radius: r_s = 2GM/c²
 *
 * @param {number} M - Mass in kg
 * @returns {number} Schwarzschild radius in meters
 */
export function schwarzschildRadius(M) {
    return (2 * CONSTANTS.G * M) / (CONSTANTS.c * CONSTANTS.c);
}

/**
 * Calculate ISCO (Innermost Stable Circular Orbit) for Schwarzschild
 * For a non-rotating black hole: r_ISCO = 3 r_s = 6 GM/c²
 *
 * @param {number} rs - Schwarzschild radius in meters
 * @returns {number} ISCO radius in meters
 */
export function iscoRadius(rs) {
    return 3 * rs;
}

// ============================================================
// APPLICATION STATE
// ============================================================

const state = {
    // Black hole parameters
    massSolar: 10,              // Mass in solar masses
    massKg: 10 * CONSTANTS.M_sun,
    rs: 0,                       // Schwarzschild radius (computed)
    rsKm: 0,                     // r_s in km

    // Camera parameters
    cameraDistanceRs: 100,       // Camera distance in units of r_s
    fovDegrees: 25,              // Field of view in degrees
    inclinationDegrees: 75,      // Camera inclination (0=pole, 90=equator)

    // Accretion disk parameters
    diskRinRs: 3.0,              // Inner radius in r_s (default = ISCO)
    diskRoutRs: 100,             // Outer radius in r_s
    emissivityP: 3.0,            // Emissivity power law exponent

    // Relativistic effects toggles
    gravRedshift: true,
    doppler: true,

    // Rendering parameters
    quality: 'medium',
    maxSteps: 500,
    stepScale: 1.0,
    showTrajectories: false,
    showDebug: true,

    // Runtime state
    time: 0,
    frameCount: 0,
    lastFpsTime: 0,
    fps: 0,
};

// Quality presets
const QUALITY_PRESETS = {
    low: { maxSteps: 200, stepScale: 2.0 },
    medium: { maxSteps: 500, stepScale: 1.0 },
    high: { maxSteps: 1000, stepScale: 0.5 },
    ultra: { maxSteps: 2000, stepScale: 0.25 },
};

// Scene presets
const SCENE_PRESETS = {
    demo: {
        name: 'GitHub Pages Demo',
        massSolar: 10,
        cameraDistanceRs: 100,
        fovDegrees: 25,
        inclinationDegrees: 75,
        diskRinRs: 3.0,
        diskRoutRs: 100,
        emissivityP: 3.0,
    },
    closeup: {
        name: 'Close-up Disk',
        massSolar: 10,
        cameraDistanceRs: 6,
        fovDegrees: 60,
        inclinationDegrees: 80,
        diskRinRs: 3.0,
        diskRoutRs: 50,
        emissivityP: 3.0,
    },
    distant: {
        name: 'Distant Observer',
        massSolar: 1,
        cameraDistanceRs: 1000,
        fovDegrees: 20,
        inclinationDegrees: 45,
        diskRinRs: 3.0,
        diskRoutRs: 200,
        emissivityP: 2.5,
    },
};

// ============================================================
// WEBGL RENDERER
// ============================================================

class BlackHoleRenderer {
    constructor(canvas) {
        this.canvas = canvas;
        this.gl = null;
        this.program = null;
        this.uniforms = {};
        this.vao = null;
        this.isWebGL2 = false;

        this.init();
    }

    init() {
        // Try WebGL2 first
        this.gl = this.canvas.getContext('webgl2', {
            alpha: false,
            antialias: false,
            preserveDrawingBuffer: true, // For screenshots
        });

        if (this.gl) {
            this.isWebGL2 = true;
            console.log('WebGL2 initialized');
        } else {
            // Fallback to WebGL1
            this.gl = this.canvas.getContext('webgl', {
                alpha: false,
                antialias: false,
                preserveDrawingBuffer: true,
            });

            if (!this.gl) {
                throw new Error('WebGL not supported');
            }

            console.warn('WebGL1 fallback - reduced quality');
        }

        this.setupShaders();
        this.setupGeometry();
        this.resize();

        window.addEventListener('resize', () => this.resize());
    }

    // Clean shader source: remove HTML indentation while preserving code structure
    cleanShaderSource(source) {
        const lines = source.split('\n');
        // Find minimum indentation (ignoring empty lines)
        let minIndent = Infinity;
        for (const line of lines) {
            if (line.trim().length > 0) {
                const indent = line.match(/^(\s*)/)[1].length;
                minIndent = Math.min(minIndent, indent);
            }
        }
        if (minIndent === Infinity) minIndent = 0;
        // Remove that indentation from all lines
        return lines.map(line => line.slice(minIndent)).join('\n').trim();
    }

    setupShaders() {
        const gl = this.gl;

        // Get shader sources from DOM and clean HTML indentation
        const vsSource = this.cleanShaderSource(document.getElementById('vertexShader').textContent);
        const fsSource = this.cleanShaderSource(document.getElementById('fragmentShader').textContent);

        // Compile shaders
        const vs = this.compileShader(gl.VERTEX_SHADER, vsSource);
        const fs = this.compileShader(gl.FRAGMENT_SHADER, fsSource);

        // Link program
        this.program = gl.createProgram();
        gl.attachShader(this.program, vs);
        gl.attachShader(this.program, fs);
        gl.linkProgram(this.program);

        if (!gl.getProgramParameter(this.program, gl.LINK_STATUS)) {
            const error = gl.getProgramInfoLog(this.program);
            throw new Error(`Shader link error: ${error}`);
        }

        gl.useProgram(this.program);

        // Get uniform locations
        this.uniforms = {
            u_time: gl.getUniformLocation(this.program, 'u_time'),
            u_resolution: gl.getUniformLocation(this.program, 'u_resolution'),
            u_rs: gl.getUniformLocation(this.program, 'u_rs'),
            u_cameraR: gl.getUniformLocation(this.program, 'u_cameraR'),
            u_fov: gl.getUniformLocation(this.program, 'u_fov'),
            u_inclination: gl.getUniformLocation(this.program, 'u_inclination'),
            u_diskRin: gl.getUniformLocation(this.program, 'u_diskRin'),
            u_diskRout: gl.getUniformLocation(this.program, 'u_diskRout'),
            u_emissivityP: gl.getUniformLocation(this.program, 'u_emissivityP'),
            u_gravRedshift: gl.getUniformLocation(this.program, 'u_gravRedshift'),
            u_doppler: gl.getUniformLocation(this.program, 'u_doppler'),
            u_maxSteps: gl.getUniformLocation(this.program, 'u_maxSteps'),
            u_stepScale: gl.getUniformLocation(this.program, 'u_stepScale'),
            u_showTrajectories: gl.getUniformLocation(this.program, 'u_showTrajectories'),
        };
    }

    compileShader(type, source) {
        const gl = this.gl;
        const shader = gl.createShader(type);
        gl.shaderSource(shader, source);
        gl.compileShader(shader);

        if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
            const error = gl.getShaderInfoLog(shader);
            const typeName = type === gl.VERTEX_SHADER ? 'vertex' : 'fragment';
            throw new Error(`${typeName} shader compile error: ${error}`);
        }

        return shader;
    }

    setupGeometry() {
        const gl = this.gl;

        // Full-screen quad vertices
        const vertices = new Float32Array([
            -1, -1,
             1, -1,
            -1,  1,
             1,  1,
        ]);

        // Create VAO (WebGL2) or just VBO (WebGL1)
        if (this.isWebGL2) {
            this.vao = gl.createVertexArray();
            gl.bindVertexArray(this.vao);
        }

        const vbo = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
        gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.STATIC_DRAW);

        const posLoc = gl.getAttribLocation(this.program, 'a_position');
        gl.enableVertexAttribArray(posLoc);
        gl.vertexAttribPointer(posLoc, 2, gl.FLOAT, false, 0, 0);

        if (this.isWebGL2) {
            gl.bindVertexArray(null);
        }
    }

    resize() {
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const width = this.canvas.clientWidth * dpr;
        const height = this.canvas.clientHeight * dpr;

        if (this.canvas.width !== width || this.canvas.height !== height) {
            this.canvas.width = width;
            this.canvas.height = height;
            this.gl.viewport(0, 0, width, height);
        }
    }

    render(state) {
        const gl = this.gl;

        // Set uniforms
        gl.uniform1f(this.uniforms.u_time, state.time);
        gl.uniform2f(this.uniforms.u_resolution, this.canvas.width, this.canvas.height);
        gl.uniform1f(this.uniforms.u_rs, 1.0); // Normalized to 1.0 in shader
        gl.uniform1f(this.uniforms.u_cameraR, state.cameraDistanceRs);
        gl.uniform1f(this.uniforms.u_fov, state.fovDegrees * Math.PI / 180);
        gl.uniform1f(this.uniforms.u_inclination, state.inclinationDegrees * Math.PI / 180);
        gl.uniform1f(this.uniforms.u_diskRin, state.diskRinRs);
        gl.uniform1f(this.uniforms.u_diskRout, state.diskRoutRs);
        gl.uniform1f(this.uniforms.u_emissivityP, state.emissivityP);
        gl.uniform1i(this.uniforms.u_gravRedshift, state.gravRedshift ? 1 : 0);
        gl.uniform1i(this.uniforms.u_doppler, state.doppler ? 1 : 0);
        gl.uniform1i(this.uniforms.u_maxSteps, state.maxSteps);
        gl.uniform1f(this.uniforms.u_stepScale, state.stepScale);
        gl.uniform1i(this.uniforms.u_showTrajectories, state.showTrajectories ? 1 : 0);

        // Draw
        if (this.isWebGL2) {
            gl.bindVertexArray(this.vao);
        }
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }

    screenshot() {
        return this.canvas.toDataURL('image/png');
    }
}

// ============================================================
// UI CONTROLLER
// ============================================================

class UIController {
    constructor(state, renderer) {
        this.state = state;
        this.renderer = renderer;
        this.elements = {};

        this.cacheElements();
        this.setupEventListeners();
        this.updateDisplay();
    }

    cacheElements() {
        // Sliders and inputs
        this.elements.massSlider = document.getElementById('massSlider');
        this.elements.massValue = document.getElementById('massValue');
        this.elements.distanceSlider = document.getElementById('distanceSlider');
        this.elements.distanceValue = document.getElementById('distanceValue');
        this.elements.fovSlider = document.getElementById('fovSlider');
        this.elements.fovValue = document.getElementById('fovValue');
        this.elements.inclinationSlider = document.getElementById('inclinationSlider');
        this.elements.inclinationValue = document.getElementById('inclinationValue');
        this.elements.rinInput = document.getElementById('rinInput');
        this.elements.rinValue = document.getElementById('rinValue');
        this.elements.routInput = document.getElementById('routInput');
        this.elements.routValue = document.getElementById('routValue');
        this.elements.pSlider = document.getElementById('pSlider');
        this.elements.pValue = document.getElementById('pValue');

        // Toggles
        this.elements.gravRedshiftToggle = document.getElementById('gravRedshiftToggle');
        this.elements.dopplerToggle = document.getElementById('dopplerToggle');
        this.elements.showTrajectoriesToggle = document.getElementById('showTrajectoriesToggle');
        this.elements.showDebugToggle = document.getElementById('showDebugToggle');

        // Select
        this.elements.qualitySelect = document.getElementById('qualitySelect');

        // Buttons
        this.elements.presetDemo = document.getElementById('presetDemo');
        this.elements.presetCloseup = document.getElementById('presetCloseup');
        this.elements.presetDistant = document.getElementById('presetDistant');
        this.elements.resetBtn = document.getElementById('resetBtn');
        this.elements.screenshotBtn = document.getElementById('screenshotBtn');
        this.elements.togglePanel = document.getElementById('togglePanel');

        // Display elements
        this.elements.rsDisplay = document.getElementById('rsDisplay');
        this.elements.iscoDisplay = document.getElementById('iscoDisplay');
        this.elements.cameraRDisplay = document.getElementById('cameraRDisplay');
        this.elements.fpsDisplay = document.getElementById('fpsDisplay');
        this.elements.renderStatus = document.getElementById('renderStatus');
        this.elements.debugOverlay = document.getElementById('debugOverlay');
        this.elements.controlPanel = document.getElementById('controlPanel');
    }

    setupEventListeners() {
        // Mass slider (log scale)
        this.elements.massSlider.addEventListener('input', (e) => {
            const logMass = parseFloat(e.target.value);
            this.state.massSolar = Math.pow(10, logMass);
            this.updatePhysics();
        });

        // Distance slider
        this.elements.distanceSlider.addEventListener('input', (e) => {
            this.state.cameraDistanceRs = parseFloat(e.target.value);
            this.updateDisplay();
        });

        // FOV slider
        this.elements.fovSlider.addEventListener('input', (e) => {
            this.state.fovDegrees = parseFloat(e.target.value);
            this.updateDisplay();
        });

        // Inclination slider
        this.elements.inclinationSlider.addEventListener('input', (e) => {
            this.state.inclinationDegrees = parseFloat(e.target.value);
            this.updateDisplay();
        });

        // Disk inner radius
        this.elements.rinInput.addEventListener('change', (e) => {
            this.state.diskRinRs = Math.max(1.5, parseFloat(e.target.value));
            this.updateDisplay();
        });

        // Disk outer radius
        this.elements.routInput.addEventListener('change', (e) => {
            this.state.diskRoutRs = Math.max(this.state.diskRinRs + 1, parseFloat(e.target.value));
            this.updateDisplay();
        });

        // Emissivity exponent
        this.elements.pSlider.addEventListener('input', (e) => {
            this.state.emissivityP = parseFloat(e.target.value);
            this.updateDisplay();
        });

        // Toggles
        this.elements.gravRedshiftToggle.addEventListener('change', (e) => {
            this.state.gravRedshift = e.target.checked;
        });

        this.elements.dopplerToggle.addEventListener('change', (e) => {
            this.state.doppler = e.target.checked;
        });

        this.elements.showTrajectoriesToggle.addEventListener('change', (e) => {
            this.state.showTrajectories = e.target.checked;
        });

        this.elements.showDebugToggle.addEventListener('change', (e) => {
            this.state.showDebug = e.target.checked;
            this.elements.debugOverlay.classList.toggle('hidden', !e.target.checked);
        });

        // Quality select
        this.elements.qualitySelect.addEventListener('change', (e) => {
            const preset = QUALITY_PRESETS[e.target.value];
            this.state.quality = e.target.value;
            this.state.maxSteps = preset.maxSteps;
            this.state.stepScale = preset.stepScale;
            this.updateDisplay();
        });

        // Preset buttons
        this.elements.presetDemo.addEventListener('click', () => this.applyPreset('demo'));
        this.elements.presetCloseup.addEventListener('click', () => this.applyPreset('closeup'));
        this.elements.presetDistant.addEventListener('click', () => this.applyPreset('distant'));

        // Reset button
        this.elements.resetBtn.addEventListener('click', () => this.applyPreset('demo'));

        // Screenshot button
        this.elements.screenshotBtn.addEventListener('click', () => this.takeScreenshot());

        // Toggle panel button (mobile)
        this.elements.togglePanel.addEventListener('click', () => {
            this.elements.controlPanel.classList.toggle('hidden');
        });
    }

    applyPreset(presetName) {
        const preset = SCENE_PRESETS[presetName];
        if (!preset) return;

        // Update state
        Object.assign(this.state, {
            massSolar: preset.massSolar,
            cameraDistanceRs: preset.cameraDistanceRs,
            fovDegrees: preset.fovDegrees,
            inclinationDegrees: preset.inclinationDegrees,
            diskRinRs: preset.diskRinRs,
            diskRoutRs: preset.diskRoutRs,
            emissivityP: preset.emissivityP,
        });

        // Update UI
        this.elements.massSlider.value = Math.log10(preset.massSolar);
        this.elements.distanceSlider.value = preset.cameraDistanceRs;
        this.elements.fovSlider.value = preset.fovDegrees;
        this.elements.inclinationSlider.value = preset.inclinationDegrees;
        this.elements.rinInput.value = preset.diskRinRs;
        this.elements.routInput.value = preset.diskRoutRs;
        this.elements.pSlider.value = preset.emissivityP;

        // Update preset button states
        document.querySelectorAll('.preset-btn').forEach(btn => btn.classList.remove('active'));
        document.getElementById('preset' + presetName.charAt(0).toUpperCase() + presetName.slice(1))?.classList.add('active');

        this.updatePhysics();
    }

    updatePhysics() {
        // Recalculate physical values
        this.state.massKg = this.state.massSolar * CONSTANTS.M_sun;
        this.state.rs = schwarzschildRadius(this.state.massKg);
        this.state.rsKm = this.state.rs / 1000;

        this.updateDisplay();
    }

    updateDisplay() {
        // Update slider value displays
        this.elements.massValue.textContent = this.state.massSolar.toFixed(1);
        this.elements.distanceValue.textContent = this.state.cameraDistanceRs.toFixed(0);
        this.elements.fovValue.textContent = this.state.fovDegrees.toFixed(0);
        this.elements.inclinationValue.textContent = this.state.inclinationDegrees.toFixed(0);
        this.elements.rinValue.textContent = this.state.diskRinRs.toFixed(1);
        this.elements.routValue.textContent = this.state.diskRoutRs.toFixed(0);
        this.elements.pValue.textContent = this.state.emissivityP.toFixed(1);

        // Update overlay
        const rsFormatted = this.state.rs.toExponential(4);
        const rsKmFormatted = this.state.rsKm.toFixed(2);
        this.elements.rsDisplay.innerHTML = `r<sub>s</sub>: ${rsFormatted} m (${rsKmFormatted} km)`;
        this.elements.iscoDisplay.innerHTML = `ISCO: 3 r<sub>s</sub> = ${(3 * this.state.rsKm).toFixed(2)} km`;
        this.elements.cameraRDisplay.innerHTML = `Camera: ${this.state.cameraDistanceRs} r<sub>s</sub>`;
    }

    updateFPS(fps) {
        this.state.fps = fps;
        this.elements.fpsDisplay.textContent = `FPS: ${fps.toFixed(1)}`;
    }

    setStatus(status) {
        this.elements.renderStatus.textContent = `Status: ${status}`;
    }

    takeScreenshot() {
        const dataUrl = this.renderer.screenshot();
        const link = document.createElement('a');
        link.download = `blackhole_${Date.now()}.png`;
        link.href = dataUrl;
        link.click();
    }
}

// ============================================================
// MAIN APPLICATION
// ============================================================

class BlackHoleApp {
    constructor() {
        this.canvas = document.getElementById('glCanvas');
        this.renderer = null;
        this.ui = null;
        this.running = false;
        this.lastTime = 0;

        this.init();
    }

    async init() {
        try {
            // Initialize renderer
            this.renderer = new BlackHoleRenderer(this.canvas);

            // Initialize physics
            state.massKg = state.massSolar * CONSTANTS.M_sun;
            state.rs = schwarzschildRadius(state.massKg);
            state.rsKm = state.rs / 1000;

            // Apply quality preset
            const qualityPreset = QUALITY_PRESETS[state.quality];
            state.maxSteps = qualityPreset.maxSteps;
            state.stepScale = qualityPreset.stepScale;

            // Initialize UI
            this.ui = new UIController(state, this.renderer);
            this.ui.setStatus('Ready');

            // Start render loop
            this.running = true;
            requestAnimationFrame((t) => this.renderLoop(t));

            console.log('Black Hole Renderer initialized');
            console.log(`Schwarzschild radius for ${state.massSolar} M☉: ${state.rs.toExponential(6)} m`);

        } catch (error) {
            console.error('Initialization failed:', error);
            this.showError(error.message);
        }
    }

    renderLoop(timestamp) {
        if (!this.running) return;

        // Calculate delta time and FPS
        const dt = (timestamp - this.lastTime) / 1000;
        this.lastTime = timestamp;

        state.time = timestamp / 1000;
        state.frameCount++;

        // Update FPS every 500ms
        if (timestamp - state.lastFpsTime > 500) {
            const fps = state.frameCount / ((timestamp - state.lastFpsTime) / 1000);
            state.frameCount = 0;
            state.lastFpsTime = timestamp;
            this.ui.updateFPS(fps);
        }

        // Render
        this.renderer.render(state);

        // Continue loop
        requestAnimationFrame((t) => this.renderLoop(t));
    }

    showError(message) {
        const errorDiv = document.createElement('div');
        errorDiv.className = 'error-overlay';
        errorDiv.innerHTML = `
            <h3>Initialization Error</h3>
            <p>${message}</p>
            <p>This application requires WebGL2 support. Please use a modern browser.</p>
        `;
        document.getElementById('app').appendChild(errorDiv);
    }
}

// ============================================================
// PHYSICS UTILITIES (for testing)
// ============================================================

/**
 * Compute gravitational redshift factor at radius r
 * g_grav = sqrt(1 - r_s / r)
 *
 * @param {number} r - Radius in same units as rs
 * @param {number} rs - Schwarzschild radius
 * @returns {number} Redshift factor (0 at horizon, 1 at infinity)
 */
export function gravitationalRedshift(r, rs) {
    if (r <= rs) return 0;
    return Math.sqrt(1 - rs / r);
}

/**
 * Compute Keplerian orbital velocity v/c at radius r
 * v/c = sqrt(r_s / (2r)) in geometric units
 *
 * @param {number} r - Radius
 * @param {number} rs - Schwarzschild radius
 * @returns {number} v/c
 */
export function keplerianVelocity(r, rs) {
    return Math.sqrt(rs / (2 * r));
}

/**
 * Compute Doppler factor
 * D = 1 / (gamma * (1 - v_los / c))
 *
 * @param {number} v - Velocity magnitude (v/c)
 * @param {number} vLos - Line-of-sight velocity component (v·n/c, positive = approaching)
 * @returns {number} Doppler factor
 */
export function dopplerFactor(v, vLos) {
    const gamma = 1 / Math.sqrt(1 - v * v);
    return 1 / (gamma * (1 - vLos));
}

/**
 * Compute total frequency shift factor
 * g_total = g_grav * D
 *
 * @param {number} r - Radius
 * @param {number} rs - Schwarzschild radius
 * @param {number} vLos - Line-of-sight velocity component
 * @returns {number} Total frequency ratio (observed/emitted)
 */
export function totalFrequencyShift(r, rs, vLos) {
    const gGrav = gravitationalRedshift(r, rs);
    const v = keplerianVelocity(r, rs);
    const D = dopplerFactor(v, vLos);
    return gGrav * D;
}

// ============================================================
// INITIALIZE ON DOM READY
// ============================================================

if (typeof window !== 'undefined') {
    window.addEventListener('DOMContentLoaded', () => {
        window.app = new BlackHoleApp();
    });

    // Export for testing
    window.BlackHolePhysics = {
        CONSTANTS,
        schwarzschildRadius,
        iscoRadius,
        gravitationalRedshift,
        keplerianVelocity,
        dopplerFactor,
        totalFrequencyShift,
    };
}
