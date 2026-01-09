/**
 * Schwarzschild Black Hole Renderer - Fragment Shader
 *
 * Implements backward ray tracing of photon geodesics in Schwarzschild spacetime
 * with a thin accretion disk model and relativistic effects.
 *
 * ============================================================
 * SCHWARZSCHILD GEODESIC EQUATIONS
 * ============================================================
 *
 * The Schwarzschild metric in spherical coordinates (c=G=1, r_s=1 units):
 *
 *   ds² = -(1 - 1/r)dt² + dr²/(1 - 1/r) + r²dθ² + r²sin²θ dφ²
 *
 * For null geodesics (photons), ds² = 0.
 *
 * Conserved quantities along geodesics:
 *   E = (1 - 1/r) dt/dλ     (energy per unit mass)
 *   L = r² sin²θ dφ/dλ      (z-component of angular momentum)
 *   Q = r⁴(dθ/dλ)² + L²cot²θ  (Carter constant analog)
 *
 * First-order ODE system for integration (affine parameter λ):
 *
 *   dr/dλ = p_r
 *   dθ/dλ = p_θ / r²
 *   dφ/dλ = L / (r² sin²θ)
 *
 *   dp_r/dλ = L²(1/r³ - 3/(2r⁴)) + p_θ²/r³
 *   dp_θ/dλ = L² cos(θ) / (r² sin³θ)
 *
 * Impact parameter: b = L/E (determines how close ray passes to black hole)
 *
 * ============================================================
 * RK4 INTEGRATION
 * ============================================================
 *
 * We use 4th-order Runge-Kutta for numerical stability:
 *
 *   k₁ = h × f(tₙ, yₙ)
 *   k₂ = h × f(tₙ + h/2, yₙ + k₁/2)
 *   k₃ = h × f(tₙ + h/2, yₙ + k₂/2)
 *   k₄ = h × f(tₙ + h, yₙ + k₃)
 *   yₙ₊₁ = yₙ + (k₁ + 2k₂ + 2k₃ + k₄)/6
 *
 * Step size heuristic: Δλ = min(0.02 × r, Δλ_max)
 *
 * Rationale: Near the black hole (small r), spacetime curvature is large,
 * requiring smaller steps to accurately capture the geodesic. The 0.02
 * factor ensures approximately 50 steps per orbit at any radius.
 * Δλ_max prevents overshooting when the photon is far from the black hole.
 *
 * ============================================================
 * ACCRETION DISK MODEL
 * ============================================================
 *
 * Geometry: Geometrically thin disk in equatorial plane (θ = π/2)
 * Radial extent: r_in (default ISCO = 3r_s) to r_out (default 100r_s)
 *
 * Local emissivity: I_em(r) ∝ r^{-p}
 * Default p = 3, inspired by Novikov-Thorne thin disk model where
 * surface temperature T ∝ r^{-3/4}, giving flux ∝ T⁴ ∝ r^{-3}
 *
 * Relativistic corrections:
 *
 * 1. Gravitational redshift: g_grav = √(1 - r_s/r)
 *    Approximation for static observer; actual disk orbits.
 *    Valid for r > r_s, gives redshift factor 0→1 as r: r_s→∞
 *
 * 2. Keplerian orbital velocity: v = √(GM/r) = √(r_s/(2r)) × c
 *    Newtonian approximation; acceptable for r ≳ few r_s
 *
 * 3. Doppler factor: D = 1 / [γ(1 - v·n̂/c)]
 *    γ = 1/√(1 - v²/c²) is Lorentz factor
 *    v·n̂ > 0 (approaching): D > 1, blueshift
 *    v·n̂ < 0 (receding): D < 1, redshift
 *
 * 4. Total observed frequency: ν_obs = g_total × ν_em
 *    where g_total = g_grav × D
 *
 * 5. Intensity transformation: I_obs = g_total³ × I_em
 *    (relativistic beaming for surface brightness)
 */
#version 300 es
precision highp float;

in vec2 v_uv;
out vec4 fragColor;

// ============================================================
// UNIFORMS
// ============================================================
uniform float u_time;
uniform vec2 u_resolution;
uniform float u_rs;           // Schwarzschild radius (normalized = 1.0)
uniform float u_cameraR;      // Camera distance in r_s
uniform float u_fov;          // Field of view in radians
uniform float u_inclination;  // Camera inclination (0 = pole, π/2 = equator)
uniform float u_diskRin;      // Disk inner radius in r_s
uniform float u_diskRout;     // Disk outer radius in r_s
uniform float u_emissivityP;  // Emissivity power law exponent
uniform bool u_gravRedshift;  // Enable gravitational redshift
uniform bool u_doppler;       // Enable Doppler effect
uniform int u_maxSteps;       // Max integration steps
uniform float u_stepScale;    // Step size scale factor
uniform bool u_showTrajectories; // Debug trajectory visualization

// ============================================================
// CONSTANTS
// ============================================================
const float PI = 3.14159265359;
const float ESCAPE_R = 1000.0;  // Escape threshold in r_s
const float MIN_STEP = 0.001;   // Minimum step size
const float MAX_STEP = 0.5;     // Maximum step size

// ============================================================
// PHOTON STATE STRUCTURE
// ============================================================
// Represents the instantaneous state of a photon in Schwarzschild coords
struct PhotonState {
    float r;       // Radial coordinate
    float theta;   // Polar angle (0 = north pole, π = south pole)
    float phi;     // Azimuthal angle
    float pr;      // Radial momentum (dr/dλ)
    float ptheta;  // Angular momentum component (r² dθ/dλ)
};

// ============================================================
// GEODESIC EQUATIONS
// ============================================================
// Computes derivatives of photon state for RK4 integration
// Uses simplified effective potential formulation
void geodesicDerivatives(PhotonState s, float b, float q, out PhotonState ds) {
    float r = s.r;
    float r2 = r * r;
    float r3 = r2 * r;
    float theta = s.theta;
    float sinT = sin(theta);
    float cosT = cos(theta);
    float sinT2 = max(sinT * sinT, 1e-8);

    // Metric function f(r) = 1 - r_s/r = 1 - 1/r
    float f = 1.0 - 1.0/r;

    float b2 = b * b;

    // Position derivatives from momenta
    ds.r = s.pr;
    ds.theta = s.ptheta / r2;
    ds.phi = b / (r2 * sinT2);

    // Momentum derivatives from geodesic equation
    // dp_r/dλ = effective potential gradient
    ds.pr = b2 * (1.0/r3 - 1.5/(r2*r2)) + s.ptheta*s.ptheta/r3;

    // dp_theta/dλ = θ equation of motion
    ds.ptheta = b2 * cosT / (r2 * sinT * sinT2);
}

// ============================================================
// RK4 INTEGRATOR
// ============================================================
// Single step of 4th-order Runge-Kutta integration
PhotonState rk4Step(PhotonState s, float b, float q, float h) {
    PhotonState k1, k2, k3, k4;
    PhotonState temp;

    // k1 = f(y_n)
    geodesicDerivatives(s, b, q, k1);

    // k2 = f(y_n + h/2 * k1)
    temp.r = s.r + 0.5*h*k1.r;
    temp.theta = s.theta + 0.5*h*k1.theta;
    temp.phi = s.phi + 0.5*h*k1.phi;
    temp.pr = s.pr + 0.5*h*k1.pr;
    temp.ptheta = s.ptheta + 0.5*h*k1.ptheta;
    geodesicDerivatives(temp, b, q, k2);

    // k3 = f(y_n + h/2 * k2)
    temp.r = s.r + 0.5*h*k2.r;
    temp.theta = s.theta + 0.5*h*k2.theta;
    temp.phi = s.phi + 0.5*h*k2.phi;
    temp.pr = s.pr + 0.5*h*k2.pr;
    temp.ptheta = s.ptheta + 0.5*h*k2.ptheta;
    geodesicDerivatives(temp, b, q, k3);

    // k4 = f(y_n + h * k3)
    temp.r = s.r + h*k3.r;
    temp.theta = s.theta + h*k3.theta;
    temp.phi = s.phi + h*k3.phi;
    temp.pr = s.pr + h*k3.pr;
    temp.ptheta = s.ptheta + h*k3.ptheta;
    geodesicDerivatives(temp, b, q, k4);

    // Combine: y_{n+1} = y_n + h/6 * (k1 + 2k2 + 2k3 + k4)
    PhotonState result;
    result.r = s.r + h*(k1.r + 2.0*k2.r + 2.0*k3.r + k4.r)/6.0;
    result.theta = s.theta + h*(k1.theta + 2.0*k2.theta + 2.0*k3.theta + k4.theta)/6.0;
    result.phi = s.phi + h*(k1.phi + 2.0*k2.phi + 2.0*k3.phi + k4.phi)/6.0;
    result.pr = s.pr + h*(k1.pr + 2.0*k2.pr + 2.0*k3.pr + k4.pr)/6.0;
    result.ptheta = s.ptheta + h*(k1.ptheta + 2.0*k2.ptheta + 2.0*k3.ptheta + k4.ptheta)/6.0;

    return result;
}

// ============================================================
// DISK TEXTURE
// ============================================================
// Procedural hot plasma texture for accretion disk
float diskTexture(float r, float phi, float time) {
    // Radial gradient (hotter toward center)
    float radialGrad = 1.0 / pow(r / u_diskRin, 0.5);

    // Spiral arm structure (differential rotation)
    float spiral1 = sin(phi * 3.0 - log(r) * 5.0 + time * 0.3);
    float spiral2 = sin(phi * 7.0 + log(r) * 3.0 - time * 0.2);

    // Pseudo-random turbulent noise
    float noise = fract(sin(dot(vec2(r*10.0, phi*5.0), vec2(12.9898, 78.233))) * 43758.5453);

    // Combined texture
    float tex = radialGrad * (0.7 + 0.2*spiral1 + 0.1*spiral2 + 0.1*noise);
    return clamp(tex, 0.0, 2.0);
}

// ============================================================
// TEMPERATURE TO COLOR
// ============================================================
// Approximate blackbody color mapping
vec3 temperatureToColor(float temp) {
    temp = clamp(temp, 0.1, 4.0);

    vec3 color;
    if (temp < 0.5) {
        // Cool: dark red
        color = vec3(temp * 2.0, 0.0, 0.0);
    } else if (temp < 1.0) {
        // Warm: red to yellow
        float t = (temp - 0.5) * 2.0;
        color = vec3(1.0, t * 0.8, t * 0.3);
    } else if (temp < 2.0) {
        // Hot: yellow to white
        float t = temp - 1.0;
        color = vec3(1.0, 0.8 + t * 0.2, 0.3 + t * 0.7);
    } else {
        // Very hot: white to blue-white
        float t = min((temp - 2.0) / 2.0, 1.0);
        color = vec3(1.0 - t * 0.3, 1.0 - t * 0.1, 1.0);
    }

    return color;
}

// ============================================================
// DISK COLOR WITH RELATIVISTIC EFFECTS
// ============================================================
vec3 getDiskColor(float r, float phi, vec3 photonDir, float time) {
    // Base emissivity: I_em(r) ∝ r^{-p}
    float emissivity = pow(u_diskRin / r, u_emissivityP);

    // Add procedural texture
    float tex = diskTexture(r, phi, time);
    emissivity *= tex;

    // Base temperature (hotter at inner edge)
    float baseTemp = pow(u_diskRin / r, 0.75);

    // Total frequency ratio
    float gTotal = 1.0;

    // 1. Gravitational redshift: g_grav = √(1 - 1/r)
    if (u_gravRedshift && r > 1.0) {
        float gGrav = sqrt(1.0 - 1.0/r);
        gTotal *= gGrav;
    }

    // 2. Doppler effect
    if (u_doppler) {
        // Keplerian v/c = √(1/(2r))
        float vOverC = sqrt(0.5 / r);

        // Orbital velocity direction: tangent to circular orbit
        vec3 velocity = vOverC * vec3(-sin(phi), cos(phi), 0.0);

        // Project onto photon direction
        float vDotK = dot(velocity, normalize(photonDir));

        // Lorentz factor γ = 1/√(1 - v²/c²)
        float gamma = 1.0 / sqrt(1.0 - vOverC * vOverC);

        // Doppler factor D = 1/[γ(1 + v·k̂)]
        // Note: we flip sign because photonDir points FROM camera
        float D = 1.0 / (gamma * (1.0 + vDotK));
        gTotal *= D;
    }

    // Apply frequency shift to observed temperature
    float observedTemp = baseTemp * gTotal;

    // Intensity transformation: I_obs = g³ × I_em
    float intensityFactor = pow(max(gTotal, 0.01), 3.0);

    // Get color from temperature
    vec3 color = temperatureToColor(observedTemp);

    // Apply intensity
    color *= emissivity * intensityFactor * 1.5;

    return color;
}

// ============================================================
// STARFIELD BACKGROUND
// ============================================================
vec3 getStarfield(vec3 dir) {
    vec3 color = vec3(0.0);

    // Galactic plane glow
    float galacticPlane = exp(-abs(dir.z) * 3.0);
    color += vec3(0.02, 0.02, 0.04) * galacticPlane;

    // Procedural stars
    float starDensity = 500.0;
    vec3 starCoord = dir * starDensity;
    vec3 starCell = floor(starCoord);

    // Hash for star properties
    float hash = fract(sin(dot(starCell, vec3(127.1, 311.7, 74.7))) * 43758.5453);
    float hash2 = fract(sin(dot(starCell, vec3(269.5, 183.3, 246.1))) * 23421.631);
    float hash3 = fract(sin(dot(starCell, vec3(419.2, 371.9, 128.5))) * 85734.123);

    // Sparse bright stars
    if (hash > 0.98) {
        vec3 starFrac = fract(starCoord);
        vec3 starPos = vec3(hash2, hash3, fract(hash*12.345));
        float dist = length(starFrac - starPos);
        float brightness = smoothstep(0.1, 0.0, dist) * (0.5 + hash * 0.5);

        // Star color variation (blue to orange)
        vec3 starColor = mix(vec3(1.0, 0.9, 0.8), vec3(0.8, 0.9, 1.0), hash2);
        color += starColor * brightness * 2.0;
    }

    return color;
}

// ============================================================
// MAIN RAY TRACING LOOP
// ============================================================
void main() {
    // Convert UV to normalized device coordinates
    vec2 ndc = v_uv * 2.0 - 1.0;
    float aspectRatio = u_resolution.x / u_resolution.y;
    ndc.x *= aspectRatio;

    // Camera setup
    float tanFov = tan(u_fov * 0.5);

    // Camera position (spherical coordinates)
    float camR = u_cameraR;
    float camTheta = u_inclination;
    float camPhi = 0.0;

    // Camera position (Cartesian)
    vec3 camPos = camR * vec3(
        sin(camTheta) * cos(camPhi),
        sin(camTheta) * sin(camPhi),
        cos(camTheta)
    );

    // Camera basis (looking toward origin)
    vec3 camForward = normalize(-camPos);
    vec3 camRight = normalize(cross(camForward, vec3(0.0, 0.0, 1.0)));
    if (length(cross(camForward, vec3(0.0, 0.0, 1.0))) < 0.01) {
        camRight = vec3(1.0, 0.0, 0.0);
    }
    vec3 camUp = cross(camRight, camForward);

    // Ray direction for this pixel
    vec3 rayDir = normalize(camForward + tanFov * (ndc.x * camRight + ndc.y * camUp));

    // Initialize photon state
    float r = length(camPos);
    float theta = acos(camPos.z / r);
    float phi = atan(camPos.y, camPos.x);

    // Initial momenta from ray direction
    vec3 rHat = normalize(camPos);
    vec3 thetaHat = vec3(cos(theta)*cos(phi), cos(theta)*sin(phi), -sin(theta));
    vec3 phiHat = vec3(-sin(phi), cos(phi), 0.0);

    float pr = dot(rayDir, rHat);
    float ptheta = dot(rayDir, thetaHat) * r;

    // Impact parameter
    float perpComponent = sqrt(1.0 - pr*pr);
    float b = r * perpComponent;
    float q = ptheta;

    // Photon state
    PhotonState state;
    state.r = r;
    state.theta = theta;
    state.phi = phi;
    state.pr = pr;
    state.ptheta = ptheta;

    // Ray trace
    vec3 color = vec3(0.0);
    bool hitDisk = false;
    bool hitHorizon = false;
    float prevTheta = state.theta;
    int trajectorySteps = 0;

    for (int i = 0; i < 2000; i++) {
        if (i >= u_maxSteps) break;

        // Adaptive step size: Δλ = min(0.02 × r, Δλ_max) × scale
        float stepSize = min(0.02 * state.r, MAX_STEP) * u_stepScale;
        stepSize = max(stepSize, MIN_STEP);

        // RK4 integration step
        PhotonState newState = rk4Step(state, b, q, stepSize);

        // Check disk crossing (θ = π/2)
        float diskTheta = PI * 0.5;
        bool crossedDisk = (prevTheta - diskTheta) * (newState.theta - diskTheta) < 0.0 ||
                          abs(newState.theta - diskTheta) < 0.001;

        if (crossedDisk && newState.r > u_diskRin && newState.r < u_diskRout && !hitDisk) {
            // Interpolate to exact disk plane
            float t = (diskTheta - prevTheta) / (newState.theta - prevTheta + 0.0001);
            t = clamp(t, 0.0, 1.0);
            float diskR = mix(state.r, newState.r, t);
            float diskPhi = mix(state.phi, newState.phi, t);

            if (diskR > u_diskRin && diskR < u_diskRout) {
                vec3 photonDir = vec3(
                    sin(newState.theta) * cos(newState.phi),
                    sin(newState.theta) * sin(newState.phi),
                    cos(newState.theta)
                ) * newState.pr;

                color = getDiskColor(diskR, diskPhi, photonDir, u_time);
                hitDisk = true;
            }
        }

        prevTheta = state.theta;
        state = newState;
        trajectorySteps = i;

        // Termination: event horizon
        if (state.r <= 1.001) {
            hitHorizon = true;
            break;
        }

        // Termination: escaped to infinity
        if (state.r > ESCAPE_R) {
            if (!hitDisk) {
                vec3 finalDir = vec3(
                    sin(state.theta) * cos(state.phi),
                    sin(state.theta) * sin(state.phi),
                    cos(state.theta)
                );
                color = getStarfield(finalDir);
            }
            break;
        }

        // Clamp θ to valid range
        state.theta = clamp(state.theta, 0.01, PI - 0.01);
    }

    // Event horizon is pure black
    if (hitHorizon && !hitDisk) {
        color = vec3(0.0);
    }

    // Debug trajectory visualization
    if (u_showTrajectories && !hitDisk && !hitHorizon) {
        float trajVis = float(trajectorySteps) / float(u_maxSteps);
        color = mix(color, vec3(0.0, trajVis, 1.0 - trajVis), 0.3);
    }

    // Tone mapping (Reinhard)
    color = color / (1.0 + color);

    // Gamma correction
    color = pow(color, vec3(1.0/2.2));

    fragColor = vec4(color, 1.0);
}
