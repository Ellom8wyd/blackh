/**
 * Schwarzschild Black Hole Renderer - Vertex Shader
 *
 * Simple pass-through vertex shader for fullscreen quad rendering.
 * The actual ray tracing happens in the fragment shader.
 *
 * Input: Quad vertices covering NDC space [-1, 1]
 * Output: UV coordinates [0, 1] for fragment shader
 */
#version 300 es

// Input vertex position (NDC space: -1 to 1)
in vec2 a_position;

// Output UV coordinates for fragment shader
out vec2 v_uv;

void main() {
    // Convert NDC [-1, 1] to UV [0, 1]
    v_uv = a_position * 0.5 + 0.5;

    // Pass through position unchanged
    gl_Position = vec4(a_position, 0.0, 1.0);
}
