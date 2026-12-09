// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

#version 330

in vec2 f_position;
in vec4 f_color;
in float f_thickness;

out vec4 fragColor;

// A filled disc with a soft edge and a little shading, in the style of the LiquidFun testbed
void main()
{
    float dw = length(f_position);
    float alpha = smoothstep(1.0f, 1.0f - f_thickness, dw);
    float shade = 1.0f - 0.3f * dw * dw;
    fragColor = vec4(shade * f_color.rgb, f_color.a * alpha);
}
