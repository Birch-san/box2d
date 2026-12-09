// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

// Four wide float operations for the particle kernels. SSE2 (also the WASM path: Emscripten maps the
// SSE2 intrinsics to WASM SIMD with -msse2 -msimd128), NEON, and a scalar emulation selected by the
// B2_SIMD_* macros of core.h. Every operation is a lane wise IEEE operation (add, sub, mul, div, sqrt
// and compares are correctly rounded on all three paths), so a kernel computes the same bits as the
// equivalent scalar code as long as it applies the same operations in the same order. The build
// disables floating point contraction (-ffp-contract=off), so no path fuses a multiply and an add.

#pragma once

#include "core.h"

#include "box2d/math_functions.h"
#include "box2d/particle.h"

#include <math.h>
#include <stdint.h>

#if defined( B2_SIMD_NEON )

#include <arm_neon.h>

typedef float32x4_t b2ParticleFloat4;

B2_FORCE_INLINE b2ParticleFloat4 b2ParticleSplat( float a )
{
	return vdupq_n_f32( a );
}

// Load four consecutive vectors and de-interleave them
B2_FORCE_INLINE void b2ParticleLoadVec2x4( const b2Vec2* p, b2ParticleFloat4* x, b2ParticleFloat4* y )
{
	float32x4x2_t v = vld2q_f32( &p->x );
	*x = v.val[0];
	*y = v.val[1];
}

B2_FORCE_INLINE b2ParticleFloat4 b2ParticleAdd( b2ParticleFloat4 a, b2ParticleFloat4 b )
{
	return vaddq_f32( a, b );
}

B2_FORCE_INLINE b2ParticleFloat4 b2ParticleSub( b2ParticleFloat4 a, b2ParticleFloat4 b )
{
	return vsubq_f32( a, b );
}

B2_FORCE_INLINE b2ParticleFloat4 b2ParticleMul( b2ParticleFloat4 a, b2ParticleFloat4 b )
{
	return vmulq_f32( a, b );
}

B2_FORCE_INLINE b2ParticleFloat4 b2ParticleDiv( b2ParticleFloat4 a, b2ParticleFloat4 b )
{
	return vdivq_f32( a, b );
}

B2_FORCE_INLINE b2ParticleFloat4 b2ParticleSqrt( b2ParticleFloat4 a )
{
	return vsqrtq_f32( a );
}

// Bit i is set if lane i of a < b
B2_FORCE_INLINE uint32_t b2ParticleLessMask( b2ParticleFloat4 a, b2ParticleFloat4 b )
{
	static const uint32_t bits[4] = { 1, 2, 4, 8 };
	uint32x4_t m = vandq_u32( vcltq_f32( a, b ), vld1q_u32( bits ) );
	return vaddvq_u32( m );
}

B2_FORCE_INLINE void b2ParticleStore( float* out, b2ParticleFloat4 a )
{
	vst1q_f32( out, a );
}

// Lane wise 0 < x ? a : b
B2_FORCE_INLINE b2ParticleFloat4 b2ParticleSelectPositive( b2ParticleFloat4 x, b2ParticleFloat4 a, b2ParticleFloat4 b )
{
	return vbslq_f32( vcgtq_f32( x, vdupq_n_f32( 0.0f ) ), a, b );
}

// Write the contacts (a, base + i) of the four lanes to out + count, advancing count over the hit
// lanes only. Lanes that are not hits are overwritten by the next contact. out needs room for four
// contacts past count.
B2_FORCE_INLINE int b2ParticleEmitContacts4( b2ParticleContact* out, int count, int a, int base, const uint32_t* flags,
											 uint32_t flagsA, b2ParticleFloat4 weight, b2ParticleFloat4 nx,
											 b2ParticleFloat4 ny, uint32_t hits )
{
	static const int32_t laneOffsets[4] = { 0, 1, 2, 3 };
	int32x4_t indexA = vdupq_n_s32( a );
	int32x4_t indexB = vaddq_s32( vdupq_n_s32( base ), vld1q_s32( laneOffsets ) );
	uint32x4_t contactFlags = vorrq_u32( vld1q_u32( flags + base ), vdupq_n_u32( flagsA ) );

	// Transpose [a] [b] [flags] [weight] into one [a b flags weight] per lane
	float32x4_t r0 = vreinterpretq_f32_s32( indexA );
	float32x4_t r1 = vreinterpretq_f32_s32( indexB );
	float32x4_t r2 = vreinterpretq_f32_u32( contactFlags );
	float32x4_t t0 = vtrn1q_f32( r0, r1 );
	float32x4_t t1 = vtrn2q_f32( r0, r1 );
	float32x4_t t2 = vtrn1q_f32( r2, weight );
	float32x4_t t3 = vtrn2q_f32( r2, weight );
	float32x4_t c0 = vcombine_f32( vget_low_f32( t0 ), vget_low_f32( t2 ) );
	float32x4_t c1 = vcombine_f32( vget_low_f32( t1 ), vget_low_f32( t3 ) );
	float32x4_t c2 = vcombine_f32( vget_high_f32( t0 ), vget_high_f32( t2 ) );
	float32x4_t c3 = vcombine_f32( vget_high_f32( t1 ), vget_high_f32( t3 ) );
	float32x4_t n01 = vzip1q_f32( nx, ny );
	float32x4_t n23 = vzip2q_f32( nx, ny );

	_Static_assert( sizeof( b2ParticleContact ) == 24, "contact layout" );
	vst1q_f32( (float*)( out + count ), c0 );
	vst1_f32( &out[count].normal.x, vget_low_f32( n01 ) );
	count += hits & 1;
	vst1q_f32( (float*)( out + count ), c1 );
	vst1_f32( &out[count].normal.x, vget_high_f32( n01 ) );
	count += ( hits >> 1 ) & 1;
	vst1q_f32( (float*)( out + count ), c2 );
	vst1_f32( &out[count].normal.x, vget_low_f32( n23 ) );
	count += ( hits >> 2 ) & 1;
	vst1q_f32( (float*)( out + count ), c3 );
	vst1_f32( &out[count].normal.x, vget_high_f32( n23 ) );
	count += ( hits >> 3 ) & 1;
	return count;
}

#elif defined( B2_SIMD_SSE2 ) || defined( B2_SIMD_AVX2 )

#include <emmintrin.h>

typedef __m128 b2ParticleFloat4;

B2_FORCE_INLINE b2ParticleFloat4 b2ParticleSplat( float a )
{
	return _mm_set1_ps( a );
}

B2_FORCE_INLINE void b2ParticleLoadVec2x4( const b2Vec2* p, b2ParticleFloat4* x, b2ParticleFloat4* y )
{
	// [x0 y0 x1 y1] [x2 y2 x3 y3]
	__m128 a = _mm_loadu_ps( &p[0].x );
	__m128 b = _mm_loadu_ps( &p[2].x );
	*x = _mm_shuffle_ps( a, b, _MM_SHUFFLE( 2, 0, 2, 0 ) );
	*y = _mm_shuffle_ps( a, b, _MM_SHUFFLE( 3, 1, 3, 1 ) );
}

B2_FORCE_INLINE b2ParticleFloat4 b2ParticleAdd( b2ParticleFloat4 a, b2ParticleFloat4 b )
{
	return _mm_add_ps( a, b );
}

B2_FORCE_INLINE b2ParticleFloat4 b2ParticleSub( b2ParticleFloat4 a, b2ParticleFloat4 b )
{
	return _mm_sub_ps( a, b );
}

B2_FORCE_INLINE b2ParticleFloat4 b2ParticleMul( b2ParticleFloat4 a, b2ParticleFloat4 b )
{
	return _mm_mul_ps( a, b );
}

B2_FORCE_INLINE b2ParticleFloat4 b2ParticleDiv( b2ParticleFloat4 a, b2ParticleFloat4 b )
{
	return _mm_div_ps( a, b );
}

B2_FORCE_INLINE b2ParticleFloat4 b2ParticleSqrt( b2ParticleFloat4 a )
{
	return _mm_sqrt_ps( a );
}

B2_FORCE_INLINE uint32_t b2ParticleLessMask( b2ParticleFloat4 a, b2ParticleFloat4 b )
{
	return (uint32_t)_mm_movemask_ps( _mm_cmplt_ps( a, b ) );
}

B2_FORCE_INLINE void b2ParticleStore( float* out, b2ParticleFloat4 a )
{
	_mm_storeu_ps( out, a );
}

B2_FORCE_INLINE b2ParticleFloat4 b2ParticleSelectPositive( b2ParticleFloat4 x, b2ParticleFloat4 a, b2ParticleFloat4 b )
{
	__m128 mask = _mm_cmpgt_ps( x, _mm_setzero_ps() );
	return _mm_or_ps( _mm_and_ps( mask, a ), _mm_andnot_ps( mask, b ) );
}

B2_FORCE_INLINE int b2ParticleEmitContacts4( b2ParticleContact* out, int count, int a, int base, const uint32_t* flags,
											 uint32_t flagsA, b2ParticleFloat4 weight, b2ParticleFloat4 nx,
											 b2ParticleFloat4 ny, uint32_t hits )
{
	__m128i indexA = _mm_set1_epi32( a );
	__m128i indexB = _mm_add_epi32( _mm_set1_epi32( base ), _mm_setr_epi32( 0, 1, 2, 3 ) );
	__m128i contactFlags = _mm_or_si128( _mm_loadu_si128( (const __m128i*)( flags + base ) ), _mm_set1_epi32( (int)flagsA ) );

	// Transpose [a] [b] [flags] [weight] into one [a b flags weight] per lane
	__m128 c0 = _mm_castsi128_ps( indexA );
	__m128 c1 = _mm_castsi128_ps( indexB );
	__m128 c2 = _mm_castsi128_ps( contactFlags );
	__m128 c3 = weight;
	_MM_TRANSPOSE4_PS( c0, c1, c2, c3 );
	__m128 n01 = _mm_unpacklo_ps( nx, ny );
	__m128 n23 = _mm_unpackhi_ps( nx, ny );

	_Static_assert( sizeof( b2ParticleContact ) == 24, "contact layout" );
	_mm_storeu_ps( (float*)( out + count ), c0 );
	_mm_storel_pi( (__m64*)&out[count].normal.x, n01 );
	count += hits & 1;
	_mm_storeu_ps( (float*)( out + count ), c1 );
	_mm_storeh_pi( (__m64*)&out[count].normal.x, n01 );
	count += ( hits >> 1 ) & 1;
	_mm_storeu_ps( (float*)( out + count ), c2 );
	_mm_storel_pi( (__m64*)&out[count].normal.x, n23 );
	count += ( hits >> 2 ) & 1;
	_mm_storeu_ps( (float*)( out + count ), c3 );
	_mm_storeh_pi( (__m64*)&out[count].normal.x, n23 );
	count += ( hits >> 3 ) & 1;
	return count;
}

#else

typedef struct b2ParticleFloat4
{
	float v[4];
} b2ParticleFloat4;

B2_FORCE_INLINE b2ParticleFloat4 b2ParticleSplat( float a )
{
	return (b2ParticleFloat4){ { a, a, a, a } };
}

B2_FORCE_INLINE void b2ParticleLoadVec2x4( const b2Vec2* p, b2ParticleFloat4* x, b2ParticleFloat4* y )
{
	*x = (b2ParticleFloat4){ { p[0].x, p[1].x, p[2].x, p[3].x } };
	*y = (b2ParticleFloat4){ { p[0].y, p[1].y, p[2].y, p[3].y } };
}

B2_FORCE_INLINE b2ParticleFloat4 b2ParticleAdd( b2ParticleFloat4 a, b2ParticleFloat4 b )
{
	return (b2ParticleFloat4){ { a.v[0] + b.v[0], a.v[1] + b.v[1], a.v[2] + b.v[2], a.v[3] + b.v[3] } };
}

B2_FORCE_INLINE b2ParticleFloat4 b2ParticleSub( b2ParticleFloat4 a, b2ParticleFloat4 b )
{
	return (b2ParticleFloat4){ { a.v[0] - b.v[0], a.v[1] - b.v[1], a.v[2] - b.v[2], a.v[3] - b.v[3] } };
}

B2_FORCE_INLINE b2ParticleFloat4 b2ParticleMul( b2ParticleFloat4 a, b2ParticleFloat4 b )
{
	return (b2ParticleFloat4){ { a.v[0] * b.v[0], a.v[1] * b.v[1], a.v[2] * b.v[2], a.v[3] * b.v[3] } };
}

B2_FORCE_INLINE b2ParticleFloat4 b2ParticleDiv( b2ParticleFloat4 a, b2ParticleFloat4 b )
{
	return (b2ParticleFloat4){ { a.v[0] / b.v[0], a.v[1] / b.v[1], a.v[2] / b.v[2], a.v[3] / b.v[3] } };
}

B2_FORCE_INLINE b2ParticleFloat4 b2ParticleSqrt( b2ParticleFloat4 a )
{
	return (b2ParticleFloat4){ { sqrtf( a.v[0] ), sqrtf( a.v[1] ), sqrtf( a.v[2] ), sqrtf( a.v[3] ) } };
}

B2_FORCE_INLINE uint32_t b2ParticleLessMask( b2ParticleFloat4 a, b2ParticleFloat4 b )
{
	return ( a.v[0] < b.v[0] ? 1u : 0u ) | ( a.v[1] < b.v[1] ? 2u : 0u ) | ( a.v[2] < b.v[2] ? 4u : 0u ) |
		   ( a.v[3] < b.v[3] ? 8u : 0u );
}

B2_FORCE_INLINE void b2ParticleStore( float* out, b2ParticleFloat4 a )
{
	out[0] = a.v[0];
	out[1] = a.v[1];
	out[2] = a.v[2];
	out[3] = a.v[3];
}

B2_FORCE_INLINE b2ParticleFloat4 b2ParticleSelectPositive( b2ParticleFloat4 x, b2ParticleFloat4 a, b2ParticleFloat4 b )
{
	return (b2ParticleFloat4){ { 0.0f < x.v[0] ? a.v[0] : b.v[0], 0.0f < x.v[1] ? a.v[1] : b.v[1],
								 0.0f < x.v[2] ? a.v[2] : b.v[2], 0.0f < x.v[3] ? a.v[3] : b.v[3] } };
}

B2_FORCE_INLINE int b2ParticleEmitContacts4( b2ParticleContact* out, int count, int a, int base, const uint32_t* flags,
											 uint32_t flagsA, b2ParticleFloat4 weight, b2ParticleFloat4 nx,
											 b2ParticleFloat4 ny, uint32_t hits )
{
	for ( int lane = 0; lane < 4; ++lane )
	{
		b2ParticleContact* contact = out + count;
		contact->indexA = a;
		contact->indexB = base + lane;
		contact->flags = flagsA | flags[base + lane];
		contact->weight = weight.v[lane];
		contact->normal.x = nx.v[lane];
		contact->normal.y = ny.v[lane];
		count += ( hits >> lane ) & 1u;
	}
	return count;
}

#endif
