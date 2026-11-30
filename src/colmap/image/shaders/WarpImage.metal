#include <metal_stdlib>

using namespace metal;

constant uint kChannels [[function_constant(0)]];

struct WarpImageParameters {
  uint source_width;
  uint source_height;
  uint target_width;
  uint target_height;
};

// model_type:
//   0 = Pinhole / SimplePinhole
//   1 = SimpleRadial / Radial (d[0]=k1, d[1]=k2)
//   2 = OpenCV (d[0..3] = k1, k2, p1, p2)
//   3 = FullOpenCV (d[0..7] = k1, k2, p1, p2, k3, k4, k5, k6)
//   4 = Equidistant Fisheye models (d[0..3] = k1, k2, k3, k4)
struct AnalyticToPinholeParameters {
  float target_inv_fx;
  float target_inv_fy;
  float target_cx;
  float target_cy;
  float source_fx;
  float source_fy;
  float source_cx;
  float source_cy;
  float d[8];
  uint model_type;
};

struct ResizeImageParameters {
  uint source_width;
  uint source_height;
  uint target_width;
  uint target_height;
  uint radius;
};

static void writeWarpedPixel(device const uchar* source,
                             device uchar* target,
                             const float2 source_point,
                             constant WarpImageParameters& params,
                             const ulong pixel_index) {
  const ulong target_offset = pixel_index * kChannels;
  if (params.source_width < 2 || params.source_height < 2 ||
      !(source_point.x >= 0.0f &&
        source_point.x < float(params.source_width - 1) &&
        source_point.y >= 0.0f &&
        source_point.y < float(params.source_height - 1))) {
    for (uint channel = 0; channel < kChannels; ++channel) {
      target[target_offset + channel] = 0;
    }
    return;
  }

  const int x0 = int(floor(source_point.x));
  const int y0 = int(floor(source_point.y));
  const float dx = source_point.x - float(x0);
  const float dy = source_point.y - float(y0);
  const ulong offset00 =
      (ulong(y0) * params.source_width + ulong(x0)) * kChannels;
  const ulong offset01 = offset00 + kChannels;
  const ulong offset10 =
      (ulong(y0 + 1) * params.source_width + ulong(x0)) * kChannels;
  const ulong offset11 = offset10 + kChannels;

  for (uint channel = 0; channel < kChannels; ++channel) {
    const float top = mix(float(source[offset00 + channel]),
                          float(source[offset01 + channel]),
                          dx);
    const float bottom = mix(float(source[offset10 + channel]),
                             float(source[offset11 + channel]),
                             dx);
    const float value = mix(top, bottom, dy);
    target[target_offset + channel] =
        uchar(clamp(round(value), 0.0f, 255.0f));
  }
}

kernel void warpImageBilinear(device const uchar* source [[buffer(0)]],
                              device const float2* source_coordinates
                              [[buffer(1)]],
                              device uchar* target [[buffer(2)]],
                              constant WarpImageParameters& params
                              [[buffer(3)]],
                              uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= params.target_width || gid.y >= params.target_height) {
    return;
  }
  const ulong pixel_index = ulong(gid.y) * params.target_width + gid.x;
  writeWarpedPixel(
      source, target, source_coordinates[pixel_index], params, pixel_index);
}

kernel void warpImageAnalyticToPinhole(
    device const uchar* source [[buffer(0)]],
    device uchar* target [[buffer(1)]],
    constant WarpImageParameters& params [[buffer(2)]],
    constant AnalyticToPinholeParameters& cam [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= params.target_width || gid.y >= params.target_height) {
    return;
  }

  const ulong pixel_index = ulong(gid.y) * params.target_width + gid.x;
  const float u = (float(gid.x) + 0.5f - cam.target_cx) * cam.target_inv_fx;
  const float v = (float(gid.y) + 0.5f - cam.target_cy) * cam.target_inv_fy;

  float xd = u;
  float yd = v;
  if (cam.model_type == 1u) {
    const float r2 = u * u + v * v;
    const float radial = 1.0f + cam.d[0] * r2 + cam.d[1] * r2 * r2;
    xd = u * radial;
    yd = v * radial;
  } else if (cam.model_type == 2u) {
    const float u2 = u * u;
    const float v2 = v * v;
    const float uv = u * v;
    const float r2 = u2 + v2;
    const float radial = 1.0f + cam.d[0] * r2 + cam.d[1] * r2 * r2;
    xd = u * radial + 2.0f * cam.d[2] * uv + cam.d[3] * (r2 + 2.0f * u2);
    yd = v * radial + 2.0f * cam.d[3] * uv + cam.d[2] * (r2 + 2.0f * v2);
  } else if (cam.model_type == 3u) {
    const float u2 = u * u;
    const float v2 = v * v;
    const float uv = u * v;
    const float r2 = u2 + v2;
    const float r4 = r2 * r2;
    const float r6 = r4 * r2;
    const float denom =
        1.0f + cam.d[5] * r2 + cam.d[6] * r4 + cam.d[7] * r6;
    if (!(fabs(denom) > 1e-12f)) {
      writeWarpedPixel(source, target, float2(-2.0f, -2.0f), params, pixel_index);
      return;
    }
    const float radial =
        (1.0f + cam.d[0] * r2 + cam.d[1] * r4 + cam.d[4] * r6) / denom;
    xd = u * radial + 2.0f * cam.d[2] * uv + cam.d[3] * (r2 + 2.0f * u2);
    yd = v * radial + 2.0f * cam.d[3] * uv + cam.d[2] * (r2 + 2.0f * v2);
  } else if (cam.model_type == 4u) {
    const float r = sqrt(u * u + v * v);
    float uu = u;
    float vv = v;
    if (r > 1e-7f) {
      const float scale = atan(r) / r;
      uu *= scale;
      vv *= scale;
    }
    const float theta2 = uu * uu + vv * vv;
    const float theta4 = theta2 * theta2;
    const float theta6 = theta4 * theta2;
    const float theta8 = theta4 * theta4;
    const float radial = 1.0f + cam.d[0] * theta2 + cam.d[1] * theta4 +
                         cam.d[2] * theta6 + cam.d[3] * theta8;
    xd = uu * radial;
    yd = vv * radial;
  }

  const float2 source_point =
      float2(cam.source_fx * xd + cam.source_cx - 0.5f,
             cam.source_fy * yd + cam.source_cy - 0.5f);
  writeWarpedPixel(source, target, source_point, params, pixel_index);
}

kernel void resizeTriangleHorizontal(device const uchar* source [[buffer(0)]],
                                     device float* intermediate [[buffer(1)]],
                                     device const float* weights [[buffer(2)]],
                                     constant ResizeImageParameters& params
                                     [[buffer(3)]],
                                     uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= params.target_width || gid.y >= params.source_height) {
    return;
  }

  const uint target_x = gid.x;
  const uint source_y = gid.y;
  const float scale = float(params.source_width) / float(params.target_width);
  const float source_position = (float(target_x) + 0.5f) * scale;
  const int center_source_x = int(floor(source_position));
  const int radius = int(params.radius);
  const uint tap_count = uint(2 * radius + 1);
  const ulong weight_offset = ulong(target_x) * tap_count;

  const ulong target_offset =
      (ulong(source_y) * params.target_width + ulong(target_x)) * kChannels;
  float4 weighted_sum = 0.0f;
  for (int tap = -radius; tap <= radius; ++tap) {
    const float weight = weights[weight_offset + ulong(tap + radius)];
    const int source_x =
        clamp(center_source_x + tap, 0, int(params.source_width) - 1);
    const ulong source_offset =
        (ulong(source_y) * params.source_width + ulong(source_x)) * kChannels;
    for (uint channel = 0; channel < kChannels; ++channel) {
      weighted_sum[channel] += weight * float(source[source_offset + channel]);
    }
  }
  for (uint channel = 0; channel < kChannels; ++channel) {
    intermediate[target_offset + channel] = weighted_sum[channel];
  }
}

kernel void resizeTriangleHorizontalToUchar(
    device const uchar* source [[buffer(0)]],
    device uchar* target [[buffer(1)]],
    device const float* weights [[buffer(2)]],
    constant ResizeImageParameters& params [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= params.target_width || gid.y >= params.source_height) {
    return;
  }

  const uint target_x = gid.x;
  const uint source_y = gid.y;
  const float scale = float(params.source_width) / float(params.target_width);
  const float source_position = (float(target_x) + 0.5f) * scale;
  const int center_source_x = int(floor(source_position));
  const int radius = int(params.radius);
  const uint tap_count = uint(2 * radius + 1);
  const ulong weight_offset = ulong(target_x) * tap_count;

  const ulong target_offset =
      (ulong(source_y) * params.target_width + ulong(target_x)) * kChannels;
  float4 weighted_sum = 0.0f;
  for (int tap = -radius; tap <= radius; ++tap) {
    const float weight = weights[weight_offset + ulong(tap + radius)];
    const int source_x =
        clamp(center_source_x + tap, 0, int(params.source_width) - 1);
    const ulong source_offset =
        (ulong(source_y) * params.source_width + ulong(source_x)) * kChannels;
    for (uint channel = 0; channel < kChannels; ++channel) {
      weighted_sum[channel] += weight * float(source[source_offset + channel]);
    }
  }
  for (uint channel = 0; channel < kChannels; ++channel) {
    target[target_offset + channel] =
        uchar(clamp(round(weighted_sum[channel]), 0.0f, 255.0f));
  }
}

kernel void resizeTriangleVertical(device const float* intermediate
                                   [[buffer(0)]],
                                   device uchar* target [[buffer(1)]],
                                   device const float* weights [[buffer(2)]],
                                   constant ResizeImageParameters& params
                                   [[buffer(3)]],
                                   uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= params.target_width || gid.y >= params.target_height) {
    return;
  }

  const uint target_x = gid.x;
  const uint target_y = gid.y;
  const float scale = float(params.source_height) / float(params.target_height);
  const float source_position = (float(target_y) + 0.5f) * scale;
  const int center_source_y = int(floor(source_position));
  const int radius = int(params.radius);
  const uint tap_count = uint(2 * radius + 1);
  const ulong weight_offset = ulong(target_y) * tap_count;

  const ulong target_offset =
      (ulong(target_y) * params.target_width + ulong(target_x)) * kChannels;
  float4 weighted_sum = 0.0f;
  for (int tap = -radius; tap <= radius; ++tap) {
    const float weight = weights[weight_offset + ulong(tap + radius)];
    const int source_y =
        clamp(center_source_y + tap, 0, int(params.source_height) - 1);
    const ulong source_offset =
        (ulong(source_y) * params.target_width + ulong(target_x)) * kChannels;
    for (uint channel = 0; channel < kChannels; ++channel) {
      weighted_sum[channel] += weight * intermediate[source_offset + channel];
    }
  }
  for (uint channel = 0; channel < kChannels; ++channel) {
    target[target_offset + channel] =
        uchar(clamp(round(weighted_sum[channel]), 0.0f, 255.0f));
  }
}

kernel void resizeTriangleVerticalFromUchar(
    device const uchar* source [[buffer(0)]],
    device uchar* target [[buffer(1)]],
    device const float* weights [[buffer(2)]],
    constant ResizeImageParameters& params [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= params.target_width || gid.y >= params.target_height) {
    return;
  }

  const uint target_x = gid.x;
  const uint target_y = gid.y;
  const float scale = float(params.source_height) / float(params.target_height);
  const float source_position = (float(target_y) + 0.5f) * scale;
  const int center_source_y = int(floor(source_position));
  const int radius = int(params.radius);
  const uint tap_count = uint(2 * radius + 1);
  const ulong weight_offset = ulong(target_y) * tap_count;

  const ulong target_offset =
      (ulong(target_y) * params.target_width + ulong(target_x)) * kChannels;
  float4 weighted_sum = 0.0f;
  for (int tap = -radius; tap <= radius; ++tap) {
    const float weight = weights[weight_offset + ulong(tap + radius)];
    const int source_y =
        clamp(center_source_y + tap, 0, int(params.source_height) - 1);
    const ulong source_offset =
        (ulong(source_y) * params.target_width + ulong(target_x)) * kChannels;
    for (uint channel = 0; channel < kChannels; ++channel) {
      weighted_sum[channel] += weight * float(source[source_offset + channel]);
    }
  }
  for (uint channel = 0; channel < kChannels; ++channel) {
    target[target_offset + channel] =
        uchar(clamp(round(weighted_sum[channel]), 0.0f, 255.0f));
  }
}
