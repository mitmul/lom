#pragma once
#import <Metal/Metal.h>
#include "qwen4_api.h"

struct Qwen4VisionEncoder;

Qwen4VisionEncoder* qwen4_vision_create(
    id<MTLDevice> dev,
    id<MTLCommandQueue> queue,
    id<MTLLibrary> lib,
    const char* vision_bin_path
);

void qwen4_vision_destroy(Qwen4VisionEncoder* vis);

void qwen4_vision_calc_grid_impl(
    int width, int height, int max_pixels,
    int* out_grid_h, int* out_grid_w, int* out_n_tokens
);

int qwen4_vision_encode_rgb(
    Qwen4VisionEncoder* vis,
    const Qwen4ImageInput* img,
    int* out_grid_h,
    int* out_grid_w,
    float* out_embeds_f32,
    int max_tokens_cap
);
