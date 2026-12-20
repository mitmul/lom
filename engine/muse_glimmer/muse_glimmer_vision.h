#pragma once
#import <Metal/Metal.h>
#include "../common/lom_api.h"

struct MuseGlimmerVisionEncoder;

void muse_glimmer_vision_calc_grid_impl(
    int width, int height, int max_pixels,
    int* out_grid_h, int* out_grid_w, int* out_n_tokens
);

MuseGlimmerVisionEncoder* muse_glimmer_vision_create(
    id<MTLDevice> dev,
    id<MTLCommandQueue> queue,
    id<MTLLibrary> lib,
    const char* vision_bin_path
);

void muse_glimmer_vision_destroy(MuseGlimmerVisionEncoder* vis);

int muse_glimmer_vision_encode_rgb(
    MuseGlimmerVisionEncoder* vis,
    const LomImageInput* img,
    int* out_grid_h,
    int* out_grid_w,
    float* out_embeds_f32,
    int max_tokens_cap
);
