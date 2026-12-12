/* Ojas as a shared library (libojas_ffi). Functions that return int give 0, or -1 with the
 * reason in ojas_last_error(). CUDA_PATH must name the toolkit, as for the ojas program. */
#ifndef OJAS_H
#define OJAS_H

#include <stddef.h>
#include <stdint.h>

typedef struct OjasLtx OjasLtx;

/* One denoising step of LTX-2.5. Latents are channel-major: video [128, frames, height,
 * width], audio [channels, tokens, bins]. context is what ojas_ltx_context made. sigma is the
 * noise level in [0, 1]; first_frame is the share of it the first latent frame is at. */
typedef struct {
    const float *video;
    size_t frames, height, width;
    const float *audio;
    size_t audio_channels, audio_tokens, audio_bins;
    const float *context;
    size_t context_len;
    float sigma, fps, first_frame;
} OjasStep;

const char *ojas_last_error(void);

OjasLtx *ojas_ltx_open(const char *transformer_path, int cuda_device); /* NULL on failure */
void ojas_ltx_close(OjasLtx *model);
int ojas_ltx_info(OjasLtx *model, size_t *video_width, size_t *audio_width, uint64_t *size, uint64_t *resident);

int ojas_ltx_load(OjasLtx *model);
int64_t ojas_ltx_unload(OjasLtx *model, uint64_t bytes);

/* features: [tokens][video_width + audio_width] from the text encoder. Returns the number of
 * values in the context, then ojas_ltx_take_context copies them out. */
int64_t ojas_ltx_context(OjasLtx *model, const float *features, size_t len);
int ojas_ltx_take_context(OjasLtx *model, float *out, size_t len);

int ojas_ltx_step(OjasLtx *model, const OjasStep *step, float *video_velocity, float *audio_velocity);

#endif
