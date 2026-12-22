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

/* The image and video autoencoders: ae, FLUX.2, Wan 2.1 (also Qwen-Image), Wan 2.2 and
 * Qwen-Image 2.1, from their the reference implementation files. Arrays are channel-major, [channels, frames,
 * height, width]; latents are those after the model's latent format, pixels are -1..1.
 * decode gives [colours, 1 + time_scale (frames - 1), height scale, width scale]; encode takes
 * 1 + time_scale n frames. encode's noise (as long as out) samples ae's and FLUX.2's latent,
 * NULL takes the mean. */
typedef struct OjasVae OjasVae;

OjasVae *ojas_vae_open(const char *vae_path, int cuda_device, int with_encoder); /* NULL on failure */
void ojas_vae_close(OjasVae *vae); /* frees its device memory */
int ojas_vae_info(OjasVae *vae, size_t *channels, size_t *scale, size_t *time_scale, size_t *colours);
int ojas_vae_decode(OjasVae *vae, const float *latent, size_t frames, size_t height, size_t width, float *out, size_t out_len);
int ojas_vae_encode(OjasVae *vae, const float *pixels, size_t frames, size_t height, size_t width, const float *noise, float *out, size_t out_len);
/* The text encoders of picture and video models. target is one of "z-image", "flux2-klein",
 * "krea2", "qwen-image-2.1", "wan", "minimax-h3"; tokenizer_dir holds vocab.json, merges.txt
 * and tokenizer_config.json for the Qwen encoders and is NULL for Wan (UMT5). */
typedef struct OjasText OjasText;

OjasText *ojas_text_open(const char *encoder_path, const char *tokenizer_dir, const char *target,
                         int cuda_device); /* NULL on failure */
void ojas_text_close(OjasText *encoder);
/* Keep the layers that fit in bytes of device memory between prompts; 0 gives them back. */
int64_t ojas_text_hold(OjasText *encoder, uint64_t bytes);
/* Returns the number of values (rows * width), then ojas_text_take copies them out. attended
 * is the leading rows that are not padding (the reference implementation's attention_mask). */
int64_t ojas_text_encode(OjasText *encoder, const char *prompt, size_t *rows, size_t *width,
                         size_t *attended);
int ojas_text_take(OjasText *encoder, float *out, size_t len);

/* The Z-Image transformer. It holds its weights on the device until closed. A step writes the
 * velocity of latent [16, height, width] (even sizes) at noise level sigma in [0, 1], for the
 * text encoder's [tokens, 2560]. */
typedef struct OjasZImage OjasZImage;

OjasZImage *ojas_zimage_open(const char *transformer_path, int cuda_device); /* NULL on failure */
void ojas_zimage_close(OjasZImage *model);
int ojas_zimage_step(OjasZImage *model, const float *latent, size_t height, size_t width,
                     float sigma, const float *context, size_t context_len, float *velocity);

/* The stages of LTX-2.5 around the transformer. kind is "text", "upscaler", "video",
 * "audio" or "encoder"; stats is the video autoencoder's file for the upscaler, else NULL. A run returns
 * the result's length in values, or -1; ojas_ltx_stage_take reads it.
 * text: features [tokens][6144]. upscaler: latent [128, f, h, w] to [128, f, 2h, 2w].
 * video: latent [128, f, h, w] to pixels [3, 8f-7, 32h, 32w] in -1..1; seed is the noise.
 * audio: latent [8, f, 16] to interleaved stereo at 48000 Hz (height and width ignored).
 * encoder: a picture [3, height, width] in -1..1, sides multiples of 32, to its latent frame
 * [128, height/32, width/32] (frames ignored). */
typedef struct OjasLtxStage OjasLtxStage;
OjasLtxStage *ojas_ltx_stage_open(const char *kind, const char *path, const char *stats, int device);
void ojas_ltx_stage_close(OjasLtxStage *stage);
int64_t ojas_ltx_stage_text(OjasLtxStage *stage, const char *prompt);
int64_t ojas_ltx_stage_run(OjasLtxStage *stage, const float *latent, size_t len, size_t frames,
                           size_t height, size_t width, uint64_t seed);
int ojas_ltx_stage_take(OjasLtxStage *stage, float *out, size_t len);

/* What a file is, from its header only (no device): "role:architecture", for example
 * "diffusion:ltx", "diffusion:zimage", "text_encoder:gemma", "vae:image", "upscaler:ltx"; or
 * "unsupported:<family>" for a recognised family that is not implemented (flux1, umt5, lora,
 * unet); or "unknown" / "unknown:<gguf architecture>". The engine also recognises "diffusion:flux2",
 * "diffusion:krea2", "diffusion:qwen_image" and "diffusion:wan", which this interface cannot open
 * yet. Both calls write a NUL-terminated string into out (cap bytes) and return its length, or
 * -1 with the reason in ojas_last_error(). ojas_architectures lists what can be opened,
 * comma separated. */
int ojas_probe_file(const char *path, char *out, size_t cap);
int ojas_architectures(char *out, size_t cap);

/* The library version (static string). */
const char *ojas_version(void);

/* Number of CUDA devices (0 without a driver), or -1. Free and total memory of a device in
 * bytes: 0, or -1. mem_info opens the device for the call. */
int ojas_device_count(void);
int ojas_mem_info(int cuda_device, uint64_t *free_bytes, uint64_t *total_bytes);

#endif
