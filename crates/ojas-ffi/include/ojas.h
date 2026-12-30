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

/* LoRA, LoKr, LoHa, diff and DoRA files (safetensors) beside the weights of the transformer: never
 * merged into them, so int8 and GGUF weights stay as they are. check_lora gives the number of
 * modules of a file that fit the model, or -1 with a message that names those that do not (a
 * file that does not fit as a whole is refused). set_loras makes exactly these files, each with
 * its strength, the adapters from the next step on; count may be 0. */
int64_t ojas_ltx_check_lora(OjasLtx *model, const char *path);
int ojas_ltx_set_loras(OjasLtx *model, const char *const *paths, const float *strengths, size_t count);

/* features: [tokens][video_width + audio_width] from the text encoder. Returns the number of
 * values in the context, then ojas_ltx_take_context copies them out. */
int64_t ojas_ltx_context(OjasLtx *model, const float *features, size_t len);
int ojas_ltx_take_context(OjasLtx *model, float *out, size_t len);

int ojas_ltx_step(OjasLtx *model, const OjasStep *step, float *video_velocity, float *audio_velocity);

/* Masks and keyframes of a step. All zero is an ordinary clip. */
typedef struct {
    const float *shares; /* shares of sigma in 0..1, one a latent frame or one a video token, */
    size_t shares_len;   /* in place of first_frame; 0 for none */
    const float *guides; /* places of the last guide_tokens video tokens, whole latent frames */
    size_t guide_tokens; /* outside the clip: start and end in pixel frames, rows, columns */
    size_t stills_first; /* latent frames that hold one picture each, like the clip's first */
    size_t stills_count;
} OjasStepLayout;

/* ojas_ltx_step with such a layout, which may be NULL. Shares by token are told apart in 256
 * levels at most. */
int ojas_ltx_step_with(OjasLtx *model, const OjasStep *step, const OjasStepLayout *layout,
                       float *video_velocity, float *audio_velocity);

/* The image and video autoencoders: ae, FLUX.2, Wan 2.1 (also Qwen-Image), Wan 2.2 and
 * Qwen-Image 2.1, from their the reference pipeline files. Arrays are channel-major, [channels, frames,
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
/* The RRDB super-resolution upscalers (ESRGAN, Real-ESRGAN x4plus / x2plus / anime, UltraSharp and
 * the other 4x-style models), from a safetensors file in either tensor-name scheme. Pictures are
 * [height][width][3], 0..1 (the reference pipeline's IMAGE layout), the result [height scale][width scale][3] not
 * clamped. tile (0: 512) and overlap bound the device memory: the picture is cut into tiles blended
 * as the reference pipeline's tiled upscale does. cuda_device -1 runs the host reference (slow). */
typedef struct OjasUpscaler OjasUpscaler;

OjasUpscaler *ojas_upscaler_open(const char *path, int cuda_device); /* NULL on failure */
void ojas_upscaler_close(OjasUpscaler *up);
int ojas_upscaler_info(OjasUpscaler *up, size_t *scale, size_t *in_channels, size_t *unshuffle, size_t *blocks, size_t *features, uint64_t *weight_bytes);
int ojas_upscaler_run(OjasUpscaler *up, const float *pixels, size_t height, size_t width, size_t tile, size_t overlap, float *out, size_t out_len);
/* Object detectors from an ONNX file (Ultralytics YOLOv8/v9/11 exports, YOLOX, DETR family): boxes for
 * the face / hand / person detail workflows. rgb is [height][width][3] bytes. Each detection is six floats:
 * x0 y0 x1 y1 (picture pixels), score, class number, best first. ojas_detector_run returns the number of
 * detections (rows past capacity are counted, not written) or -1. cuda_device -1 runs on the host. */
typedef struct OjasDetector OjasDetector;

OjasDetector *ojas_detector_open(const char *onnx_path, int cuda_device, float confidence, float iou, size_t max_detections);
void ojas_detector_close(OjasDetector *det);
int64_t ojas_detector_run(OjasDetector *det, const uint8_t *rgb, size_t height, size_t width, float *out, size_t capacity);

/* Instance segmentation (Ultralytics -seg ONNX exports). ojas_segmenter_run fills `out` like
 * ojas_detector_run and keeps the masks of the run; ojas_segmenter_mask(index) gives the box of mask
 * `index` (x0, y0, width, height in picture pixels) and width*height bytes, 1 = inside. */
typedef struct OjasSegmenter OjasSegmenter;
OjasSegmenter *ojas_segmenter_open(const char *onnx_path, int cuda_device, float confidence, float iou, size_t max_detections);
void ojas_segmenter_close(OjasSegmenter *seg);
int64_t ojas_segmenter_run(OjasSegmenter *seg, const uint8_t *rgb, size_t height, size_t width, float *out, size_t capacity);
/* ONNX graphs as tensor functions (SAM encoder / mask decoder, MoGe, BiRefNet exports): one f32 input, f32 outputs.
 * ojas_graph_shape(which = -1 input, 0.. outputs) returns the rank and fills dims. ojas_graph_run returns the number of
 * outputs and keeps them; ojas_graph_output copies one (out = NULL asks its element count). */
typedef struct OjasGraph OjasGraph;
OjasGraph *ojas_graph_open(const char *onnx_path, int cuda_device);
void ojas_graph_close(OjasGraph *g);
int64_t ojas_graph_shape(OjasGraph *g, int64_t which, uint64_t *dims, size_t capacity);
int64_t ojas_graph_run(OjasGraph *g, const float *input, size_t input_len);
int64_t ojas_graph_output(OjasGraph *g, size_t which, float *out, size_t capacity);
int64_t ojas_segmenter_mask(OjasSegmenter *seg, size_t index, int32_t *geometry, uint8_t *mask, size_t capacity);
/* The text encoders of picture and video models. target is one of "z-image", "flux2-klein",
 * "krea2", "qwen-image-2.1", "wan", "minimax-h3", "flux1", "moss-image" (Qwen3.5), "qwen-image" and
 * "qwen-image-edit" (Qwen2.5-VL, text only), and for Gemma stacks "lumina2" (Gemma-2 2B), "gemma3"
 * and "gemma3-all" (every layer's state, the prompt left-padded to 1024 rows); tokenizer_dir holds
 * vocab.json, merges.txt and tokenizer_config.json for the Qwen encoders (the reference pipeline's qwen35_tokenizer
 * folder for "moss-image") and is NULL for Wan (UMT5) and the Gemma stacks, whose files carry their
 * own SentencePiece model. The file must be the stack the target's model is trained on. */
typedef struct OjasText OjasText;

OjasText *ojas_text_open(const char *encoder_path, const char *tokenizer_dir, const char *target,
                         int cuda_device); /* NULL on failure */
void ojas_text_close(OjasText *encoder);
/* Keep the layers that fit in bytes of device memory between prompts; 0 gives them back. */
int64_t ojas_text_hold(OjasText *encoder, uint64_t bytes);
/* Returns the number of values (rows * width), then ojas_text_take copies them out. attended
 * is the leading rows that are not padding (the reference pipeline's attention_mask); for "gemma3-all", whose
 * padding is on the left, it is the trailing rows. */
int64_t ojas_text_encode(OjasText *encoder, const char *prompt, size_t *rows, size_t *width,
                         size_t *attended);
int ojas_text_take(OjasText *encoder, float *out, size_t len);
/* LTX 2.3's feature extractor for a "gemma3-all" encoder: path is a safetensors file that holds
 * text_embedding_projection.video_aggregate_embed and .audio_aggregate_embed (weight and bias each): the one-file
 * LTX 2.3 checkpoint, or a text-encoder file that carries them. After it ojas_text_encode returns only the attended
 * rows and their projections, [rows][video + audio] (4096 + 2048 for the released model; width is that sum, attended is
 * rows): each state to unit RMS, the states of a channel side by side, each projection's input scaled by sqrt(out /
 * hidden width). The conditioning the reference pipeline's LTX text encoder makes (unprocessed_ltxav_embeds); the transformer's own
 * connectors do the rest. Returns 0, or -1 (not a gemma3-all encoder, no projections in the file). */
int ojas_text_set_projection(OjasText *encoder, const char *path);
/* ojas_text_encode for "qwen-image" and "qwen-image-edit" with pictures: patches holds the count pictures'
 * flattened patches one after the other (the reference pipeline's process_qwen2vl_images: t*h*w rows of 1176 values each) and
 * grids their [t, h, w], three sizes a picture. The picture's rows come from the vision tower in the encoder
 * file. "qwen-image" reads the first picture only. */
int64_t ojas_text_encode_pictures(OjasText *encoder, const char *prompt, size_t count, const float *patches,
                                  const size_t *grids, size_t *rows, size_t *width, size_t *attended);

/* A text encoder made of several files, the way the reference pipeline's DualCLIPLoader, TripleCLIPLoader and CLIPLoader put them
 * together. recipe: "flux1" (CLIP-L + T5-XXL: the T5 rows, CLIP-L's pooled vector, 768), "sd3" (any of CLIP-L,
 * CLIP-bigG and T5-XXL: CLIP's rows padded to 4096 followed by the T5 rows, pooled = CLIP-L's 768 then bigG's 1280,
 * zeros for a missing one), "sdxl" (CLIP-L + bigG: [rows][768 + 1280], bigG's pooled 1280). The files may come in any
 * order. tokenizer_dir lists, separated by ':', the directories or files that hold CLIP's merges.txt and, for a T5
 * file with no SentencePiece model, spiece.model. A single CLIP file opens with ojas_text_open and the target
 * "clip-l" (SD 1.5's CLIP-L) or "clip-g" (bigG); ojas_text_open with "flux1" or "sd3" on a checkpoint that carries its
 * encoders (text_encoders.* tensors) opens the set inside it, and the tokenizer_dir is a ':' list as above. NULL on failure. */
OjasText *ojas_text_open_set(const char *const *paths, size_t count, const char *tokenizer_dir, const char *recipe,
                             int cuda_device);
/* A prompt for each part (NULL is the empty prompt; ojas_text_encode gives one prompt to all). Returns the number of
 * values (rows * width), for ojas_text_take; pooled_width is the length of the pooled vector, for
 * ojas_text_take_pooled. attended is rows. */
int64_t ojas_text_encode_set(OjasText *encoder, const char *clip_l, const char *clip_g, const char *t5xxl, size_t *rows,
                             size_t *width, size_t *attended, size_t *pooled_width);
int ojas_text_take_pooled(OjasText *encoder, float *out, size_t len);

/* The Z-Image transformer. It holds its weights on the device until closed. A step writes the
 * velocity of latent [16, height, width] (even sizes) at noise level sigma in [0, 1], for the
 * text encoder's [tokens, 2560]. */
typedef struct OjasZImage OjasZImage;

OjasZImage *ojas_zimage_open(const char *transformer_path, int cuda_device); /* NULL on failure */
void ojas_zimage_close(OjasZImage *model);
int ojas_zimage_step(OjasZImage *model, const float *latent, size_t height, size_t width,
                     float sigma, const float *context, size_t context_len, float *velocity);

/* The picture and video transformers behind one interface: Z-Image, FLUX.2 klein, Krea-2,
 * Qwen-Image 2.1 and Wan 2.x, from their the reference pipeline safetensors files. open reads the header
 * only; the weights go to the device with the first step or load, and leave it with unload
 * (the bytes freed; 0 when nothing was loaded). Calls on one handle may come from any
 * thread; steps wait for each other. close must be the only call left. */
typedef struct OjasDit OjasDit;

typedef struct {
    char architecture[32];         /* "zimage", "lumina2", "flux1", "chroma", "moss", "flux2", "krea2", "qwen_image21", "qwen_image", "sd3", "pixart", "auraflow", "hidream", "kandinsky5", "omnigen2", "cosmos2", "hydit" or "wan" */
    size_t channels, out_channels; /* of the latent and of the velocity */
    size_t patch;                  /* a latent's height and width are multiples of it */
    size_t context_width;          /* values in a row of conditioning */
    int video;                     /* takes several frames, and a noise level for each */
    int loaded;                    /* the weights are on the device */
    uint64_t weight_bytes;         /* the file's size, about what the weights take there */
    size_t pooled_width;           /* values of ojas_dit_set_extra's pooled vector: 768 for "flux1", else 0 */
    int guided;                    /* takes a guidance scale in ojas_dit_set_extra ("flux1" dev) */
    size_t wan_reference_channels; /* "wan" with a reference convolution (MagRef, Fun reference): channels of the reference latent, else 0 */
    int wan_camera;                /* "wan" with a camera adapter (Fun camera): takes camera tokens in ojas_dit_set_wan */
    size_t wan_vace_channels;      /* "wan" with VACE blocks: channels of a second video (96 for the released ones), else 0 */
} OjasDitInfo;

/* One denoising step. latent is [channels, frames, height, width] (frames is 1 for a picture)
 * after the model's latent format; sigmas is one noise level in [0, 1] or, for a clip, one a
 * latent frame. velocity receives [out_channels, frames, height, width]. The lengths are in
 * values and are checked against the shape. */
typedef struct {
    const float *latent;
    size_t latent_len, frames, height, width;
    const float *sigmas;
    size_t sigmas_len;
    int64_t conditioning; /* from ojas_dit_condition */
    float *velocity;
    size_t velocity_len;
} OjasDitStep;

OjasDit *ojas_dit_open(const char *transformer_path, int cuda_device); /* NULL on failure */
void ojas_dit_close(OjasDit *model);
int ojas_dit_info(const OjasDit *model, OjasDitInfo *out);
int ojas_dit_load(const OjasDit *model);
int64_t ojas_dit_unload(const OjasDit *model);

/* Reads the file of the model that is wanted next into the system's file cache, in the background,
 * so that it loads from memory: for a pair of models of which the device holds one, while the
 * other runs. loaded is the file of the model now on the device, or NULL: it leaves the cache if
 * both do not fit. One file is read at a time; loading that model waits for the rest of it,
 * loading another gives it up. 1 if it is being read, 0 if there is no room for it in memory, -1
 * on failure. */
int ojas_read_ahead(const char *path, const char *loaded);

/* Hands over a caption, [tokens][context_width] from the text encoder, and returns its number,
 * or -1. The same values get the same number, so this may be called before every step. The 16
 * used last are kept. */
int64_t ojas_dit_condition(const OjasDit *model, const float *context, size_t len);

/* 0, -1 on failure, or 1 if ojas_dit_cancel stopped it. */
int ojas_dit_step(const OjasDit *model, const OjasDitStep *step);
/* "flux1" (FLUX.1 dev and schnell; latent 16 channels, even sides, 2x2 patches) takes, beside the
 * caption of ojas_dit_condition (T5-XXL's states, 4096 wide), the caption's pooled CLIP vector
 * (OjasDitInfo.pooled_width: 768) and for dev a guidance scale, which every following
 * ojas_dit_step uses until it is set again. pooled_len must be what the model takes (0 for
 * the others); has_guidance is 1 for dev and 0 for schnell. A dev step without guidance, or a
 * schnell one with, is an error. */
int ojas_dit_set_extra(const OjasDit *model, const float *pooled, size_t pooled_len, float guidance, int has_guidance);
/* A second video of a VACE file: [wan_vace_channels, frames, height, width] (the control video's and the reference pictures' latents,
 * then the mask, as the reference pipeline's WanVaceToVideo makes them), and how much of what the extra blocks make goes into the main ones. */
typedef struct {
    const float *video;
    size_t len;
    float strength;
} OjasWanVace;
/* "wan" files with more than a plain Wan model has take these beside the latent and the caption; they stay in force for every
 * following ojas_dit_step until set again (a call with all lengths 0 clears them), and are checked against the latent's size by the
 * step. reference: [wan_reference_channels, height, width], one picture at the clip's size, its tokens put in front of the clip's.
 * addend: the camera adapter's tokens [frames * (height / 2) * (width / 2), model width], what the control adapter makes of the
 * camera-pose video (made once for a clip by the caller; a file with a camera adapter and no addend runs without the camera).
 * vace: a VACE file needs at least one (zeros for none). Others than the file takes are an error. */
int ojas_dit_set_wan(const OjasDit *model, const float *reference, size_t reference_len, const float *addend, size_t addend_len,
                     const OjasWanVace *vace, size_t vace_count);
/* A picture the model sees beside the one it makes ("reference picture"): latent is
 * [channels, height, width] after the model's latent format, with no noise. FLUX.2 and Krea-2
 * place its tokens at (picture index, row, column) = at, counted in tokens, the picture being
 * made starting at 0, 0, 0. Qwen-Image 2.1 places it behind words_before rows of the caption
 * and does not read at; the references are then in the order of the caption. */
typedef struct {
    const float *latent;
    size_t latent_len, height, width;
    uint32_t at[3];
    size_t words_before;
} OjasDitReference;
/* ojas_dit_step with count reference pictures. clean: FLUX.2 and Krea-2 treat them as pictures
 * at noise level zero, not at the step's (Qwen-Image 2.1 always does). An error for "zimage"
 * and "wan", which take none. */
int ojas_dit_step_beside(const OjasDit *model, const OjasDitStep *step,
                         const OjasDitReference *references, size_t count, int clean);
/* Stops the step that is running within about a tenth of a second, or a block if one takes
 * longer; nothing if none is. */
int ojas_dit_cancel(const OjasDit *model);
/* Blocks done and blocks in all, of the step that runs or ran last. The first is brought up to
 * date about ten times a second. */
int ojas_dit_progress(const OjasDit *model, size_t *done, size_t *total);

/* Low-rank adapters (LoRA safetensors files) beside the weights, which stay as they are.
 * set_loras makes the adapters exactly these count files, each at its strength; a call that
 * changes nothing costs nothing, one that changes strengths alone does not read the files.
 * A file with a tensor that has no place in the model, or that is of another kind, is refused
 * as a whole, and no adapter is left. check_lora does those checks without changing anything
 * and returns the number of weights the file changes, or -1. */
int64_t ojas_dit_check_lora(const OjasDit *model, const char *path);
int ojas_dit_set_loras(const OjasDit *model, const char *const *paths, const float *strengths, size_t count);

/* Control files ("union" ControlNets) beside the weights of a "zimage" or "qwen_image21" model (and the ControlNets
 * of "flux1", "qwen_image", "sd3" and "hydit" models, which add their own network's outputs to the main blocks or skips):
 * a second, shorter stack of the model's own blocks, run on a stream that starts from the control
 * picture's latent and adds, scaled by strength, to the main stream after one main block each
 * (Z-Image: every 5th, 2nd or 10th of its 30 layers, by the file's 6, 15 or 3 blocks, and
 * after both noise refiner blocks for the 2.1 files; Qwen-Image 2.1: every 2nd of 32).
 * ojas_dit_control_open reads the file's header (and one block's projection to tell the 2.0
 * release, which is refused) and checks it against the model: kind, width, block count. A file
 * of another kind, an unknown tensor, FLUX.2 dev's file and the 2.0 release are errors that
 * name the cause. Nothing goes to the device until a step uses the control.
 * info: the architecture of the model it fits ("zimage", "qwen_image21"), the latent channels
 * a control picture has (Z-Image 16 for the first union, 33 for 2.1: 16 picture, 1 mask,
 * 16 masked picture; Qwen-Image 129: 64, 1, 64), its control blocks, and the bytes of the file,
 * which is about what the device holds for it (f16, or int8 as in the file).
 * set_controls makes the controls of the next steps exactly these count items; each has the
 * control picture's latent [channels][height][width] with the height and width of the step's
 * latent, as the autoencoder and the model's latent format make it, and a strength. A strength
 * of zero is not run and does not load the file; a control missing from a call is given up
 * (its weights leave the device at the next step). Z-Image and Qwen-Image 2.1 only; a step with
 * controls on another model, or a latent of another size, is an error. Controls apply to the
 * main model: LoRAs do not touch the control file's weights. The handle may be closed after
 * set_controls. */
typedef struct OjasControl OjasControl;
typedef struct {
    char architecture[32];
    size_t channels, blocks, refiner_blocks;
    int refiner_control;
    uint64_t weight_bytes;
} OjasControlInfo;
typedef struct {
    const OjasControl *control;
    const float *latent;
    size_t latent_len;
    float strength;
    int mode; /* FLUX.1 union ControlNets: the file's control type; -1 for none (and for every other control) */
} OjasDitControl;
/* What a file is a control for, from its header and with no model: writes "zimage", "qwen_image21", "flux1",
 * "qwen_image", "sd3" or "hydit" into out (cap bytes) and returns its length, or -1 with the reason (the same refusals as open). */
int ojas_control_probe(const char *path, char *out, size_t cap);
OjasControl *ojas_dit_control_open(const OjasDit *model, const char *path); /* NULL on failure */
void ojas_dit_control_close(OjasControl *control);
int ojas_dit_control_info(const OjasControl *control, OjasControlInfo *out);
int ojas_dit_set_controls(const OjasDit *model, const OjasDitControl *items, size_t count);

/* An SD 1.5 or SDXL base checkpoint: UNet, text encoders and autoencoder of one safetensors
 * file. open reads the header only. A part goes to the device when it is first used, or with
 * load, and leaves it with unload (its bytes; 0 if it was not there). Calls on one handle may
 * come from any thread and wait for each other. close must be the only call left.
 * Taken: SD 1.5, SD 2.x, SDXL and its relatives of the same widths (SSD-1B, Vega, the fine-tunes),
 * the SDXL refiner; UNets of 4 channels, and of 9 (inpainting) or 8 (editing) that the caller joins
 * the mask and picture channels to. Refused by open: EDM checkpoints, a UNet without its text
 * encoders. */
typedef struct OjasSd OjasSd;
enum { OJAS_SD_TEXT = 0, OJAS_SD_UNET = 1, OJAS_SD_AUTOENCODER = 2 };

typedef struct {
    char architecture[32];    /* "sd15", "sd2", "sdxl" or "sdxl_refiner" */
    size_t context_width;     /* values in a row of text: 768, 1024, 2048 or 1280 */
    size_t vector_width;      /* values beside the text: 0, 2816 or 2560 */
    int loaded[3];            /* by part: it is on the device */
    uint64_t weight_bytes[3]; /* by part: what the weights take there */
    size_t channels_in;       /* channels of the latent the UNet takes: 4, 9 or 8 */
    size_t flags;             /* bit 0: v_pred in the file, bit 1: ztsnr in the file */
} OjasSdInfo;

/* One run of the UNet. latent is [batch, channels_in, height, width], already divided by
 * sqrt(sigma^2 + 1); timesteps one a latent, 0 to 999, fractions allowed; context
 * [batch, tokens, context_width]; vector [batch, vector_width]: the pooled text and the
 * embedded sizes, NULL and 0 for SD 1.5. noise receives the noise found, in latent's shape. */
typedef struct {
    const float *latent;
    size_t latent_len, batch, height, width;
    const float *timesteps;
    const float *context;
    size_t context_len;
    const float *vector;
    size_t vector_len;
    float *noise;
    size_t noise_len;
} OjasSdStep;

OjasSd *ojas_sd_open(const char *checkpoint_path, int cuda_device); /* NULL on failure */
void ojas_sd_close(OjasSd *model);
int ojas_sd_info(const OjasSd *model, OjasSdInfo *out);
int ojas_sd_load(const OjasSd *model, int part);
int64_t ojas_sd_unload(const OjasSd *model, int part);
int ojas_sd_step(const OjasSd *model, const OjasSdStep *step);
/* As ojas_sd_step with what a ControlNet or a T2I-adapter adds, as the reference pipeline applies it: count
 * residuals, the first `inputs` after the input blocks, then one after the middle block, then
 * one to the skip each output block joins. Each is [batch, channels, h, w] of the feature it
 * joins; a length of 0 (pointer may be NULL) leaves that place alone. */
int ojas_sd_step_control(const OjasSd *model, const OjasSdStep *step, const float *const *residuals,
                         const size_t *lens, size_t count, size_t inputs);

/* Encodes tokens, each with its weight, in windows of 77 with start, end and padding: for SDXL
 * all windows of CLIP-L (padded with 49407) and then as many of bigG (padded with 0). Returns
 * the number of values of the text, [tokens][context_width], or -1; take_text reads it, and for
 * SDXL the 1280 values of the pooled text (pooled_len is 0 for SD 1.5). SDXL reads the layer
 * before the last, SD 1.5 the last. */
int64_t ojas_sd_encode(const OjasSd *model, const uint32_t *ids, const float *weights, size_t len, size_t *tokens);
/* ControlNets of the SD family (SD 1.5, SD 2, SDXL; the files of the reference library or of latent-diffusion, canny, depth, and
 * so on; not union models) run on the checkpoint's device. control_open puts one on the device and returns its
 * number, or -1; count receives how many residuals it gives (an input block's each, then the middle block's) and
 * bytes what its weights take. It stays until control_close or until every part of the checkpoint was unloaded
 * (later runs then fail: open it again). control_run takes the latents of a step (4 channels, divided by
 * sqrt(sigma^2 + 1)), the text and vector as ojas_sd_step, and the hint [batch, 3, 8 height, 8 width] in 0..1; it
 * returns the number of values of all residuals, which control_take then copies, with each one's channels, height
 * and width. The residuals are not scaled by a strength. */
int64_t ojas_sd_control_open(const OjasSd *model, const char *path, size_t *count, uint64_t *bytes);
int ojas_sd_control_close(const OjasSd *model, int64_t control);
int64_t ojas_sd_control_run(const OjasSd *model, int64_t control, const OjasSdStep *step, const float *hint, size_t hint_len);
int ojas_sd_control_take(const OjasSd *model, float *out, size_t len, size_t *shapes, size_t count);
/* The same without the host: control_run_device leaves the residuals on the card and returns the number of their set
 * (or -1). The hint is kept, as the ControlNet makes of it, under hint_key: a
 * call with the same key and sides may give hint NULL (hint_len 0). step_control_device is ojas_sd_step_control with
 * residuals from sets: each term adds entry `index` of set `set` times `scale` to place `place` (input blocks 0..,
 * then the middle block's, then the output blocks'; terms at one place are summed); a place without a term is left
 * alone. control_release lets go of a set (at most 64 are held). */
typedef struct {
    size_t place;
    int64_t set;
    size_t index;
    float scale;
} OjasSdTerm;
int64_t ojas_sd_control_run_device(const OjasSd *model, int64_t control, const OjasSdStep *step, const float *hint,
                                   size_t hint_len, uint64_t hint_key, size_t *shapes, size_t count);
/* shapes receives each residual's channels, height and width (3 values, count of them: what open gave). fetch copies
 * residual `index` of a set to the host ([batch, channels, h, w]; len values) with its channels, height and width. */
int ojas_sd_control_fetch(const OjasSd *model, int64_t set, size_t index, float *out, size_t len, size_t *shape);
int ojas_sd_step_control_device(const OjasSd *model, const OjasSdStep *step, size_t places, size_t inputs,
                                const OjasSdTerm *terms, size_t count);
int ojas_sd_control_release(const OjasSd *model, int64_t set);

/* As ojas_sd_encode reading the state `skip` layers short of the text encoders' last ("clip skip":
 * The reference pipeline's CLIP Set Last Layer of -2 is 1); a negative skip is the model's own. */
int64_t ojas_sd_encode_layer(const OjasSd *model, const uint32_t *ids, const float *weights, size_t len, int64_t skip, size_t *tokens);
int ojas_sd_take_text(const OjasSd *model, float *rows, size_t len, float *pooled, size_t pooled_len);

/* The autoencoder: latent [4, h, w] in its own scale to pixels [3, 8h, 8w] in -1..1 (not
 * clamped), and pixels with sides that are multiples of 8 to the mean of their latent. */
int ojas_sd_decode(const OjasSd *model, const float *latent, size_t h, size_t w, float *pixels, size_t len);
int ojas_sd_encode_picture(const OjasSd *model, const float *pixels, size_t height, size_t width, float *latent, size_t len);

/* As ojas_dit_check_lora and ojas_dit_set_loras, with a strength for the UNet and one for the
 * text encoders. The LoRAs are added to the weights; a change builds the changed layers again.
 * On an error the adapters before stay. */
int64_t ojas_sd_check_lora(const OjasSd *model, const char *path);
int ojas_sd_set_loras(const OjasSd *model, const char *const *paths, const float *unet, const float *text, size_t count);

/* The stages of LTX-2.5 around the transformer. kind is "text", "upscaler", "video",
 * "audio" or "encoder"; stats is the video autoencoder's file for the upscaler, else NULL. A run returns
 * the result's length in values, or -1; ojas_ltx_stage_take reads it.
 * text: features [tokens][6144]. upscaler: latent [128, f, h, w] to [128, f, 2h, 2w].
 * video: latent [128, f, h, w] to pixels [3, 8f-7, 32h, 32w] in -1..1; seed is the noise.
 * audio: latent [8, f, 16] to interleaved stereo at 48000 Hz (height and width ignored).
 * encoder: a picture [3, height, width] in -1..1, sides multiples of 32, to its latent frame
 * [128, height/32, width/32] (frames ignored).
 * For LTX 2.3 the same kinds read its files: "video" and "encoder" find the convolutional autoencoder by its
 * tensor names (a file of its own, or `vae.`-prefixed in the one-file checkpoint), "audio" the audio autoencoder
 * and vocoder (`audio_vae.`, `vocoder.`), "upscaler" the x2, x1.5 or temporal x2 upscaler, whose result has the
 * shape ojas_ltx_stage_shape gives (the upscaler takes the video autoencoder's file as stats). */
typedef struct OjasLtxStage OjasLtxStage;
OjasLtxStage *ojas_ltx_stage_open(const char *kind, const char *path, const char *stats, int device);
void ojas_ltx_stage_close(OjasLtxStage *stage);
int64_t ojas_ltx_stage_text(OjasLtxStage *stage, const char *prompt);
int64_t ojas_ltx_stage_run(OjasLtxStage *stage, const float *latent, size_t len, size_t frames,
                           size_t height, size_t width, uint64_t seed);
int ojas_ltx_stage_take(OjasLtxStage *stage, float *out, size_t len);
/* [frames, height, width] of the last result of the upscaler or an autoencoder (zeros for the other stages) */
int ojas_ltx_stage_shape(OjasLtxStage *stage, size_t *out);

/* What a file is, from its header only (no device): "role:architecture", for example
 * "diffusion:wan", "text_encoder:gemma", "vae:image", "upscaler:ltx", "adapter:lora"; or
 * "unsupported:<family>" for a recognised family that is not implemented (flux1, t5, qwen_image,
 * unet); or "unknown" / "unknown:<gguf architecture>". Both calls write a NUL-terminated string
 * into out (cap bytes) and return its length, or -1 with the reason in ojas_last_error().
 * ojas_architectures lists what can be opened, comma separated. */
int ojas_probe_file(const char *path, char *out, size_t cap);
int ojas_architectures(char *out, size_t cap);

/* The pieces of MiniMax-H3 around its transformer. kind: "text", "video_decoder", "sol_decoder",
 * "video_encoder", "audio_decoder" or "audio_encoder". options is NULL or "key=value,..." (heads, dim_head,
 * tile, overlap; window, block, time_shift, trim; cache=<folder>, hold_bytes, taps=8:16:24, vision_heads,
 * vision_prefix, vision=none). */
typedef struct OjasMmStage OjasMmStage;
OjasMmStage *ojas_mm_stage_open(const char *kind, const char *path, const char *options, int cuda_device);
void ojas_mm_stage_close(OjasMmStage *stage);
/* Tensor in, the result's length in values out (or -1); then ojas_mm_stage_shape, ojas_mm_stage_take.
 * Video decoders: [24][d0][d1][d2] normalised latents, out [3][frames][h][w] in 0..1. Video encoder:
 * [3][d0][d1][d2] in -1..1, out the latent [24][t][h/16][w/16]. Audio decoder: [32][2][d0] latent, out [2][samples].
 * Audio encoder: [2][d0] samples at 32 kHz, out [32][2][frames]. */
int64_t ojas_mm_stage_run(OjasMmStage *stage, const float *values, size_t len, size_t d0, size_t d1, size_t d2);
/* The text stage: ids (a picture's rows hold any id), count pictures at at[i] with grids grid[3i..3i+3] (t h w
 * in patches) and patches[i] of t*h*w*1536 values. Out [rows][width], tags and the cache flag by ojas_mm_stage_tags. */
int64_t ojas_mm_stage_text(OjasMmStage *stage, const uint32_t *ids, size_t n, size_t count, const size_t *at,
                           const size_t *grid, const float *const *patches);
int ojas_mm_stage_shape(OjasMmStage *stage, size_t out[4]);
int ojas_mm_stage_take(OjasMmStage *stage, float *out, size_t len);
int ojas_mm_stage_tags(OjasMmStage *stage, uint8_t *out, size_t len, int *cached);
/* The transformer as a stage of kind "dit" (option budget_bytes: device bytes for its blocks, the rest wait in pinned
 * memory). ojas_mm_dit_text: the text encoder's rows [n][5120] through the projection and token refiner, out
 * [n][5376]. ojas_mm_dit_step: video [24][t][h][w], audio [32][2][audio_tokens], the video's noise level sigma,
 * refined text [text_rows][width] (5376 for the released model) and one adaLN tag a row (null: all text); out the video velocity then the audio
 * velocity (their lengths in ojas_mm_stage_shape's first two values). Both return the length in values, or -1.
 * A MiniMax-H3-Image file has no audio stream (audio_tokens 0, audio may be NULL, the audio velocity is empty, the
 * shifts are not read) and stacks several output heads, six for the released one: the grid they were distilled on is
 * the file's config (transformer.pdd_sigmas), and each step reads from the sampler's whole noise schedule, given with
 * ojas_mm_dit_set_schedule, which intervals of the grid it spans. */
int64_t ojas_mm_dit_text(OjasMmStage *stage, const float *states, size_t len);
int64_t ojas_mm_dit_step(OjasMmStage *stage, const float *video, size_t t, size_t h, size_t w, const float *audio,
                         size_t audio_tokens, float sigma, float shift_video, float shift_audio, const float *text,
                         size_t text_rows, const uint8_t *tags);
/* The sampler's noise schedule, n sigmas decreasing (the reference pipeline's sample_sigmas); n 0 clears it. Needed before the steps
 * of a model with stacked output heads, ignored by the others. Returns 0, or -1. */
int ojas_mm_dit_set_schedule(OjasMmStage *stage, const float *sigmas, size_t n);


/* The library version (static string). */
const char *ojas_version(void);

/* The interface number of this header: one integer, raised by one on any change to it (a call
 * added or removed, arguments or structures changed). A caller compiled or bound against another
 * number must refuse to use the library. Number 11 is the current one: it holds ojas_dit_set_wan,
 * ojas_text_open_set, ojas_text_encode_set, ojas_text_take_pooled and the mode field of
 * OjasDitControl. */
int ojas_abi_version(void);

/* Number of CUDA devices (0 without a driver), or -1. Free and total memory of a device in
 * bytes: 0, or -1. mem_info opens the device for the call. */
int ojas_device_count(void);
int ojas_mem_info(int cuda_device, uint64_t *free_bytes, uint64_t *total_bytes);

#endif
