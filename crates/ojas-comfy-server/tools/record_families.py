# Records, from a stock install used as a black box, each model family's latent format
# (the affine map process_in applies, per channel) and noise-schedule settings.
import json, sys
sys.path.insert(0, "/home/vinay/video/ComfyUI"); OUT = sys.argv[1]; sys.argv = [sys.argv[0]]
from comfy.cli_args import args
args.cpu = True
import torch
import comfy.supported_models as sm
torch.set_grad_enabled(False)

def probe(cfgcls, conf):
    c = cfgcls(conf)
    lf = c.latent_format
    ch = lf.latent_channels
    try:
        z = torch.zeros(1, ch, 2, 2); o = torch.ones(1, ch, 2, 2)
        p0 = lf.process_in(z)[0, :, 0, 0]; p1 = lf.process_in(o)[0, :, 0, 0]
    except Exception:
        z = torch.zeros(1, ch, 1, 2, 2); o = torch.ones(1, ch, 1, 2, 2)
        p0 = lf.process_in(z)[0, :, 0, 0, 0]; p1 = lf.process_in(o)[0, :, 0, 0, 0]
    p0 = p0.reshape(ch, -1)[:, 0]; p1 = p1.reshape(ch, -1)[:, 0]
    c.unet_config["disable_unet_model_creation"] = True
    try:
        m = c.get_model({}, device="cpu"); msamp = m.model_sampling
        info = {"class": type(msamp).__name__, "sigma_min": float(msamp.sigma_min), "sigma_max": float(msamp.sigma_max)}
        for a in ("shift", "multiplier"):
            if hasattr(msamp, a): info[a] = float(getattr(msamp, a))
        info["sigma_at"] = {str(t): float(msamp.sigma(torch.tensor(float(t)))) for t in (0, 100, 500, 900, 999)}
    except Exception as e:
        info = {"error": repr(e)[:200]}
    scale = (p1 - p0); shift = -(p0 / scale)   # process_in(x) = (x - shift) * scale
    ss = dict(c.sampling_settings)
    rgb = getattr(lf, "latent_rgb_factors", None); rgb_b = getattr(lf, "latent_rgb_factors_bias", None)
    rgb = None if rgb is None else [[float(v) for v in row] for row in rgb]
    rgb_b = None if rgb_b is None else [float(v) for v in rgb_b]
    return {"latent_format": type(lf).__name__, "channels": ch, "scale": [float(v) for v in scale], "shift": [float(v) for v in shift],
            "sampling_settings": {k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in ss.items()},
            "model_sampling": info, "config_class": cfgcls.__name__, "rgb": rgb, "rgb_bias": rgb_b}

fam = {}
def add(name, cls, conf):
    try:
        fam[name] = probe(cls, conf)
    except Exception as e:
        import traceback; traceback.print_exc(limit=-2); print("skip", name, repr(e)[:200])
add("zimage", sm.ZImage, {"image_model": "lumina2", "dim": 3840})
add("lumina2", sm.Lumina2, {"image_model": "lumina2", "dim": 2304})
add("flux1_dev", sm.Flux, {"image_model": "flux", "guidance_embed": True, "in_channels": 16, "out_channels": 16})
add("flux1_schnell", sm.FluxSchnell, {"image_model": "flux", "guidance_embed": False, "in_channels": 16, "out_channels": 16})
add("chroma", sm.Chroma, {"image_model": "chroma", "in_channels": 16, "out_channels": 16})
add("flux2", sm.Flux2, {"image_model": "flux2", "hidden_size": 3072, "in_channels": 128, "out_channels": 128, "guidance_embed": False})
add("krea2", sm.Krea2, {"image_model": "krea2"})
add("qwen_image21", sm.QwenImage21, {"image_model": "qwen_image21"})
add("qwen_image", sm.QwenImage, {"image_model": "qwen_image"})
add("sd3", sm.SD3, {"in_channels": 16, "pos_embed_scaling_factor": None})
add("wan21", sm.WAN21_T2V, {"image_model": "wan2.1", "model_type": "t2v", "out_dim": 16, "in_dim": 16, "dim": 1536})
add("wan22_5b", sm.WAN22_T2V, {"image_model": "wan2.1", "model_type": "t2v", "out_dim": 48, "in_dim": 48, "dim": 3072})
add("pixart_sigma", sm.PixArtSigma, {"image_model": "pixart_sigma", "micro_condition": False})
add("auraflow", sm.AuraFlow, {"image_model": "auraflow"})
add("hidream", sm.HiDream, {"image_model": "hidream"}) if hasattr(sm, "HiDream") else None
add("sdxl", sm.SDXL, {"model_channels": 320, "use_linear_in_transformer": True, "transformer_depth": [0,0,2,2,10,10], "context_dim": 2048, "adm_in_channels": 2816, "use_temporal_attention": False, "in_channels": 4})
add("sd15", sm.SD15, {"model_channels": 320, "use_linear_in_transformer": False, "context_dim": 768, "adm_in_channels": None, "use_temporal_attention": False, "in_channels": 4})

# the families the engine has beyond the first set
add("anima", sm.Anima, {"image_model": "anima"})
add("boogu", sm.Boogu, {"image_model": "boogu"})
add("ernie", sm.ErnieImage, {"image_model": "ernie"})
add("kandinsky5_image", sm.Kandinsky5Image, {"image_model": "kandinsky5", "model_dim": 2560, "visual_embed_dim": 64})
add("lens", sm.Lens, {"image_model": "lens"})
add("longcat", sm.LongCatImage, {"image_model": "flux", "guidance_embed": False, "vec_in_dim": None, "context_in_dim": 3584, "txt_ids_dims": [1, 2]})
add("moss_image", sm.MOSSImage, {"image_model": "moss_image"})
add("ming_image", sm.MingImage, {"image_model": "ming_image"})
add("omnigen2", sm.Omnigen2, {"image_model": "omnigen2"})
add("pixeldit", sm.PixelDiTT2I, {"image_model": "pixeldit_t2i"})
add("minimax_h3_image", sm.MiniMaxH3Image, {"image_model": "minimax_h3_image"})
add("hunyuan_video", sm.HunyuanVideo, {"image_model": "hunyuan_video"})
add("hunyuan_video15", sm.HunyuanVideo15, {"image_model": "hunyuan_video", "vision_in_dim": 1152})
add("cosmos_predict2", sm.CosmosT2IPredict2, {"image_model": "cosmos_predict2", "in_channels": 16})
add("cosmos", sm.CosmosT2V, {"image_model": "cosmos", "in_channels": 16})
add("hydit", sm.HunyuanDiT, {"image_model": "hydit"})
add("ltxv", sm.LTXV, {"image_model": "ltxv"})
add("ltxav", sm.LTXAV, {"image_model": "ltxav"})
json.dump(fam, open(OUT, "w"), indent=1)
for k, v in fam.items(): print(k, v["latent_format"], v["channels"], v["scale"][:3], v["shift"][:3], v["sampling_settings"])
