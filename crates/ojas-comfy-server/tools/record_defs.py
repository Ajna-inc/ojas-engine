#!/usr/bin/env python3
"""Records, from a running stock server (HTTP /object_info only), the definitions of nodes whose inputs
are too dynamic to write by hand (dynamic combos, auto-growing inputs, match-type sockets).
usage: record_defs.py PORT > src/defs.json"""
import json, sys, urllib.request
NODES = ['ComfySwitchNode', 'PreviewAny', 'ComfyMathExpression', 'CreateVideo', 'SaveVideo', 'LoadVideo', 'GetVideoComponents',
         'ResizeImageMaskNode', 'BatchImagesNode', 'ImageCompare', 'SaveImageAdvanced', 'SaveText', 'ResolutionSelector', 'CustomCombo',
         'StringConcatenate', 'StringReplace', 'StringSubstring', 'StringLength', 'StringTrim', 'StringCompare', 'StringContains', 'RegexReplace', 'RegexExtract', 'RegexMatch', 'JsonExtractString', 'ComfyNumberConvert',
         'CFGNorm', 'DualCLIPLoader', 'QuadrupleCLIPLoader', 'CLIPVisionLoader', 'CLIPVisionEncode', 'ControlNetLoader', 'ControlNetApplyAdvanced', 'ControlNetApply', 'ModelPatchLoader', 'DifferentialDiffusion',
         'Canny', 'InvertMask', 'JoinImageWithAlpha', 'EmptyImage', 'ImageScaleToMaxDimension', 'ImageStitch', 'FluxKontextImageScale', 'ResizeAndPadImage', 'MaskPreview',
         'EmptyHunyuanVideo15Latent', 'EmptyLTXVLatentVideo', 'LTXVConditioning', 'LTXVScheduler', 'LTXVSeparateAVLatent', 'LTXVConcatAVLatent', 'LTXVEmptyLatentAudio', 'LTXVAudioVAELoader', 'LTXVAudioVAEDecode', 'LTXAVTextEncoderLoader', 'LTXVCropGuides', 'LTXVImgToVideoInplace', 'LTXVPreprocess', 'LTXVLatentUpsampler', 'LatentUpscaleModelLoader', 'LTXVAddGuide',
         'VAEDecodeAudio', 'LoadAudio', 'SaveAudioAdvanced', 'EmptyLatentAudio', 'TrimVideoLatent', 'SDTurboScheduler', 'DualCFGGuider', 'SkipLayerGuidanceDiTSimple', 'CLIPTextEncodeFlux', 'T5TokenizerOptions', 'FluxKontextMultiReferenceLatentMethod', 'TextEncodeQwenImageEditPlus', 'TextEncodeQwenImageEdit', 'ModelAttentionBackend', 'SDTurboScheduler', 'DualCFGGuider', 'TextGenerateV2', 'TextGenerateLTX2Prompt', 'LTXVDualCFGGuider', 'SolidMask', 'RepeatImageBatch', 'TrimAudioDuration', 'SamplerEulerAncestral', 'InstructPixToPixConditioning', 'EmptyChromaRadianceLatentImage', 'ComfyNumberConvert', 'TrimVideoLatent', 'SolidMask', 'SetFirstSigma']
d = json.load(urllib.request.urlopen(f'http://127.0.0.1:{sys.argv[1]}/object_info', timeout=60))
out = {n: d[n] for n in sorted(set(NODES)) if n in d}
missing = [n for n in NODES if n not in d]
json.dump(out, sys.stdout, indent=0, sort_keys=True)
print('recorded', len(out), 'missing in stock:', missing, file=sys.stderr)
