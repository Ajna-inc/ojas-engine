#!/bin/bash
# One real Z-Image session on our server: protocol run, then the unmodified frontend in headless Chromium.
# Run as:  flock /tmp/ojas-gpu.lock env OJAS_SCRATCH=<dir> PW=<playwright venv python> tools/real_session.sh
S=${OJAS_SCRATCH:?set OJAS_SCRATCH to a scratch directory}; PW=${PW:?set PW to a python with playwright}
D=$S/run; T=${T:-$HOME/ajna-cs/app-target/release}; HERE=$(cd "$(dirname "$0")" && pwd)
M="/media/vinay/Seagate Bac/ojas-models/z-image-turbo"
TV=$(ls -d ~/video/comfyui-venv/lib/python*/site-packages); FE=$TV/comfyui_frontend_package/static
export CUDA_PATH=/usr/local/cuda-12.8
echo "== $(date) gpu apps:"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader; nvidia-smi --query-gpu=memory.used --format=csv,noheader; free -g | sed -n 2p
mkdir -p $D/out $D/in $D/temp $D/user/default
echo '{"Comfy.InstalledVersion": "1.61.17", "Comfy.TutorialCompleted": true, "Comfy.Templates.HasOpenedLibrary": true}' > $D/user/default/comfy.settings.json
start_server(){
  $T/ojas-comfy-server --port 8291 --frontend "$FE" --models "$M" --output $D/out --input $D/in --temp $D/temp --user $D/user \
    --lib $T/libojas_ffi.so --tokenizer ~/video/ComfyUI/comfy/text_encoders/qwen25_tokenizer --default-workflow ~/video/ComfyUI/default_workflow.json \
    --templates $TV/comfyui_workflow_templates_json/templates --templates $TV/comfyui_workflow_templates_media_image/templates > $S/server_$1.log 2>&1 &
  SP=$!; sleep 2; rm -f $S/vram_$1.txt
  ( peak=0; while kill -0 $SP 2>/dev/null; do v=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -F', ' -v p=$SP '$1==p{print $2}'); [ -n "$v" ] && [ "$v" -gt "$peak" ] && peak=$v && echo $peak > $S/vram_$1.txt; sleep 0.3; done ) &
}
stop_server(){ grep VmHWM /proc/$SP/status | tee $S/hwm_$1.txt; kill $SP; wait $SP 2>/dev/null; sleep 2; }
if [ "${1:-all}" = warm ]; then
  start_server warm; timeout 1100 $PW $HERE/warm_run.py http://127.0.0.1:8291 $S/warm $HERE/zimage_stock_api.json 7 8 9 10; stop_server warm; cat $S/vram_warm.txt
elif [ "${1:-all}" != ui ]; then
  start_server proto
  timeout 1100 $PW $HERE/protocol_run.py http://127.0.0.1:8291 $S/proto $HERE/zimage_stock_api.json 2
  stop_server proto; echo "-- vram peak MiB:"; cat $S/vram_proto.txt
fi
if [ "${1:-all}" = all ] || [ "${1:-all}" = ui ]; then
  start_server ui
  mkdir -p $S/ui
  timeout 1100 $PW $HERE/frontend_run.py http://127.0.0.1:8291 $S/ui
  stop_server ui; echo "-- vram peak ui MiB:"; cat $S/vram_ui.txt
fi
echo "== done $(date)"; nvidia-smi --query-gpu=memory.used --format=csv,noheader
