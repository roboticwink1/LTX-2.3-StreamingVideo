import torch, sys
sys.path.insert(0,'packages/ltx-pipelines/src')
sys.path.insert(0,'packages/ltx-core/src')
torch.backends.cudnn.enabled = False
from ltx_pipelines.utils.blocks import DiffusionStage
from ltx_pipelines.utils.types import OffloadMode
from ltx_core.loader import LTXV_LORA_COMFY_RENAMING_MAP, LoraPathStrengthAndSDOps
MODEL='/nvmedata/workspace2/share_model/LTX-2.3/ltx-2.3-22b-distilled-1.1.safetensors'
LORA='/mnt/highspeed/hxh/ltx2_in_context_v2v_lr2e4_outputs/checkpoints/lora_weights_step_07500.safetensors'
loras=(LoraPathStrengthAndSDOps(LORA,1.0,LTXV_LORA_COMFY_RENAMING_MAP),)
device=torch.device('cuda')
print('loading DiffusionStage CPU offload + LoRA...')
stage_1=DiffusionStage(MODEL,torch.bfloat16,device,loras=loras,offload_mode=OffloadMode.CPU)
print('OK! GPU:',torch.cuda.memory_allocated(device)/1024**3,'GB')
