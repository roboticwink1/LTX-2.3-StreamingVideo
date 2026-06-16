import os
import json
import torch
import gc
from transformers import AutoTokenizer, AutoModelForCausalLM

def main():
    # Use cuda:0 because we will run this script with CUDA_VISIBLE_DEVICES=6
    device = torch.device('cuda:0')
    
    # Paths
    model_id = '/nvmedata/workspace2/share_model/gemma-3-12b-it-qat-q4_0-unquantized'
    dataset_json_path = '/nvmedata/workspace2/dataset/VideoEffect-130K/effect_608x1080_243f_30fps-processed/dataset.json'
    output_dir = '/nvmedata/workspace2/dataset/VideoEffect-130K/effect_608x1080_243f_30fps-processed/.precomputed/text_features'
    os.makedirs(output_dir, exist_ok=True)

    print("Loading Gemma-3-12b text encoder...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        device_map={'': device}
    )
    model.eval()

    print("Loading dataset metadata...")
    with open(dataset_json_path, 'r') as f:
        data = json.load(f)

    print(f"Total samples: {len(data)}")

    with torch.no_grad():
        for i, item in enumerate(data):
            caption = item['caption']
            vid_id = os.path.basename(item['video_path']).split('.')[0]
            out_file = os.path.join(output_dir, f"{vid_id}.pt")

            if os.path.exists(out_file):
                continue

            inputs = tokenizer(caption, return_tensors="pt", padding=True, truncation=True).to(device)
            # Disable KV cache and enable hidden states
            outputs = model(**inputs, output_hidden_states=True, use_cache=False)
            hidden_state = outputs.hidden_states[-1].cpu()

            torch.save(hidden_state, out_file)
            
            # EXTREME MEMORY CLEANUP
            del inputs, outputs, hidden_state
            gc.collect()
            torch.cuda.empty_cache()
            
            if i % 10 == 0:
                print(f"Processed {i}/{len(data)} captions...")

if __name__ == "__main__":
    main()
