import os
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = os.environ.get('VIBETHINKER_MODEL_PATH', 'models/WeiboAI/VibeThinker-1___5B')

def main():
    print('python:', sys.executable)
    print('torch version:', getattr(torch, '__version__', 'n/a'))
    print('cuda available:', torch.cuda.is_available())
    if torch.cuda.is_available():
        try:
            print('device count:', torch.cuda.device_count())
            print('current device name:', torch.cuda.get_device_name(torch.cuda.current_device()))
        except Exception as e:
            print('cuda probe error:', e)

    print('\nLoading tokenizer...')
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)

    # Choose device_map and dtype based on CUDA availability.
    load_kwargs = dict(trust_remote_code=True, local_files_only=True)
    if torch.cuda.is_available():
        load_kwargs['device_map'] = 'auto'
        try:
            import bitsandbytes as bnb  # noqa: F401
            print('bitsandbytes available: enabling 4-bit load')
            load_kwargs.update(dict(load_in_4bit=True, torch_dtype=torch.float16))
        except Exception:
            print('bitsandbytes not available: loading fp16 on GPU')
            load_kwargs.update(dict(torch_dtype=torch.float16))
    else:
        print('No CUDA detected: loading model to CPU (local files only).')
        load_kwargs['device_map'] = 'cpu'
        # Use float32 on CPU for stability unless you prefer float16 and have memory.
        load_kwargs.update(dict(torch_dtype=torch.float32))

    print('Loading model (this may take a while)...')
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, **load_kwargs)
    model.eval()

    prompt = 'derivative of x^2 + 2*x='
    inputs = tokenizer(prompt, return_tensors='pt').to(model.device)
    print('Generating...')
    out = model.generate(**inputs, max_new_tokens=128, do_sample=False)
    print('Result:')
    print(tokenizer.decode(out[0], skip_special_tokens=True))


if __name__ == '__main__':
    main()
