"""Adapter for the pinned NVIDIA ChatRTX streaming example only."""
import ast
import hashlib
import logging
import time
import threading
from urllib.request import urlopen

URL = ('https://raw.githubusercontent.com/NVIDIA/ChatRTX/'
       '142025c1e85906454b29fd49549fb9ea29a07ea8/'
       'ChatRTX_APIs/ChatRTX/examples/inference_streaming.py')
DIGEST = '1e3f3c54778a2844dfac7b3062025779770fc0bf17f14243c43679266b6bd0cd'


def console(source, adapter, read=input, write=print):
    if hashlib.sha256(source).hexdigest()!=DIGEST:
        raise ValueError('ChatRTX example revision mismatch')
    tree = ast.parse(source,filename=URL)
    # Only the reviewed input/stream/cleanup loop. No upstream setup or imports.
    loops = [n for n in tree.body if isinstance(n,ast.Try)
             and any(isinstance(stmt,ast.While) for stmt in n.body)]
    if len(loops)!=1:
        raise ValueError('unexpected ChatRTX loop')
    code = compile(ast.Module(body=loops,type_ignores=[]),URL,'exec')
    exec(code,{'__builtins__':{'input':read,'print':write,'Exception':Exception},
               'logger':logging.getLogger('ChatRTX'),'chat_rtx':adapter})


class Adapter:
    def __init__(self,tokenizer,predict,limit,context=32):
        self.context = context
        self.tokenizer,self.predict,self.limit = tokenizer,predict,limit

    def generate_stream_response(self,query):
        print('Preparing prompt...',flush=True)
        tok = self.tokenizer
        ids = tok.apply_chat_template([{'role':'user','content':query}],
                                      tokenize=True,add_generation_prompt=True)
        if not 1<=len(ids)<=self.context:
            raise ValueError('Please shorten the question. The template counts toward the context limit.')
        generated = []
        shown = ''
        steps = min(self.limit,self.context+1-len(ids))
        for step in range(steps):
            print(f'Token {step+1}/{steps}, {len(ids)} input tokens',flush=True)
            started = time.monotonic()
            token = self.predict(ids)
            print(f'Token ID {token} in {time.monotonic()-started:.2f}s',flush=True)
            if token==tok.eos_token_id:
                break
            ids.append(token)
            generated.append(token)
            text = tok.decode(generated,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            if text.endswith(chr(0xfffd)):
                continue
            if text.startswith(shown) and len(text)>len(shown):
                yield text[len(shown):]
                shown = text
        if not shown:
            yield '[no text generated]'

    def unload_llm(self):
        pass  # The caller owns the Vulkan session.


def start(model,tokenizer,client,torch,limit):
    from decoder import decoder_layer
    if not 1<=limit<=32:
        raise ValueError('choose 1 to 32 response tokens')
    def predict(ids):
        with torch.inference_mode():
            state = model.model.embed_tokens(torch.tensor([ids]))
            before = client.calls
            last = time.monotonic()
            for i,layer in enumerate(model.model.layers,1):
                if i==1 or time.monotonic()-last>=2:
                    print(f'Starting layer {i}/22, {len(client.slots)} matrices cached',flush=True)
                    last = time.monotonic()
                state = decoder_layer(layer,state,client.norm,client.operation,
                    lambda a: torch.tensor(list(a),dtype=torch.float32),client.linear)
            if client.calls-before!=242 or len(client.slots)!=154:
                raise RuntimeError('incomplete decoder pass')
            logits = model.lm_head(model.model.norm(state[:,-1:]))[0,-1]
            if not torch.isfinite(logits).all():
                raise ValueError('invalid logits')
            return int(logits.argmax())
    def monitored(ids):
        done = threading.Event()
        def report():
            while not done.wait(10):
                print(f'Still working, {client.calls} completed calls, {client.pending}',flush=True)
        thread = threading.Thread(target=report,daemon=True)
        thread.start()
        try:
            return predict(ids)
        finally:
            done.set()
            thread.join()
    interact(tokenizer,monitored,limit,32)


def interact(tokenizer,predict,limit,context):
    print('Fetching NVIDIA ChatRTX streaming example',URL)
    with urlopen(URL,timeout=30) as response:
        source = response.read(65536)
    print(f'TinyLlama hybrid Vulkan | single turn | {context}-token context | type exit')
    try:
        console(source,Adapter(tokenizer,predict,limit,context))
    except EOFError:
        pass
