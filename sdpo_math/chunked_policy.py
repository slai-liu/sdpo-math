"""Bound vocabulary projection memory without changing SDPO's shared-top-k targets.

Only the padded, text-only, microbatch path is supported. Native verl builds
the feedback, loss, optimizer updates, EMA, and checkpoints unchanged.
"""
import types
import torch
from torch.utils.checkpoint import checkpoint

def project_response(hidden,responses,head,temperature,distill_topk=None,topk_indices=None,chunk=256,calculate_entropy=False):
    b,r=responses.shape;h=hidden[:,-r-1:-1].reshape(-1,hidden.shape[-1]);y=responses.reshape(-1)
    assert h.shape[0]==y.numel() and temperature>0
    use_topk=distill_topk is not None or topk_indices is not None
    given=topk_indices.reshape(-1,topk_indices.shape[-1]) if topk_indices is not None else None
    def project(x,target,indices):
        logits=head(x).float()/temperature
        norm=torch.logsumexp(logits,dim=-1,keepdim=True)
        lp=torch.gather(logits,-1,target.unsqueeze(-1)).squeeze(-1)-norm.squeeze(-1)
        entropy=norm.squeeze(-1)-(torch.softmax(logits,dim=-1)*logits).sum(-1) if calculate_entropy else logits.new_empty(0)
        if not use_topk:return lp,logits.new_empty((len(x),0)),target.new_empty((len(x),0)),entropy
        if indices is None:
            values,indices=torch.topk(logits,min(distill_topk,logits.shape[-1]),dim=-1)
        else:values=torch.gather(logits,-1,indices)
        return lp,values-norm,indices,entropy
    lps=[];tops=[];indices=[];entropies=[]
    for offset in range(0,len(y),chunk):
        args=(h[offset:offset+chunk],y[offset:offset+chunk],None if given is None else given[offset:offset+chunk])
        if torch.is_grad_enabled() and h.device.type != "cpu":
            value = checkpoint(project, *args, use_reentrant=False)
        else:
            value = project(*args)
        lp,top,idx,entropy=value;lps.append(lp)
        if use_topk:tops.append(top);indices.append(idx)
        if calculate_entropy:entropies.append(entropy)
    result={'log_probs':torch.cat(lps).reshape(b,r)}
    if use_topk:
        result['topk_logps']=torch.cat(tops).reshape(b,r,-1)
        if given is None:result['topk_indices']=torch.cat(indices).reshape(b,r,-1)
    if calculate_entropy:result['entropys']=torch.cat(entropies).reshape(b,r)
    return result

def install_model(model,chunk=256):
    if getattr(model,'_rl_chunked_projection_installed',False):return
    native=model.forward
    def forward(self,*args,rl_responses=None,rl_temperature=1.,rl_distill_topk=None,rl_topk_indices=None,rl_calculate_entropy=False,**kwargs):
        if rl_responses is None:return native(*args,**kwargs)
        assert not args and not kwargs.get('use_cache',False)
        kwargs['return_dict']=True
        hidden=self.model(**kwargs).last_hidden_state
        return project_response(hidden,rl_responses,self.lm_head,rl_temperature,rl_distill_topk,rl_topk_indices,chunk,rl_calculate_entropy)
    model.forward=types.MethodType(forward,model);model._rl_chunked_projection_installed=True

def cpu_test():
    import copy,json
    from torch.utils.checkpoint import DefaultDeviceType
    DefaultDeviceType.set_device_type('cpu')
    from transformers import Qwen2Config,Qwen2ForCausalLM
    torch.set_num_threads(2);torch.manual_seed(42)
    c=Qwen2Config(vocab_size=127,hidden_size=32,intermediate_size=64,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,tie_word_embeddings=True,attention_dropout=0)
    original=Qwen2ForCausalLM(c).float();chunked=copy.deepcopy(original);install_model(chunked,7)
    ids=torch.randint(0,127,(2,23));responses=ids[:,-13:];mask=torch.ones_like(ids);mask[1,:3]=0
    pos=(mask.cumsum(-1)-1).clamp_min(0);kwargs={'input_ids':ids,'attention_mask':mask,'position_ids':pos,'use_cache':False}
    logits=original(**kwargs).logits.float()[:,-14:-1]/.8;norm=torch.logsumexp(logits,-1,keepdim=True)
    lp=logits.gather(-1,responses.unsqueeze(-1)).squeeze(-1)-norm.squeeze(-1)
    top,indices=torch.topk(logits,17,-1);top=top-norm
    entropy=norm.squeeze(-1)-(torch.softmax(logits,dim=-1)*logits).sum(-1)
    actual=chunked(**kwargs,rl_responses=responses,rl_temperature=.8,rl_distill_topk=17,rl_calculate_entropy=True)
    assert torch.equal(actual['topk_indices'],indices)
    value_error=max((actual['log_probs']-lp).abs().max().item(),(actual['topk_logps']-top).abs().max().item(),(actual['entropys']-entropy).abs().max().item())
    weights=torch.randn_like(top);coeff=torch.randn_like(lp)
    (lp*coeff+ (top*weights).sum(-1)+.13*entropy).mean().backward()
    (actual['log_probs']*coeff+(actual['topk_logps']*weights).sum(-1)+.13*actual['entropys']).mean().backward()
    gradient_error=max((p.grad-q.grad).abs().max().item() for p,q in zip(original.parameters(),chunked.parameters()))
    assert value_error<2e-6 and gradient_error<3e-6,(value_error,gradient_error)
    with torch.no_grad():
        teacher=chunked(**kwargs,rl_responses=responses,rl_temperature=.8,rl_topk_indices=indices)
        assert torch.allclose(teacher['topk_logps'],top,atol=2e-6,rtol=1e-6)
        old=chunked(**kwargs,rl_responses=responses,rl_temperature=.8,rl_calculate_entropy=True)
        assert torch.allclose(old['log_probs'],lp,atol=2e-6,rtol=1e-6) and torch.allclose(old['entropys'],entropy,atol=2e-6,rtol=1e-6)
        plain=chunked(**kwargs).logits
        assert torch.equal(plain,original(**kwargs).logits)
    print(json.dumps({'pass':True,'projection_value_max_abs_error':value_error,'gradient_max_abs_error':gradient_error,
        'shared_student_indices_teacher_scoring':'pass','normal_forward_unchanged':'bit exact','native_old_log_prob_entropy_path':'pass',
        'scope':'CPU, exact full-vocabulary normalization, response alignment, tied weights, left padding, temperature0.8; NPU/FSDP still required'}))

if __name__=='__main__':cpu_test()
