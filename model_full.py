"""Three explicit F0 single-factor wrappers; every original state key survives."""
import copy,hashlib
from pathlib import Path
import torch
from torch import nn
import f0_model as base

BASE_MODEL_SHA='6b7f06a6180c80d73732d1fe7f3123fee98aba8ff512f409bc86aae6010bed82'
ROLES=('PL','LAST','DEMO')
FILM_INIT_SEED=20261110+7919


def state_sha(state):
 h=hashlib.sha256()
 for name,value in sorted(state.items()):
  x=value.detach().cpu().contiguous();h.update(name.encode());h.update(str(x.dtype).encode());h.update(str(tuple(x.shape)).encode());h.update(x.numpy().tobytes())
 return h.hexdigest()


class ContrastReadout(nn.Module):
 def __init__(self,original,role):
  super().__init__();self.role=role
  self.block3=original.block3;self.block4=original.block4;self.fusion=original.fusion
  if role=='DEMO':
   # This independent initialization neither consumes nor reseeds training RNG.
   with torch.random.fork_rng(devices=[]):
    torch.random.default_generator.manual_seed(FILM_INIT_SEED)
    self.film=nn.Sequential(nn.Linear(4,32),nn.GELU(),nn.Linear(32,512))
   nn.init.zeros_(self.film[-1].weight);nn.init.zeros_(self.film[-1].bias)

 def forward(self,features,demographics=None,demographic_any_observed=None):
  with torch.autocast(device_type=features['block4'].device.type,enabled=False):
   a=self.block3(base.weighted_gap(features['block3'],features['mask3']))
   b=self.block4(base.weighted_gap(features['block4'],features['mask4']))
   if self.role=='LAST':a=a*0.
   z=torch.cat((a,b),dim=1)
   if self.role=='DEMO':
    if demographics is None:raise ValueError('DEMO requires explicit bound demographic vectors')
    d=demographics.to(device=z.device,dtype=torch.float32)
    if d.shape!=(len(z),4) or not torch.isfinite(d).all():raise ValueError('Expected finite Bx4 demographic vector')
    flags=d[:,2:]
    if not ((flags==0)|(flags==1)).all():raise ValueError('Demographic missing flags must be binary')
    observed=~(flags.bool().all(dim=1))
    if demographic_any_observed is not None:
     supplied=demographic_any_observed.to(device=z.device,dtype=torch.bool)
     if supplied.shape!=(len(z),) or not torch.equal(supplied,observed):raise ValueError('Demographic observed mask differs from missing flags')
    gamma,beta=self.film(d).chunk(2,dim=1)
    changed=(1+gamma)*z+beta
    z=torch.where(observed[:,None],changed,z)
   return self.fusion(z).squeeze(-1)


class ContrastModel(base.ChagasCNNFull):
 def __init__(self,role):
  if role not in ROLES:raise ValueError('Unknown F0 contrast role')
  super().__init__();self.role=role;self.readout=ContrastReadout(self.readout,role)
 def forward_supervised(self,x,available,demographics=None,demographic_any_observed=None):
  return self.readout(self.encode(x,available),demographics,demographic_any_observed)
 def forward(self,x,available,demographics=None,demographic_any_observed=None):
  return self.forward_supervised(x,available,demographics,demographic_any_observed)


def build_model(role):
 if hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest()!=BASE_MODEL_SHA:raise ValueError('Frozen F0 model source changed')
 return ContrastModel(role)


def strict_load_ssl_parent(model,state):
 """Load every F0 tensor exactly; only new identity-initialized FiLM may be absent."""
 original=state['model'] if isinstance(state,dict) and 'model' in state else state
 wanted=model.state_dict();extra=sorted(set(wanted)-set(original));unexpected=sorted(set(original)-set(wanted))
 allowed=sorted(k for k in wanted if k.startswith('readout.film.')) if model.role=='DEMO' else []
 if unexpected or extra!=allowed:raise ValueError('Unexpected parent/child state schema')
 for key,value in original.items():
  if value.shape!=wanted[key].shape or value.dtype!=wanted[key].dtype:raise ValueError('Shared tensor schema changed:'+key)
 loaded=model.load_state_dict(original,strict=False)
 if sorted(loaded.missing_keys)!=allowed or loaded.unexpected_keys:raise ValueError('Partial parent loading outside allowed FiLM')
 current=model.state_dict()
 if not all(torch.equal(value,current[key]) for key,value in original.items()):raise ValueError('Shared parent tensor changed during loading')
 identity=True
 if model.role=='DEMO':
  identity=bool(torch.count_nonzero(model.readout.film[-1].weight)==0 and torch.count_nonzero(model.readout.film[-1].bias)==0)
  if not identity:raise ValueError('FiLM must be identity initialized')
 common={key:current[key] for key in original}
 sub=lambda prefix:{key[len(prefix)+1:]:value for key,value in common.items() if key.startswith(prefix+'.')}
 return {'common_model_sha256':state_sha(common),'shared_encoder_sha256':state_sha(sub('encoder')),
  'shared_readout_sha256':state_sha(sub('readout')),'shared_decoder_sha256':state_sha(sub('decoder')),
  'added_state_keys':extra,'identity_initialized_extra':identity,'all_common_tensors_bitwise_equal':True,
  'film_hidden_initialization_seed':FILM_INIT_SEED if model.role=='DEMO' else None}


def model_metadata(model):
 info=base.model_metadata(model);counts=info['parameters_by_module'];role=model.role
 inactive_branch=sum(p.numel() for p in model.readout.block3.parameters()) if role=='LAST' else 0
 inactive_fusion=128*128 if role=='LAST' else 0
 inactive=inactive_branch+inactive_fusion
 branches={name:sum(p.numel() for p in getattr(model.readout,name).parameters()) for name in ['block3','block4','fusion']}
 if role=='DEMO':branches['film']=sum(p.numel() for p in model.readout.film.parameters())
 description={'PL':info['readout'],'LAST':'F0 stored dual-shaped readout; projected Block3 vector gated tozero, Block4 plus originalfusion active',
  'DEMO':'F0 projected Block3/Block4 concat256 -> identity-initialized demographic FiLM -> originalfusion'}[role]
 return {**info,'contrast_role':role,'age_sex':role=='DEMO','readout':description,'base_F0_model_sha256':BASE_MODEL_SHA,
  'stored_parameters':sum(counts.values()),'stored_inference_parameters':counts['encoder']+counts['readout'],
  'inactive_inference_parameters':inactive,'effective_inference_parameters':counts['encoder']+counts['readout']-inactive,
  'effective_HEAD_parameters':counts['readout']-inactive,'effective_JOINT_parameters':counts['encoder']+counts['readout']-inactive,
  'readout_parameters_by_branch':branches,'LAST_rule':'Block3 projected128 exactly zero before concat; stored branch and fusion shapes retained' if role=='LAST' else None,
  'DEMO_rule':{'features':['age_imputed/100','sex_imputed','age_missing','sex_missing'],'film':'Linear4to32/GELU/Linear32to512 gamma,beta beforefusion',
   'identity_initialization':'Only finalFiLM output weight/bias zero; hidden independent seeded nonzero defaults','both_missing':'Exact ECG-only identity fallback','FiLM_dropout':False,'FiLM_BN':False} if role=='DEMO' else None,
  'parameter_boundary':'Stored includes SSL decoder; effective excludes decoder at inference and mathematically zero-gated LAST branch/first128 fusion columns.'}
