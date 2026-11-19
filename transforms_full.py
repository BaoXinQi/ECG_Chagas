"""Preserve every F0 draw/component; PL replaces only the final Gaussian noise."""
import copy,hashlib
from pathlib import Path
import torch
import f0_transforms as base

BASE_TRANSFORMS_SHA='66f48d191aed139439d0738ddffa730c83af7c4da0535956e2370f15901a7c0f'
normalize_supervised_batch=base.normalize_supervised_batch
prepare_ssl_batch=base.prepare_ssl_batch
masked_mse=base.masked_mse
make_block_mask=base.make_block_mask
TransformError=base.TransformError
TRANSFORM_SPEC=copy.deepcopy(base.TRANSFORM_SPEC)
VIEW_SPEC=copy.deepcopy(base.VIEW_SPEC)


def transform_metadata(role):
 return {'base_F0_transforms_sha256':BASE_TRANSFORMS_SHA,'role':role,'base_spec':copy.deepcopy(base.TRANSFORM_SPEC),
  'powerline_replacement':{'active':role=='PL','probability':.5,'SNR_dB':[20,35],
   'fundamental_Hz':[50,60],'detuning_Hz':[-.2,.2],'harmonics':[1,2,3],'amplitudes':[1,.5,1/3],
   'phases':'Three independent uniform[0,2pi); common across12leads','sampling':'Direct100Hz evaluation, intentional aliasing',
   'RMS':'Actual retained-support totalharmonic RMS relative to aftergain clean','RNG':'Separate checkpointed PL generator; all F0 Gaussian draws retained even though discarded',
   'normalization':'No postnormalization'}}


@torch.no_grad()
def augment_supervised_batch(normalized,valid_start,valid_samples,generator=None,*,role,pl_generator=None,
                             view='strong',record_ids=None,study_seed=None,view_index=None,return_components=False):
 if role not in ['PL','LAST','DEMO']:raise ValueError('Unknown contrast transform role')
 if hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest()!=BASE_TRANSFORMS_SHA:raise ValueError('Frozen F0 transforms changed')
 original=base.augment_supervised_batch(normalized,valid_start,valid_samples,generator,view=view,record_ids=record_ids,
  study_seed=study_seed,view_index=view_index,return_components=return_components or role=='PL')
 if role!='PL' or view!='strong':return original
 if pl_generator is None:raise ValueError('PL requires a separate checkpointed device-local generator')
 components=original['components'];clean=components['clean'];support=components['support'];metadata=original['metadata'];n=len(clean)
 device=clean.device;draw=torch.rand((n,5),device=device,generator=pl_generator)
 nominal=torch.where(draw[:,0]<.5,50.,60.);delta=-.2+.4*draw[:,1];fundamental=nominal+delta;phases=2*torch.pi*draw[:,2:]
 time=torch.arange(clean.shape[-1],device=device,dtype=torch.float32)[None,None,:]/100.
 raw=torch.zeros((n,1,clean.shape[-1]),device=device,dtype=torch.float32)
 for k,amplitude in enumerate([1.,.5,1/3],1):
  raw+=amplitude*torch.sin(2*torch.pi*(k*fundamental[:,None,None])*time+phases[:,k-1,None,None])
 raw=raw*support;rms=base._rms(raw,support);clean_rms=base._rms(clean,support)
 base._require_rms(rms,metadata['valid_start'],metadata['valid_samples'],record_ids,'augmentation_PL','total_harmonic_noise')
 snr=metadata['noise_SNR_dB'][:,None,None];active=metadata['noise_active'][:,None,None]
 noise=raw*(clean_rms/(10.**(snr/20.))/rms)*active
 result={'input':(clean+components['baseline']+noise)*support,'available':original['available'],
  'metadata':{**metadata,'noise_type':'powerline_harmonics_100Hz_aliased','powerline_nominal_Hz':nominal,
   'powerline_detuning_Hz':delta,'powerline_fundamental_Hz':fundamental,'powerline_phases':phases}}
 if return_components:result['components']={**components,'noise':noise,'discarded_F0_gaussian_noise':components['noise'],'pre_window_powerline_noise':raw}
 return result
