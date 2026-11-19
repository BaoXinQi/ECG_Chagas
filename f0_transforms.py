"""Availability-aware100Hz transforms; no labels/source used for augmentation.

SSL.hidden M differs from physical availability A. Weak-view RNG is keyed by
record identity/view/study seed, independent of batch boundaries.
"""
from __future__ import annotations

import math
import hashlib
import json
import copy
import torch


TRANSFORM_SPEC = {
    'version':'cnn_full_v3','input':'Bx12x1000 physicalmV float32','sample_rate_hz':100,
    'std_guard_mV':1e-6,'statistics':'perlead visible/full-valid mean, common12lead centered population std',
    'SSL':'25sample blocks; about50percent valid; target shares visible-only statistics; AincludesSSLhiddenM',
    'order':'normalize -> shared crop/shift(strong only) -> gain -> baseline -> bandlimited Gaussian; no postnormalization',
    'strong':{'crop_min_seconds':5.65,'shift_max_samples':100,'gain':[.8,1.2],
              'baseline_probability':.5,'baseline_hz':[.1,.5],'baseline_RMS_ratio':[0.,.05],
              'noise_probability':.5,'noise_hz':[1.,40.],'noise_SNR_dB':[20.,35.]},
    'weak':{'crop':False,'shift':False,'gain':[.95,1.05],
            'baseline_probability':.5,'baseline_hz':[.1,.5],'baseline_RMS_ratio':[0.,.01],
            'noise_probability':.5,'noise_hz':[1.,40.],'noise_SNR_dB':[30.,40.]},
    'weak_RNG':'sha256(canonicalJSON[chagas_cnn_full_v3,weak,study_seed,str(record_id),view_index]), first8bytes little-endian modulo2**63-1; CPUtorch.Generator perrecord',
    'noise':'Gaussian rFFT on1000point100Hz grid, bins1to40Hz inclusive, then support-gated; actual discrete RMS normalized',
    'noise_boundary':'Finite support gating introduces spectral leakage;1to40Hz describes pre-window Gaussian spectrum, not an impossible simultaneous compact-time/perfect-frequency support.',
    'RMS_reference':'After-gain clean RMS over12leads and retained support; baseline and noise each relative to clean, never to each other',
    'lead_synchrony':'All geometry, gain, baseline and noise shared across12leads',
    'fallback':'None; degenerate raw/component RMS raises with record/phase; no sample deletion, remasking or sigma replacement',
    'original_view':'Full-valid normalization only; no augmentation','clipping':'none added'}

VIEW_SPEC = {
    'version':'chagas_cnn_full_v3','view_indices':[0,1,2,3],
    'original':{'view_index':0,'normalization':'Perlead full-valid mean plus one shared12lead population std',
                'augmentation':False,'availability':'Original observed support; zero padding'},
    'weak_view_indices':[1,2,3],'weak_recipe':copy.deepcopy(TRANSFORM_SPEC['weak']),
    'weak_operation_order':'full-valid normalization -> gain -> baseline -> bandlimited noise; no crop/shift/postrenormalization',
    'sample_rate_hz':100,'target_samples':1000,'std_guard_mV':1e-6,
    'seed_json':['chagas_cnn_full_v3','weak','<integer study_seed>','<str(record_id)>','<integer view_index>'],
    'canonical_JSON':'ensure_ascii=True, separators comma/colon, allow_nan=False',
    'seed_digest':'SHA256 first8bytes little-endian unsigned modulo(2**63-1)',
    'rng':'CPUtorch.Generator seeded independently for each record/view; no global RNG consumed',
    'draw_order':['gain_uniform','baseline_active_uniform','frequency_uniform','phase_uniform',
                  'baseline_ratio_uniform','noise_active_uniform','snr_uniform','Gaussian1000'],
    'noise_spectrum':'1000point100Hz rFFT bins1..40Hz inclusive before support window',
    'RMS_reference':'Aftergain clean RMS over12leads and actual support; baseline/noise each use this reference',
    'batch_invariance':'Perrecord seed/random draws exact. FFT/numerical kernels can vary across batch plans/hardware; CPU transformed-value checks atol=rtol=1e-6, GPU tolerance requires root finite check. Not a crosshardware bitwise claim.',
    'CDF_policy':'Reference and OOF use identical view protocol; fit separate CDF for each view',
    'no_source_or_clinical_label_in_seed':True}


class TransformError(FloatingPointError):
    def __init__(self, message, diagnostic=None):
        self.diagnostic = diagnostic or {}
        super().__init__(f"{message}; diagnostic={self.diagnostic}")


def _error(reason, bad, start, count, record_ids, *, phase, **extra):
    rows = bad.nonzero(as_tuple=False).flatten().detach().cpu().tolist()
    ids = list(record_ids) if record_ids is not None else None
    diagnostic = {"phase": phase, "batch_rows": rows,
                  "record_ids": [str(ids[i]) for i in rows] if ids is not None else rows,
                  "valid_start": start[bad].detach().cpu().tolist(),
                  "valid_samples": count[bad].detach().cpu().tolist(), **extra}
    raise TransformError(reason, diagnostic)


def _support(x, valid_start, valid_samples, record_ids=None, phase="transform"):
    if x.dtype != torch.float32 or x.ndim != 3 or tuple(x.shape[1:]) != (12, 1000) or len(x) == 0:
        raise ValueError("Expected nonempty float32 Bx12x1000 batch")
    start = torch.as_tensor(valid_start, device=x.device)
    count = torch.as_tensor(valid_samples, device=x.device)
    if start.shape != (len(x),) or count.shape != (len(x),):
        raise ValueError("valid_start/valid_samples must be length B")
    if start.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8) or count.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError("Valid intervals must use integer tensors")
    start, count = start.long(), count.long()
    if record_ids is not None and len(record_ids) != len(x):
        raise ValueError("record_ids must be length B")
    bad = (start < 0) | (count < 1) | (start + count > x.shape[-1])
    if bad.any():
        _error("Invalid valid interval", bad, start, count, record_ids, phase=phase)
    bad = ~torch.isfinite(x).flatten(1).all(dim=1)
    if bad.any():
        _error("Nonfinite cached waveform", bad, start, count, record_ids, phase=phase)
    positions = torch.arange(x.shape[-1], device=x.device)[None, :]
    valid = (positions >= start[:, None]) & (positions < (start + count)[:, None])
    return start, count, valid[:, None, :]


@torch.no_grad()
def make_block_mask(valid_start, valid_samples, generator, *, length=1000, block_samples=25):
    """Return Bx1xL bool; ties in closest prefix select fewer blocks.

    Random keys give independent permutations for variable-length rows. Stable
    sorting defines the exceptionally rare key tie without additional RNG.
    """
    if length != 1000 or block_samples != 25:
        raise ValueError("CNN100 fixes length1000 and block_samples25")
    start = torch.as_tensor(valid_start)
    count = torch.as_tensor(valid_samples, device=start.device)
    if start.ndim != 1 or count.shape != start.shape or len(start) == 0:
        raise ValueError("Expected nonempty length-B valid interval vectors")
    if start.dtype.is_floating_point or count.dtype.is_floating_point:
        raise ValueError("Valid intervals must be integer")
    start, count = start.long(), count.long()
    if ((start < 0) | (count <= block_samples) | (start + count > length)).any():
        raise ValueError("SSL requires a valid interval containing at least two blocks")
    max_blocks = math.ceil(length / block_samples)
    block = torch.arange(max_blocks, device=start.device)[None, :]
    sizes = (count[:, None] - block * block_samples).clamp(min=0, max=block_samples)
    n_blocks = (count + block_samples - 1) // block_samples
    keys = torch.rand((len(start), max_blocks), device=start.device, generator=generator)
    keys = keys.masked_fill(sizes == 0, float("inf"))
    permutation = keys.argsort(dim=1, stable=True)
    prefix_samples = sizes.gather(1, permutation).cumsum(1)
    distances = (prefix_samples - ((count + 1) // 2)[:, None]).abs()
    prefix_index = torch.arange(max_blocks, device=start.device)[None, :]
    distances = distances.masked_fill(prefix_index >= (n_blocks - 1)[:, None], length + 1)
    selected_count = distances.argmin(dim=1) + 1
    rank = torch.empty_like(permutation)
    rank.scatter_(1, permutation, prefix_index.expand_as(permutation))
    selected_blocks = rank < selected_count[:, None]
    position = torch.arange(length, device=start.device)[None, :]
    local = position - start[:, None]
    valid = (local >= 0) & (local < count[:, None])
    index = (local // block_samples).clamp(0, max_blocks - 1)
    return (valid & selected_blocks.gather(1, index))[:, None, :]


def _normalized(x, valid, visible, start, count, record_ids, phase):
    number_visible = visible.sum(dim=2, keepdim=True)
    bad = number_visible.flatten() == 0
    if bad.any():
        _error("No visible valid samples", bad, start, count, record_ids, phase=phase)
    weight = visible.to(torch.float32)
    means = (x * weight).sum(dim=-1, keepdim=True) / number_visible
    centered = x - means
    visible_centered = torch.where(visible, centered, torch.zeros((), device=x.device))
    variance = visible_centered.square().sum(dim=(1, 2), keepdim=True) / (12 * number_visible)
    std = variance.sqrt()
    bad = ~torch.isfinite(std.flatten()) | (std.flatten() < 1e-6)
    if bad.any():
        # Support intervals contain only sample indices, never patient waves.
        # They reconstruct the precise failed mask even without an RNG dump.
        support = (valid & ~visible)[bad, 0].detach().cpu()
        intervals = []
        for row in support:
            edges = torch.diff(torch.cat((torch.zeros(1, dtype=torch.int8), row.to(torch.int8),
                                         torch.zeros(1, dtype=torch.int8))))
            begins = (edges == 1).nonzero(as_tuple=False).flatten().tolist()
            ends = (edges == -1).nonzero(as_tuple=False).flatten().tolist()
            intervals.append([[a, b] for a, b in zip(begins, ends)])
        _error("Nonfinite or degenerate visible/full-valid standard deviation", bad, start, count, record_ids,
               phase=phase, std_mV=std[bad].flatten().detach().cpu().tolist(),
               visible_samples=number_visible[bad].flatten().detach().cpu().tolist(),
               masked_intervals_samples_half_open=intervals)
    target = torch.where(valid, centered / std, torch.zeros((), dtype=x.dtype, device=x.device))
    if not torch.isfinite(target).all():
        bad = ~torch.isfinite(target).flatten(1).all(dim=1)
        _error("Nonfinite normalized target", bad, start, count, record_ids, phase=phase)
    return target, means, std


@torch.no_grad()
def prepare_ssl_batch(waveform, valid_start, valid_samples, generator, record_ids=None):
    start, count, valid = _support(waveform, valid_start, valid_samples, record_ids, "SSL")
    masked = make_block_mask(start, count, generator)
    visible = valid & ~masked
    target, means, std = _normalized(waveform, valid, visible, start, count, record_ids, "SSL")
    encoder_input = torch.where(masked, torch.zeros((), dtype=target.dtype, device=target.device), target)
    return {"input": encoder_input, "target": target, "masked_valid": masked,
            "visible_valid": visible, "valid": valid, "available": valid.float(), "means": means, "std": std,
            "masked_samples": masked.sum(dim=(1, 2))}


def masked_mse(reconstruction, target, masked_valid):
    if reconstruction.dtype != torch.float32 or target.dtype != torch.float32 or reconstruction.shape != target.shape:
        raise ValueError("Reconstruction/target must have equal float32 Bx12x1000 shapes")
    if reconstruction.ndim != 3 or tuple(reconstruction.shape[1:]) != (12, 1000):
        raise ValueError("Expected Bx12x1000 reconstruction")
    if masked_valid.dtype != torch.bool or masked_valid.shape != (len(target), 1, target.shape[-1]):
        raise ValueError("Expected bool Bx1x1000 masked support")
    counts = masked_valid.sum(dim=(1, 2))
    if (counts == 0).any():
        raise ValueError("Every SSL record requires a nonempty masked support")
    if not torch.isfinite(reconstruction).all() or not torch.isfinite(target).all():
        raise FloatingPointError("Nonfinite SSL reconstruction or target")
    differences = torch.where(masked_valid, reconstruction - target, torch.zeros((), device=target.device))
    return (differences.square().sum(dim=(1, 2)) / (12 * counts)).mean()


@torch.no_grad()
def normalize_supervised_batch(waveform, valid_start, valid_samples, record_ids=None):
    start, count, valid = _support(waveform, valid_start, valid_samples, record_ids, 'supervised')
    normalized,means,std=_normalized(waveform,valid,valid,start,count,record_ids,'supervised')
    return {'input':normalized,'available':valid.float(),'means':means,'std':std,
            'valid_start':start,'valid_samples':count}


def weak_seed(record_id,study_seed,view_index):
    if type(view_index) is not int or view_index not in (1,2,3) or type(study_seed) is not int or not str(record_id):
        raise ValueError('Weak views require record_id, integer study_seed and view_index1..3')
    message=json.dumps(['chagas_cnn_full_v3','weak',study_seed,str(record_id),view_index],
                       ensure_ascii=True,separators=(',',':'),allow_nan=False)
    return int.from_bytes(hashlib.sha256(message.encode('utf8')).digest()[:8],'little')%(2**63-1)


def _draw_noise(n,device,generator):
    result={key:torch.rand((n,1,1),device=device,generator=generator)
            for key in ('gain','baseline_active','frequency','phase','baseline_ratio','noise_active','snr')}
    result['gaussian']=torch.randn((n,1,1000),device=device,generator=generator)
    return result


def _weak_draws(ids,study_seed,view_index,device):
    rows=[];seeds=[]
    for record_id in ids:
        seed=weak_seed(record_id,study_seed,view_index);seeds.append(seed)
        rows.append(_draw_noise(1,torch.device('cpu'),torch.Generator().manual_seed(seed)))
    draws={key:torch.cat([row[key] for row in rows],dim=0).to(device) for key in rows[0]}
    return draws,seeds


def _rms(wave,support):
    return (torch.where(support,wave,torch.zeros((),device=wave.device)).square().sum((1,2),keepdim=True)
            /(wave.shape[1]*support.sum((1,2),keepdim=True))).sqrt()


def _require_rms(rms,start,count,ids,phase,kind):
    bad=~torch.isfinite(rms.flatten())|(rms.flatten()<=1e-12)
    if bad.any():
        _error('Nonfinite/degenerate augmentation RMS',bad,start,count,ids,phase=phase,
               component=kind,RMS=rms[bad].flatten().detach().cpu().tolist())


@torch.no_grad()
def augment_supervised_batch(normalized,valid_start,valid_samples,generator=None,*,view='strong',
                             record_ids=None,study_seed=None,view_index=None,return_components=False):
    start,count,valid=_support(normalized,valid_start,valid_samples,record_ids,'augmentation_'+view)
    if view not in ('strong','weak','clean'):raise ValueError('Unknown augmentation view')
    if view=='clean':
        return {'input':torch.where(valid,normalized,torch.zeros((),device=normalized.device)),
                'available':valid.float(),'metadata':{'view':'clean','augmented':False}}
    n,_,length=normalized.shape;device=normalized.device
    position=torch.arange(length,device=device)[None,None,:]
    seeds=None
    if view=='strong':
        if generator is None:raise ValueError('Strong augmentation requires private device-local Generator')
        def uniform(a,b):return a+(b-a)*torch.rand((n,1,1),device=device,generator=generator)
        minimum=torch.minimum(count,torch.full_like(count,565))[:,None,None]
        retained=(minimum+(count[:,None,None]-minimum)*uniform(0.,1.)).floor().long().clamp(min=1)
        crop_start=start[:,None,None]+(uniform(0.,1.)*(count[:,None,None]-retained+1)).floor().long()
        spare=length-retained
        bound=torch.minimum(torch.full_like(spare,100),spare//2)
        shift=(uniform(-1.,1.)*bound).round().long()
        destination=torch.minimum((spare//2+shift).clamp(min=0),spare)
        source=(position-destination+crop_start).clamp(0,length-1).long()
        support=(position>=destination)&(position<destination+retained)
        clean=torch.gather(normalized,2,source.expand(-1,12,-1))*support
        draws=_draw_noise(n,device,generator)
    else:
        if generator is not None:raise ValueError('Weak RNG must be record-keyed, not shared batch Generator')
        if record_ids is None:raise ValueError('Weak view requires stable record IDs')
        draws,seeds=_weak_draws(record_ids,study_seed,view_index,device)
        retained=count[:,None,None];crop_start=start[:,None,None];destination=crop_start
        shift=torch.zeros_like(retained);support=valid
        clean=torch.where(valid,normalized,torch.zeros((),device=device))
    spec=TRANSFORM_SPEC[view]
    gain=spec['gain'][0]+(spec['gain'][1]-spec['gain'][0])*draws['gain']
    clean=clean*gain
    clean_rms=_rms(clean,support)
    newstart=destination.flatten();newcount=retained.flatten()
    _require_rms(clean_rms,newstart,newcount,record_ids,'augmentation_'+view,'after_gain_clean')
    frequency=.1+.4*draws['frequency'];phase=2*torch.pi*draws['phase']
    sine=torch.sin(2*torch.pi*frequency*position/100.+phase)*support
    sine_rms=_rms(sine,support)
    _require_rms(sine_rms,newstart,newcount,record_ids,'augmentation_'+view,'baseline_sine')
    baseline_ratio=spec['baseline_RMS_ratio'][1]*draws['baseline_ratio']
    baseline_active=draws['baseline_active']<.5
    baseline=sine*(clean_rms*baseline_ratio/sine_rms)*baseline_active
    spectrum=torch.fft.rfft(draws['gaussian'],dim=-1)
    frequencies=torch.fft.rfftfreq(length,d=.01,device=device)
    band=(frequencies>=1.)&(frequencies<=40.)
    filtered=torch.fft.irfft(spectrum*band,n=length,dim=-1)
    raw_noise=filtered*support
    noise_rms=_rms(raw_noise,support)
    _require_rms(noise_rms,newstart,newcount,record_ids,'augmentation_'+view,'bandlimited_Gaussian')
    snr=spec['noise_SNR_dB'][0]+(spec['noise_SNR_dB'][1]-spec['noise_SNR_dB'][0])*draws['snr']
    noise_active=draws['noise_active']<.5
    noise=raw_noise*(clean_rms/(10.**(snr/20.))/noise_rms)*noise_active
    output=(clean+baseline+noise)*support
    metadata={'view':view,'valid_start':newstart,'valid_samples':newcount,'crop_start':crop_start.flatten(),
              'shift':shift.flatten(),'gain':gain.flatten(),'baseline_active':baseline_active.flatten(),
              'baseline_frequency_hz':frequency.flatten(),'baseline_phase':phase.flatten(),
              'baseline_RMS_ratio':baseline_ratio.flatten(),'noise_active':noise_active.flatten(),
              'noise_SNR_dB':snr.flatten(),'weak_rng_seeds':seeds}
    result={'input':output,'available':support.float(),'metadata':metadata}
    if return_components:result['components']={'clean':clean,'baseline':baseline,'noise':noise,
                                              'pre_window_bandlimited_noise':filtered,'support':support}
    return result


def make_weak_view(normalized,valid_start,valid_samples,record_ids,study_seed,view_index,*,return_components=False):
    return augment_supervised_batch(normalized,valid_start,valid_samples,view='weak',record_ids=record_ids,
                                    study_seed=study_seed,view_index=view_index,return_components=return_components)
