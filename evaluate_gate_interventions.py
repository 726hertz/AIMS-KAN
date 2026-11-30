"""Checkpoint-only, paired interventions on M_KAN.branch_gate outputs.

Place this script at the original model project root. It imports the existing
models.TimeKAN and data_provider; it does not edit, train, or save the model.
Original gates are cached before intervention. Shuffling changes the sample
axis while preserving variable, latent channel, fusion layer, and scale.
"""
from __future__ import annotations

import argparse
import ast
from collections.abc import Mapping
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader, SequentialSampler

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT))


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def config_from_log(path):
    text = Path(path).read_text(encoding='utf-8-sig', errors='replace')
    lines = [line.strip() for line in text.splitlines()
             if line.strip().startswith('Namespace(')]
    if len(lines) != 1:
        raise ValueError('Use a log containing exactly one complete full-model Namespace')
    node = ast.parse(lines[0], mode='eval').body
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.func.id != 'Namespace':
        raise ValueError('Invalid Namespace in the training log')
    if node.args or any(item.arg is None for item in node.keywords):
        raise ValueError('Only literal keyword values are accepted')
    values = {item.arg: ast.literal_eval(item.value) for item in node.keywords}
    scores = re.findall(r'\bmse:\s*([-+0-9.eE]+)', text)
    if scores:
        values['expected_clean_mse'] = {'full': float(scores[-1])}
    return values


def register_original_arguments(parser, path):
    """Read literal argparse definitions without importing/executing run.py."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError('Place this script beside the original run.py, or use --config')
    tree = ast.parse(path.read_text(encoding='utf-8-sig'))
    destinations = set()
    safe_types = {'str': str, 'int': int, 'float': float, 'bool': bool}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == 'add_argument' and isinstance(node.func.value, ast.Name)
                and node.func.value.id == 'parser'):
            continue
        flags = [ast.literal_eval(value) for value in node.args]
        if not flags or any(not isinstance(flag, str) for flag in flags):
            raise ValueError('Unsupported argument definition in run.py')
        if any(flag in parser._option_string_actions for flag in flags):
            continue
        kwargs = {}
        for keyword in node.keywords:
            if keyword.arg is None:
                raise ValueError('Dynamic argparse definitions require --config instead')
            if keyword.arg == 'type':
                if not isinstance(keyword.value, ast.Name) or keyword.value.id not in safe_types:
                    raise ValueError('Non-literal argument type requires --config instead')
                kwargs['type'] = safe_types[keyword.value.id]
            elif keyword.arg == 'required':
                kwargs['required'] = False
            else:
                kwargs[keyword.arg] = ast.literal_eval(keyword.value)
        action = parser.add_argument(*flags, **kwargs)
        destinations.add(action.dest)
    return destinations


def inferred_checkpoint(cfg):
    if not getattr(cfg, 'model_id', None):
        raise ValueError('Supply --model_id in direct-argument mode, or --checkpoint with --config')
    setting = '{}_{}_{}_{}_{}_sl{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_fc{}_eb{}_dt{}_{}_{}'.format(
        cfg.task_name, cfg.model_id, getattr(cfg, 'comment', 'none'), cfg.model, cfg.data,
        cfg.seq_len, cfg.pred_len, cfg.d_model, cfg.n_heads, cfg.e_layers, cfg.d_layers,
        cfg.d_ff, cfg.factor, cfg.embed, getattr(cfg, 'distil', True), getattr(cfg, 'des', 'Exp'), 0)
    return Path(getattr(cfg, 'checkpoints', './checkpoints/')) / setting / 'checkpoint.pth'


def make_config(values):
    defaults = dict(task_name='long_term_forecast', model='TimeKAN', features='M',
        target='OT', freq='h', embed='timeF', seasonal_patterns='Monthly',
        label_len=0, n_heads=4, d_layers=1, d_ff=32, moving_avg=25, factor=1,
        channel_independence=1, use_norm=1, use_future_temporal_feature=0,
        kan_alpha=0.25, kan_beta=1.75, freq_mask_mode='learnable_soft',
        freq_mask_cutoff=0.5, freq_mask_slope=4.0, spectral_scale_mode='fine',
        branch_fusion_mode='adaptive', output_attention=False, inverse=False,
        num_workers=0, batch_size=32, seed=2021, use_amp=False,
        input_intervention='none', eval_snr_db=None, freq_behavior_mode='learned',
        freq_behavior_seed=0, freq_behavior_sweep=False, ablation=None, ablate_spectral_routing=False,
        ablate_residual_shrink=False, ablate_cross_scale_injection=False)
    defaults.update({k: v for k, v in values.items()
                     if k not in ('expected_clean_mse', 'clean_tolerance')})
    if defaults.get('spectral_scale_mode') is None:
        defaults['spectral_scale_mode'] = 'fine'
    required = ('data', 'root_path', 'data_path', 'seq_len', 'pred_len', 'enc_in',
                'c_out', 'd_model', 'e_layers', 'down_sampling_layers',
                'down_sampling_window', 'begin_order', 'dropout')
    missing = [k for k in required if k not in defaults]
    if missing:
        raise ValueError('Missing original configuration: ' + ', '.join(missing))
    defaults.setdefault('dec_in', defaults['enc_in'])
    if defaults['task_name'] != 'long_term_forecast' or defaults['features'] != 'M':
        raise ValueError('This evaluator is for multivariate M long-term forecasting')
    if defaults['model'] != 'TimeKAN':
        raise ValueError('Use --model TimeKAN for the existing models.TimeKAN implementation')
    if defaults['enc_in'] != defaults['c_out']:
        raise ValueError('M forecasting requires enc_in=c_out in this evaluator')
    if defaults['inverse']:
        raise ValueError('Use inverse=False; report errors in the original standardized test space')
    if defaults['branch_fusion_mode'] != 'adaptive':
        raise ValueError('Use the adaptive full model checkpoint, not a fixed-fusion ablation')
    if defaults['ablation'] not in (None, 'full') or any(defaults[k] for k in
            ('ablate_spectral_routing', 'ablate_residual_shrink', 'ablate_cross_scale_injection')):
        raise ValueError('Use the complete model original configuration')
    if defaults['input_intervention'] != 'none' or defaults['eval_snr_db'] is not None:
        raise ValueError('This study changes fusion gates only; inputs must be unmodified')
    if defaults['freq_behavior_mode'] != 'learned' or defaults['freq_mask_mode'] != 'learnable_soft':
        raise ValueError('Use the learned frequency configuration of the full model')
    if defaults['freq_behavior_sweep']:
        raise ValueError('Use an original full-model log, not a frequency intervention sweep log')
    if defaults['spectral_scale_mode'] != 'fine':
        raise ValueError('Use the complete model fine spectral placement')
    if defaults.get('scale_mode', 'multi') == 'single':
        raise ValueError('Use the full multi-scale model, not the factorial single-scale model')
    return SimpleNamespace(**defaults)


def load_model(Model, cfg, checkpoint, device):
    model = Model(cfg).float()
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError('Checkpoint must contain a state_dict')
    if 'state_dict' in payload:
        payload = payload['state_dict']
    elif 'model_state_dict' in payload:
        payload = payload['model_state_dict']
    if not isinstance(payload, Mapping):
        raise ValueError('Invalid state_dict')
    if payload and all(str(key).startswith('module.') for key in payload):
        payload = {key[7:]: value for key, value in payload.items()}
    try:
        model.load_state_dict(payload, strict=True)
    except RuntimeError as error:
        raise RuntimeError('Checkpoint does not match the original model/configuration. '
                           'Do not modify layer counts or use strict=False.\n' + str(error)) from error
    return model.to(device).eval()


def model_digest(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode('utf-8'))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class GateController:
    def __init__(self, model, variables, width):
        self.variables, self.width = variables, width
        self.gates = {}
        for name, module in model.named_modules():
            if all(hasattr(module, key) for key in
                   ('channel_mixer', 'temporal_mixer', 'branch_gate')):
                # The original M_KAN always uses an adaptive branch_gate and
                # has no branch_fusion_mode attribute. Ablation variants may
                # expose that attribute; honor it when present.
                if getattr(module, 'branch_fusion_mode', 'adaptive') != 'adaptive':
                    raise ValueError('All intervened fusion modules must use adaptive gates')
                self.gates[name + '.branch_gate'] = module.branch_gate
        if not self.gates:
            raise ValueError('No M_KAN.branch_gate modules found in this model')
        if len({id(gate) for gate in self.gates.values()}) != len(self.gates):
            raise ValueError('Shared gate modules need a call-site-specific evaluator')
        self.handles = [module.register_forward_hook(self._hook(name))
                        for name, module in self.gates.items()]
        self.cache_parts = {name: [] for name in self.gates}
        self.cache = {}
        self.val_sum = {name: torch.zeros(variables, width, dtype=torch.float64)
                        for name in self.gates}
        self.val_count = {name: 0 for name in self.gates}
        self.means = {}
        self.mode = 'capture_test'
        self.donors = None

    def begin_batch(self, batch_size, offset):
        self.batch_size, self.offset = batch_size, offset
        self.calls = {name: 0 for name in self.gates}

    def end_batch(self):
        wrong = {name: count for name, count in self.calls.items() if count != 1}
        if wrong:
            raise RuntimeError('Expected one call per fusion gate in each forward: ' + str(wrong))

    def _hook(self, name):
        def hook(module, inputs, output):
            expected = (self.batch_size * self.variables, self.width)
            if not isinstance(output, torch.Tensor) or tuple(output.shape) != expected:
                raise RuntimeError(f'{name}: expected gate shape {expected}, got '
                                   f'{getattr(output, "shape", None)}')
            self.calls[name] += 1
            if self.mode in ('capture_test', 'capture_val'):
                gate = output.detach().float().cpu().reshape(
                    self.batch_size, self.variables, self.width)
                if not torch.isfinite(gate).all() or gate.min() < 0 or gate.max() > 1:
                    raise RuntimeError('Gate outputs must be finite sigmoid weights in [0,1]')
                if self.mode == 'capture_test':
                    self.cache_parts[name].append(gate.clone())
                else:
                    self.val_sum[name] += gate.double().sum(dim=0)
                    self.val_count[name] += self.batch_size
                return None
            if self.mode == 'equal':
                return torch.full_like(output, 0.5)
            if self.mode == 'mean':
                gate = self.means[name].unsqueeze(0).expand(self.batch_size, -1, -1)
            elif self.mode == 'original':
                gate = self.cache[name][self.offset:self.offset + self.batch_size]
            elif self.mode == 'shuffled':
                indices = self.donors[self.offset:self.offset + self.batch_size]
                gate = self.cache[name].index_select(0, indices)
            else:
                raise RuntimeError('Unknown intervention mode: ' + self.mode)
            # Sample axis only: [B,N,D] -> [B*N,D], keeping variables and D intact.
            return gate.reshape(expected).to(device=output.device, dtype=output.dtype)
        return hook

    def finish_test(self, windows):
        for name in self.gates:
            self.cache[name] = torch.cat(self.cache_parts[name], dim=0)
            if self.cache[name].shape[0] != windows:
                raise RuntimeError('Gate cache/sample count mismatch')
        self.cache_parts.clear()

    def finish_val(self, windows):
        for name in self.gates:
            if self.val_count[name] != windows or windows <= 0:
                raise RuntimeError('Validation gate count mismatch')
            self.means[name] = (self.val_sum[name] / windows).float()

    def close(self):
        for handle in self.handles:
            handle.remove()


def predict(model, x, xm, ym, cfg, device):
    with torch.autocast(device_type=device.type, enabled=bool(cfg.use_amp and device.type == 'cuda')):
        prediction = model(x.to(device).clone(), xm.to(device), None, ym.to(device))
        if isinstance(prediction, (tuple, list)):
            prediction = prediction[0]
        return prediction[:, -cfg.pred_len:, :]


def evaluate(model, controller, loader, cfg, device):
    digest = hashlib.sha256()
    squared, absolute, elements, windows = 0.0, 0.0, 0, 0
    per_mse, per_mae = [], []
    with torch.inference_mode():
        for x, y, xm, ym in loader:
            x, y, xm, ym = (tensor.float().contiguous() for tensor in (x, y, xm, ym))
            target = y[:, -cfg.pred_len:, :]
            for tensor in (x, target, xm, ym):
                digest.update(tensor.numpy().tobytes())
            controller.begin_batch(x.shape[0], windows)
            prediction = predict(model, x, xm, ym, cfg, device)
            controller.end_batch()
            target = target.to(device)
            if prediction.shape != target.shape:
                raise RuntimeError('Prediction/target shape mismatch')
            error = (prediction - target).double()
            if not torch.isfinite(error).all():
                raise RuntimeError('Non-finite prediction/target')
            squared += error.square().sum().item()
            absolute += error.abs().sum().item()
            elements += error.numel()
            windows += x.shape[0]
            per_mse.append(error.square().mean(dim=(1, 2)).cpu().numpy())
            per_mae.append(error.abs().mean(dim=(1, 2)).cpu().numpy())
    if windows == 0:
        raise RuntimeError('The test loader evaluated no windows')
    metric = dict(mse=squared / elements, mae=absolute / elements,
                  n_windows=windows, n_elements=elements, paired_input_sha256=digest.hexdigest())
    return metric, np.concatenate(per_mse), np.concatenate(per_mae)


def validation_means(model, controller, loader, cfg, device):
    controller.mode = 'capture_val'
    windows = 0
    with torch.inference_mode():
        for x, unused_y, xm, ym in loader:
            x, xm, ym = (tensor.float().contiguous() for tensor in (x, xm, ym))
            controller.begin_batch(x.shape[0], windows)
            predict(model, x, xm, ym, cfg, device)
            controller.end_batch()
            windows += x.shape[0]
    controller.finish_val(windows)
    return windows


def derangement(windows, seed):
    if windows < 2:
        raise ValueError('Shuffling requires at least two test windows')
    order = np.random.default_rng(seed).permutation(windows)
    donors = np.empty(windows, dtype=np.int64)
    donors[order] = np.roll(order, -1)
    if np.any(donors == np.arange(windows)):
        raise RuntimeError('A donor should never be the same sample')
    return torch.from_numpy(donors)


def write_csv(path, rows):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    summary = []
    baseline = next(row['mse'] for row in rows if row['condition'] == 'Original')
    for name in ('Original', 'Equal', 'Mean', 'Shuffled'):
        group = [row for row in rows if row['condition'] == name]
        if not group:
            continue
        mses = [row['mse'] for row in group]
        maes = [row['mae'] for row in group]
        summary.append(dict(condition=name, n_runs=len(group), mse_mean=float(np.mean(mses)),
            mse_sd=float(np.std(mses, ddof=1)) if len(group) > 1 else '',
            mae_mean=float(np.mean(maes)), mae_sd=float(np.std(maes, ddof=1)) if len(group) > 1 else '',
            mse_change=float(np.mean(mses) - baseline), n_windows=group[0]['n_windows']))
    return summary


def write_latex(path, summary):
    def cell(row, metric):
        mean = f'{row[metric + "_mean"]:.3f}'
        sd = row[metric + '_sd']
        return mean if sd == '' else '$' + mean + r' \pm ' + f'{sd:.3f}' + '$'
    text = [r'\begin{tabular}{lcc}', r'\toprule',
            r'Gate intervention & MSE $\downarrow$ & MAE $\downarrow$ \\', r'\midrule']
    for row in summary:
        text.append(f'{row["condition"]} & {cell(row, "mse")} & {cell(row, "mae")}' + r' \\')
    text += [r'\bottomrule', r'\end{tabular}',
             '% Shuffled: mean +/- sample SD over gate permutations, not training seeds.',
             '% A displayed SD of 0.000 indicates a value smaller than 0.0005.']
    Path(path).write_text('\n'.join(text) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--training_log', help='Original full-model log containing one Namespace')
    source.add_argument('--config', help='JSON of the original full-model training arguments')
    parser.add_argument('--checkpoint', help='Optional override; otherwise use the original run.py setting name')
    parser.add_argument('--output', help='Defaults to ./gate_<dataset>_<horizon>')
    parser.add_argument('--runner_source', default=str(PROJECT / 'run.py'),
                        help='Original run.py used to read argument definitions, never executed')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--shuffle_runs', type=int, default=5)
    parser.add_argument('--shuffle_seed', type=int, default=2021)
    parser.add_argument('--expected_mse', type=float)
    parser.add_argument('--baseline_tolerance', type=float, default=0.001)
    parser.add_argument('--original_only', action='store_true')
    preliminary, unused = parser.parse_known_args()
    original_destinations = set()
    direct_arguments = not (preliminary.training_log or preliminary.config)
    if direct_arguments:
        original_destinations = register_original_arguments(parser, preliminary.runner_source)
    args = parser.parse_args()
    if args.shuffle_runs < 1 or args.shuffle_seed < 0:
        parser.error('shuffle_runs must be positive and shuffle_seed non-negative')
    if not math.isfinite(args.baseline_tolerance) or args.baseline_tolerance < 0:
        parser.error('baseline_tolerance must be finite and non-negative')
    if args.expected_mse is not None and (not math.isfinite(args.expected_mse) or args.expected_mse <= 0):
        parser.error('expected_mse must be positive and finite')
    if direct_arguments:
        values = {key: getattr(args, key) for key in original_destinations}
        if values.get('is_training') != 0:
            parser.error('This is checkpoint-only inference: change --is_training to 0')
    elif args.training_log:
        values = config_from_log(args.training_log)
    else:
        values = json.loads(Path(args.config).read_text(encoding='utf-8-sig'))
    cfg = make_config(values)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; choose --device cpu if desired')
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    from models.TimeKAN import Model
    from data_provider.data_factory import data_provider
    checkpoint = (Path(args.checkpoint) if args.checkpoint else inferred_checkpoint(cfg)).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {checkpoint}. If your setting name '
                                'has a custom suffix, supply its actual path with --checkpoint.')
    print('Checkpoint:', checkpoint, flush=True)
    model = load_model(Model, cfg, checkpoint, device)
    initial_digest = model_digest(model)
    test_dataset, test_loader = data_provider(cfg, 'test')
    if not isinstance(test_loader.sampler, SequentialSampler):
        raise ValueError('Test loader must be sequential and unshuffled for sample pairing')
    output = Path(args.output or f'./gate_{Path(cfg.data_path).stem}_{cfg.pred_len}')
    output.mkdir(parents=True, exist_ok=True)
    controller = GateController(model, cfg.enc_in, cfg.d_model)
    protocol = dict(config=vars(cfg), checkpoint=str(checkpoint), checkpoint_sha256=sha256_file(checkpoint),
        source_model=str(Path(sys.modules[Model.__module__].__file__).resolve()),
        torch=torch.__version__, device=str(device), intervention_scope=list(controller.gates),
        test_dataset_windows=len(test_dataset), test_drop_last=test_loader.drop_last,
        batch_size=test_loader.batch_size, shuffle_runs=args.shuffle_runs,
        shuffle_seed=args.shuffle_seed, mean_calibration_split='validation only',
        gate_cache_layout='test sample / observed variable / latent channel',
        intervention_design='Freeze gate outputs from the original unmodified forward; modify only their values through output hooks. Downstream representations may change.',
        shuffling='One whole-test random-cycle derangement, shared by every fusion layer and scale; variables and latent channels preserved.',
        error_bars='Shuffled SD reflects permutation variation, not training-seed variation',
        model_retrained=False)
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    print(f'Config: {cfg.data}, L={cfg.seq_len}, P={cfg.pred_len}, '
          f'e_layers={cfg.e_layers}, down_sampling_layers={cfg.down_sampling_layers}', flush=True)
    print('Fusion gates:', len(controller.gates), flush=True)
    try:
        baseline, unused_mse, unused_mae = evaluate(model, controller, test_loader, cfg, device)
        controller.finish_test(baseline['n_windows'])
        write_csv(output / 'original_check.csv', [baseline])
        print(f'Original check: MSE={baseline["mse"]:.6f}, MAE={baseline["mae"]:.6f}, '
              f'windows={baseline["n_windows"]}', flush=True)
        expected = args.expected_mse
        if expected is None:
            expected = values.get('expected_clean_mse', {}).get('full')
        if expected is not None and (not math.isfinite(float(expected)) or float(expected) <= 0):
            raise ValueError('Original expected MSE must be positive and finite')
        if expected is not None and abs(baseline['mse'] - float(expected)) > args.baseline_tolerance:
            raise RuntimeError(f'Original MSE differs from expected {float(expected):.6f}. '
                               'Interventions stopped; check checkpoint, model source and test protocol.')
        protocol['original_metric'] = baseline
        protocol['expected_original_mse'] = expected
        (output / 'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
        if args.original_only:
            print('Original-only check completed; no gate intervention was run.', flush=True)
            return
        val_dataset, native_val_loader = data_provider(cfg, 'val')
        # Mean gates use every validation window, regardless of the training
        # project's legacy validation shuffling/drop-last choices. No labels fit a gate.
        val_loader = DataLoader(val_dataset, batch_size=cfg.batch_size, shuffle=False,
                                drop_last=False, num_workers=cfg.num_workers)
        validation_windows = validation_means(model, controller, val_loader, cfg, device)
        np.savez_compressed(output / 'validation_gate_means.npz',
                            **{name: value.numpy() for name, value in controller.means.items()})
        diagnostics = []
        for name, cache in controller.cache.items():
            diagnostics.append(dict(module=name, test_windows=cache.shape[0], variables=cache.shape[1],
                latent_channels=cache.shape[2], gate_mean=cache.mean().item(), gate_min=cache.min().item(),
                gate_max=cache.max().item(), mean_sample_sd=cache.std(dim=0, unbiased=False).mean().item(),
                mean_abs_test_gate_minus_val_mean=(cache - controller.means[name]).abs().mean().item()))
        write_csv(output / 'gate_diagnostics.csv', diagnostics)
        rows, window_arrays = [], {'sample_index': np.arange(baseline['n_windows'])}
        plan = [('Original', 'original', None), ('Equal', 'equal', None), ('Mean', 'mean', None)]
        plan += [('Shuffled', 'shuffled', args.shuffle_seed + i) for i in range(args.shuffle_runs)]
        for condition, mode, seed in plan:
            controller.mode = mode
            permutation_digest = ''
            if mode == 'shuffled':
                controller.donors = derangement(baseline['n_windows'], seed)
                permutation_digest = hashlib.sha256(controller.donors.numpy().tobytes()).hexdigest()
                np.save(output / f'donor_indices_s{seed}.npy', controller.donors.numpy())
            score, per_mse, per_mae = evaluate(model, controller, test_loader, cfg, device)
            if score['paired_input_sha256'] != baseline['paired_input_sha256']:
                raise RuntimeError('Input/target coverage changed between conditions')
            if mode == 'original' and any(abs(score[k] - baseline[k]) > 1e-6 for k in ('mse', 'mae')):
                raise RuntimeError('Cached original gates did not reproduce the baseline')
            row = dict(condition=condition, shuffle_seed='' if seed is None else seed, **score,
                       permutation_sha256=permutation_digest)
            rows.append(row)
            key = condition if seed is None else f'Shuffled_s{seed}'
            window_arrays[key + '_mse'] = per_mse
            window_arrays[key + '_mae'] = per_mae
            write_csv(output / 'gate_raw.csv', rows)
            print(f'{key}: MSE={score["mse"]:.6f}, MAE={score["mae"]:.6f}', flush=True)
        if model_digest(model) != initial_digest:
            raise RuntimeError('A parameter or registered buffer changed during evaluation')
        summary = summarize(rows)
        write_csv(output / 'gate_summary.csv', summary)
        write_latex(output / 'gate_table.tex', summary)
        np.savez_compressed(output / 'paired_window_errors.npz', **window_arrays)
        protocol.update(validation_windows=validation_windows, validation_dataset_windows=len(val_dataset),
                        validation_drop_last=False, cached_original_reproduced=True,
                        identical_test_inputs_and_targets=True, model_parameters_unchanged=True)
        (output / 'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
        print('Saved:', output.resolve(), flush=True)
    finally:
        controller.close()


if __name__ == '__main__':
    main()
