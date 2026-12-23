from pathlib import Path
import numpy as np
import torch
from data_loader import ROOT, DATA_DIR, CLASSES, load_dataset
from model_temporal import GuitarCNNTemporal
from quantize import infer_int8, quantize_int8

LAYERS = {'conv1': ((8, 1, 9), (8,)),
          'conv2': ((12, 8, 5), (12,)),
          'fc': ((3, 36), (3,))}
VARIANTS = [('M1', 'temporal.pth', False),
            ('M2', 'temporal_int8.npz', True),
            ('M3', 'temporal_pruned.pth', False),
            ('M4', 'temporal_pruned_int8.npz', True)]


def c_array(name, values, ctype, shape=None):
    a = np.asarray(values)
    dims = shape if shape is not None else (a.size,)
    if np.prod(dims) != a.size:
        raise ValueError(f'{name}: inconsistent array dimensions')
    if ctype == 'float':
        if not np.isfinite(a).all():
            raise ValueError(f'{name}: non-finite float')
        fmt = lambda v: f'{float(v):.9e}f'
    else:
        fmt = lambda v: str(int(v))
    if len(dims) != 1:
        raise ValueError('Use flat C arrays')
    vals = [fmt(v) for v in a.ravel(order='C')]
    lines = ['    ' + ', '.join(vals[i:i+8]) + ',' for i in range(0, len(vals), 8)]
    return f'static const {ctype} {name}[{a.size}] = {{\n' + '\n'.join(lines) + '\n};\n'


def write_header(path, guard, body):
    path.write_text(f'#ifndef {guard}\n#define {guard}\n#include <stdint.h>\n\n'
                    + '\n'.join(body) + f'\n#endif /* {guard} */\n', encoding='ascii')


def export(root=ROOT):
    root = Path(root)
    torch.set_num_threads(2)
    val = load_dataset('val', root / 'Dataset' / 'Processed')
    x, y = val.tensors
    indices = [int(torch.where(y == c)[0][0]) for c in range(3)]
    x, y = x[indices], y[indices]
    out = root / 'Keil_Project' / 'Generated'
    print('Validation examples (zero-based indices):', indices)
    print('True labels:', [CLASSES[i] for i in y.tolist()])
    print('Output:', out)
    for variant, filename, integer in VARIANTS:
        path = root / 'Models' / filename
        folder = out / variant
        folder.mkdir(parents=True, exist_ok=True)
        body = [f'#define MODEL_NAME "{variant}"', f'#define MODEL_INT8 {int(integer)}',
                '#define INPUT_LENGTH 512', '#define NUM_CLASSES 3',
                '/* Weights: output-channel, input-channel, kernel (C order). */',
                '/* Dense layer: output class, input feature (channel-major pooling). */']
        if integer:
            with np.load(path, allow_pickle=False) as archive:
                p = {k: archive[k] for k in archive.files}
            if int(p['shift']) != 24 or not np.isclose(float(p['input_scale']), 1/127, rtol=1e-10, atol=0):
                raise ValueError(f'{variant}: unexpected quantization format')
            body.append('#define REQUANT_SHIFT 24')
            for n, (ws, bs) in LAYERS.items():
                w, b, m = p[n+'_w'], p[n+'_b'], p[n+'_mult']
                if w.shape != ws or b.shape != bs or w.dtype != np.int8 or b.dtype != np.int32:
                    raise ValueError(f'{variant} {n}: incorrect shape or dtype')
                if m.size != 1 or not 0 < int(m) <= 2147483647:
                    raise ValueError(f'{variant} {n}: invalid multiplier')
                body.extend([c_array(n+'_w', w, 'int8_t'), c_array(n+'_b', b, 'int32_t'),
                             f'static const int32_t {n}_mult = {int(m)};\n'])
            inputs = quantize_int8(x.numpy(), float(p['input_scale']))
            scores = infer_int8(inputs, p)
            weights = [p[n+'_w'] for n in LAYERS]
            payload = 764
            ctype = 'int8_t'
        else:
            model = GuitarCNNTemporal().eval()
            model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
            weights = []
            for n, (ws, bs) in LAYERS.items():
                layer = getattr(model, n)
                w = layer.weight.detach().numpy()
                b = layer.bias.detach().numpy()
                if w.shape != ws or b.shape != bs:
                    raise ValueError(f'{variant} {n}: incorrect shape')
                weights.append(w)
                body.extend([c_array(n+'_w', w, 'float'), c_array(n+'_b', b, 'float')])
            inputs = x.numpy()
            with torch.no_grad():
                scores = model(x).numpy()
            payload = 2732
            ctype = 'float'
        zeros = sum(int(np.count_nonzero(w == 0)) for w in weights)
        pred = scores.argmax(axis=1)
        write_header(folder/'model_weights.h', 'MODEL_WEIGHTS_H', body)
        write_header(folder/'test_samples.h', 'TEST_SAMPLES_H', [
            '#define NUM_SAMPLES 3',
            '/* Validation examples for implementation verification, NOT test-set results. */',
            '/* Sample i starts at test_input[i * 512]. */',
            c_array('test_input', inputs, ctype),
            c_array('test_label', y.numpy(), 'uint8_t'),
            c_array('test_expected', pred, 'uint8_t'),
            '/* Three Python reference logits per sample. INT8 logits must match exactly. */',
            c_array('test_logits', scores, ctype),
            c_array('validation_index', indices, 'uint16_t'),
        ])
        print(f'\n{variant}: {filename}')
        print(f'  Zero weights: {zeros}/660 ({zeros/660:.2%})')
        print(f'  Parameter payload: {payload} bytes (excluding test data and compiler padding)')
        for i in range(len(y)):
            print(f'  Sample {i}: true={CLASSES[int(y[i])]}, Python={CLASSES[int(pred[i])]}, logits={scores[i].tolist()}')
        print('  Headers:', folder)
    print('\nExport complete. Test split not loaded. No Keil project files modified.')


if __name__ == '__main__':
    export()
