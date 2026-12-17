"""Compile a training-only control using the native SOAP/EMA row constraints."""
from pathlib import Path
import hashlib

src = Path('engine/loupt/loupt.cu').read_text()
assert hashlib.sha256(src.encode()).hexdigest() == '70feeacb6d391b35bdec804c43d56416570cf93668555f9d1a3cadd62d697904'
needle = '        wd = weight_decay; clip = grad_clip_; soap_every = soap_every_;'
assert src.count(needle) == 1
block = '''        if (const char *v = std::getenv("I6_CONSTANT")) {
            const int mask = std::atoi(v);
            if (o.var != 7 || o.Cm != 2 || mask < 1 || mask > 3) die("I6_CONSTANT: expected 1/2/3 on 2q B2-R");
            for (int c = 0; c < o.Cm; ++c) if (mask & (1 << c)) {
                const long offset = slots[iWx].off + (long)c * o.H;
                masked_rows.push_back({offset, o.H});
                CK(cudaMemsetAsync(p.p + offset, 0, o.H * sizeof(T), st));
                std::printf("I6_CONSTANT Wx[%d] zero, bx trainable\\n", c);
            }
        }
'''
Path('build/freeze.cu').write_text(src.replace(needle, block+needle))
