Grade 512x512, dt = 0.5, uma thread, 13th Gen Intel(R) Core(TM) i5-13450HX

| material | N | erro máx. vs eigh | desvio unitário | forma fechada (ms) | eigh (ms) | aceleração |
|---|---|---|---|---|---|---|
| grafeno (Pauli) | 2 | 1.9e-15 | 8.9e-16 | 31 | 228 | 7.4x |
| grafeno via Sym¹ (rotor) | 2 | 1.9e-15 | 8.9e-16 | 64 | 233 | 3.6x |
| alpha-T3, alpha=0.5 | 3 | 3.9e-15 | 2.2e-15 | 150 | 451 | 3.0x |
| dice / spin-1 | 3 | 4.4e-15 | 3.1e-15 | 158 | 489 | 3.1x |
| spin-3/2 (Sylvester) | 4 | 4.3e-15 | 4.3e-15 | 390 | 718 | 1.8x |
| spin-3/2 (Sym³ do rotor) | 4 | 4.0e-15 | 2.7e-15 | 179 | 790 | 4.4x |
| spin-2 (Sylvester) | 5 | 7.7e-15 | 1.2e-14 | 816 | 1092 | 1.3x |
| spin-2 (Sym⁴ do rotor) | 5 | 7.5e-15 | 3.6e-15 | 248 | 989 | 4.0x |
| BHZ 4x4 (Clifford) | 4 | 2.8e-14 | 2.3e-15 | 97 | 561 | 5.8x |
| Luttinger 2D (quadrupolos) | 4 | 2.9e-14 | 4.0e-15 | 103 | 590 | 5.7x |
| bicamada (biquadrática) | 4 | 5.0e-15 | 4.1e-15 | 359 | 602 | 1.7x |
