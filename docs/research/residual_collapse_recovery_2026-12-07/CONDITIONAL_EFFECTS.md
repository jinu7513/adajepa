# Conditional effect of adding residual prediction

All differences are descriptive fixed-model comparisons; D0 remains the principal baseline. Both models in each pair use the same appearance regime and auxiliary-loss settings.

|Pair|Color|State variance before→after|State rank before→after|Q before→after|Success before→after (%)|
|---|---|---:|---:|---:|---:|
|D0→D1|default|392.935→1.27e-11|10.053→154.047|0.181→2.85e+05|70.000→0.00e+00|
|D0→D1|redBlock|219.603→1.30e-11|8.116→153.858|4.195→2.90e+05|10.000→0.00e+00|
|D2→D3|default|438.407→0.455|11.395→7.266|0.117→0.218|66.000→52.000|
|D2→D3|redBlock|278.750→0.187|7.789→6.083|4.195→3.093|4.000→22.000|
|D4→D5|default|350.158→332.546|37.183→20.386|0.179→0.037|52.000→76.000|
|D4→D5|redBlock|221.488→174.554|27.450→15.177|2.491→2.926|2.000→12.000|
|D6→D7|default|356.179→331.626|38.071→21.167|0.182→0.027|70.000→90.000|
|D6→D7|redBlock|211.366→157.067|24.434→13.498|2.946→4.208|10.000→4.000|
|C0→C1|default|397.715→1.20e-11|10.100→155.478|0.157→1.18e+06|70.000→2.000|
|C0→C1|redBlock|360.081→1.22e-11|9.699→153.623|0.483→1.19e+06|46.000→2.000|
|C2→C3|default|463.055→0.451|11.320→7.749|0.098→0.201|70.000→56.000|
|C2→C3|redBlock|442.634→0.392|10.708→7.431|0.273→0.543|54.000→56.000|
|C4→C5|default|351.600→326.928|35.822→17.297|0.174→0.053|50.000→64.000|
|C4→C5|redBlock|343.034→323.632|33.586→16.334|0.486→0.256|40.000→58.000|
|C6→C7|default|367.865→332.211|51.516→20.914|0.223→0.031|70.000→90.000|
|C6→C7|redBlock|353.810→332.754|49.121→20.769|0.501→0.066|36.000→84.000|

Without auxiliaries, D0→D1 and C0→C1 collapse. With inverse, residual leaves much smaller but still useful variation. With SIGReg, residual preserves substantial variance and improves temporal Q in the matched C comparisons. C6→C7 reduces rank while improving Red fidelity and success, demonstrating why rank reduction itself is not collapse. D6→D7 Red remains an adverse conditional effect. These patterns support context-dependent residual behavior, not a universal residual benefit.
