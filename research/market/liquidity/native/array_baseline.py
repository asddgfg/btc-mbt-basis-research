"""Keep the registered baseline and Kalman recursion; pre-extract columns used by its Python loop."""
import inspect
import json
from pathlib import Path
from time import perf_counter, process_time
from types import FunctionType, SimpleNamespace

from isolated_launch import isolate
from long_chapter import HERE, LINEAR, environment, load, normalize, np, pd, sha


def array_original_features(native):
    """Return a drop-in original_features callable. It leaves the source and native module intact."""
    legacy=load("array_access_baseline",native.LEGACY)
    source=inspect.getsource(legacy.build)
    loop="    for i in np.flatnonzero(valid):\n        row = f.iloc[i]"
    assert source.count(loop)==1
    assert source.count("row.signal_segment_id")==2 and source.count("row.available_at")==2
    source=source.replace(loop,
        "    input_segments=f.signal_segment_id.to_numpy()\n"
        "    input_x=f[xcols].to_numpy(float)\n"
        "    input_y=f.log_etf.to_numpy(float)\n"
        "    for i in np.flatnonzero(valid):")
    for key,new in [("row.signal_segment_id","input_segments[i]"),("row[xcols].to_numpy(float)","input_x[i]"),
                    ("row.log_etf","input_y[i]"),("row.available_at","f.available_at.iloc[i]")]:
        assert key in source
        source=source.replace(key,new)
    assert "row." not in source and "row[" not in source
    namespace=dict(legacy.__dict__)
    exec(compile(source,str(native.LEGACY)+"::column_access","exec"),namespace)
    legacy.build=namespace["build"]
    original=native.original_features
    def mapped(name,path):
        """Use the array-backed replacement only for the registered legacy module path."""
        if Path(path).resolve()==Path(native.LEGACY).resolve():
            return legacy
        return native.module(name,path)
    return FunctionType(original.__code__,dict(original.__globals__,module=mapped),original.__name__,
                        original.__defaults__,original.__closure__)


def test():
    """Compare the array adapter with the original feature frame and model initialization logs."""
    isolate()
    ctx=environment()
    original=ctx.native.original_features
    optimized=array_original_features(ctx.native)
    archive=load("array_test_source",LINEAR/"monthly_bars.py").Archive(LINEAR)
    data=pd.concat([normalize(archive.selected_month("BTC",m)) for m in ("2024-11","2024-12")],ignore_index=True)
    samples=[("bridged_contracts",data.loc[data.date.between("2024-11-28","2024-12-02")].reset_index(drop=True)),
             ("unidentified_initialization",normalize(archive.selected_month("BTC","2023-01")).iloc[:7200].copy())]
    result=[]
    for name,raw in samples:
        timings={};expected=None;expected_fits=None
        for variant,func in (("source",original),("column_access",optimized)):
            wall=perf_counter();cpu=process_time()
            f,fits=func(SimpleNamespace(bars=lambda end:raw),ctx.p,str(raw.date.max().date()))
            timings[variant+"_wall_s"]=perf_counter()-wall
            timings[variant+"_cpu_s"]=process_time()-cpu
            if expected is None:
                expected=f;expected_fits=fits
            else:
                pd.testing.assert_frame_equal(f,expected,check_exact=True)
                assert expected_fits==fits
        result.append(dict(sample=name,rows=len(raw),columns=len(f.columns),valid=int(f.common_valid.sum()),
                           successful_fits=len(fits),**timings))
        print(result[-1],flush=True)
    receipt=dict(original_source_sha256=sha(ctx.native.LEGACY),check="complete frame and exact initialization logs",
                 substitution="Only pre-extract x, y and segment column arrays. All actual equation and model calls remain original.",samples=result)
    (HERE/"array_baseline_validation.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")


if __name__=="__main__":
    test()
